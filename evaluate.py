"""
Module 4 - Evaluation & comparison: Ground truth vs Classical (Otsu+Morphology+Watershed) vs U-Net.
Metrics: Dice (DSC), IoU (Jaccard), Precision, Recall, F1.
(For binary masks F1 is mathematically equal to Dice - mention this in your report.)
Run:  python evaluate.py
"""
import os
import numpy as np
import pandas as pd
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dip_segmentation import classical_tumor_segmentation, overlay_mask
from data_utils import resize_img, IMG_SIZE

EPS = 1e-8


def seg_metrics(gt, pred):
    gt, pred = (gt > 0), (pred > 0)
    tp = np.logical_and(gt, pred).sum()
    fp = np.logical_and(~gt, pred).sum()
    fn = np.logical_and(gt, ~pred).sum()
    dice = 2 * tp / (2 * tp + fp + fn + EPS)
    iou = tp / (tp + fp + fn + EPS)
    prec = tp / (tp + fp + EPS)
    rec = tp / (tp + fn + EPS)
    f1 = 2 * prec * rec / (prec + rec + EPS)
    return {"Dice": dice, "IoU": iou, "Precision": prec, "Recall": rec, "F1": f1}


# ------------------------------------------------------------ U-Net inference helpers
def load_unet(path="models/unet.keras"):
    import tensorflow as tf
    return tf.keras.models.load_model(path, compile=False)


def predict_slice_mask(model, img_u8, thr=0.5):
    """uint8 2D image (any size) -> binary mask (0/255) in the original size."""
    h, w = img_u8.shape
    x = resize_img(img_u8, IMG_SIZE).astype("float32")[None, ..., None] / 255.0
    p = model.predict(x, verbose=0)[0, ..., 0]
    p = cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR)
    return ((p > thr) * 255).astype(np.uint8)


def predict_volume(model, vol8, thr=0.5, batch=32):
    """vol8: uint8 volume [H,W,D] (original orientation). Returns binary 3D mask [H,W,D]."""
    H, W, D = vol8.shape
    out = np.zeros((H, W, D), np.uint8)
    for s in range(0, D, batch):
        zs = list(range(s, min(D, s + batch)))
        xb = np.stack([resize_img(np.rot90(vol8[:, :, z]).copy(), IMG_SIZE) for z in zs]).astype("float32")[..., None] / 255.0
        pb = model.predict(xb, verbose=0)[..., 0]
        for z, p in zip(zs, pb):
            p = cv2.resize(p, (H, W), interpolation=cv2.INTER_LINEAR)   # (W_rot, H_rot) = rotated slice size
            out[:, :, z] = np.rot90((p > thr).astype(np.uint8), -1)
    return out


def volume_mm3(mask3d, zooms):
    return float((mask3d > 0).sum() * zooms[0] * zooms[1] * zooms[2])


# ------------------------------------------------------------ evaluation on held-out patients
def evaluate_test_set(data_path="data/slices.npz", split_path="models/split.npz", unet_path="models/unet.keras",
                      min_tumor_px=30, n_overlays=6, out_dir="outputs"):
    os.makedirs(out_dir, exist_ok=True)
    d = np.load(data_path)
    te = np.load(split_path)["test"]
    X, Y = d["X"][te], d["Y"][te]
    keep = np.where(Y.reshape(len(Y), -1).sum(1) >= min_tumor_px)[0]     # evaluate on tumor slices
    X, Y = X[keep], Y[keep]
    unet = load_unet(unet_path)
    P_unet = (unet.predict(X.astype("float32")[..., None] / 255.0, verbose=0)[..., 0] > 0.5).astype(np.uint8)
    rows_c, rows_u, P_cls = [], [], []
    for x, y, pu in zip(X, Y, P_unet):
        pc = classical_tumor_segmentation(x)
        P_cls.append(pc)
        rows_c.append(seg_metrics(y, pc))
        rows_u.append(seg_metrics(y, pu))
    dfc, dfu = pd.DataFrame(rows_c), pd.DataFrame(rows_u)
    table = pd.DataFrame({"Classical (Otsu+Morph+Watershed)": dfc.mean(), "U-Net": dfu.mean()}).T.round(4)
    table_std = pd.DataFrame({"Classical": dfc.std(), "U-Net": dfu.std()}).T.round(4)
    table.to_csv(os.path.join(out_dir, "comparison_table.csv"))
    print("\n=== Mean metrics over", len(X), "test tumor slices ===")
    print(table.to_string())
    print("\n=== Std ===")
    print(table_std.to_string())

    # bar chart
    ax = table.T.plot(kind="bar", figsize=(8, 4), rot=0)
    ax.set_ylim(0, 1)
    ax.set_title("Classical DIP vs U-Net (test set)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "comparison_bar.png"), dpi=120)
    plt.close()

    # overlays
    idx = np.linspace(0, len(X) - 1, min(n_overlays, len(X))).astype(int)
    fig, axes = plt.subplots(len(idx), 4, figsize=(12, 3 * len(idx)))
    axes = np.atleast_2d(axes)
    for r, i in enumerate(idx):
        panels = [(X[i], "Input"), (overlay_mask(X[i], Y[i] * 255, (255, 255, 0), False), "Ground truth"),
                  (overlay_mask(X[i], P_cls[i], (255, 0, 0), False), f"Classical  Dice={rows_c[i]['Dice']:.2f}"),
                  (overlay_mask(X[i], P_unet[i] * 255, (0, 200, 255), False), f"U-Net  Dice={rows_u[i]['Dice']:.2f}")]
        for c, (im, t) in enumerate(panels):
            axes[r, c].imshow(im, cmap="gray")
            axes[r, c].set_title(t, fontsize=9)
            axes[r, c].axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "comparison_overlays.png"), dpi=120)
    plt.close()
    print("Saved: comparison_table.csv, comparison_bar.png, comparison_overlays.png in", out_dir)
    return table


if __name__ == "__main__":
    evaluate_test_set()
