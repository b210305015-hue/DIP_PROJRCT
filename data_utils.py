"""
data_utils.py  -  NIfTI (3D) / PNG-JPG (2D) loading, normalisation, slice extraction.
Supports:
  * Medical Segmentation Decathlon Task01_BrainTumour  (imagesTr/*.nii.gz 4D + labelsTr/*.nii.gz)
  * BraTS 2020 style folders (*_flair.nii(.gz) + *_seg.nii(.gz))
"""
import os
import glob
import numpy as np
import nibabel as nib
import cv2

IMG_SIZE = 128


def load_nifti(path, channel=0):
    """Load a NIfTI file. If 4D (Decathlon: H,W,D,4 modalities) pick one channel.
    Decathlon channel order: 0=FLAIR, 1=T1w, 2=T1gd, 3=T2w.
    Returns (volume float32 [H,W,D], voxel spacing (sx,sy,sz) in mm)."""
    img = nib.load(path)
    data = np.asarray(img.dataobj).astype(np.float32)
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    if data.ndim == 4:
        data = data[..., min(channel, data.shape[-1] - 1)]
    return data, zooms


def normalize_volume(vol):
    """Percentile-clip (1-99 on non-zero voxels) and scale to uint8 0-255."""
    nz = vol[vol > 0]
    if nz.size == 0:
        return np.zeros(vol.shape, dtype=np.uint8)
    lo, hi = np.percentile(nz, (1, 99))
    out = np.clip((vol - lo) / (hi - lo + 1e-8), 0, 1)
    out[vol <= 0] = 0
    return (out * 255).astype(np.uint8)


def axial_slice(vol, z):
    """Axial slice, rotated so the brain is upright for display."""
    return np.ascontiguousarray(np.rot90(vol[:, :, z]))


def resize_img(img, size=IMG_SIZE, nearest=False):
    interp = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    return cv2.resize(img, (size, size), interpolation=interp)


def load_2d_image(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img


def find_pairs(root):
    """Return list of (image_path, label_path)."""
    pairs = []
    img_dir = os.path.join(root, "imagesTr")
    lab_dir = os.path.join(root, "labelsTr")
    if os.path.isdir(img_dir):
        for f in sorted(glob.glob(os.path.join(img_dir, "*.nii*"))):
            name = os.path.basename(f)
            if name.startswith("._"):
                continue
            lab = os.path.join(lab_dir, name)
            if os.path.exists(lab):
                pairs.append((f, lab))
    if not pairs:  # BraTS style
        for f in sorted(glob.glob(os.path.join(root, "**", "*flair.nii*"), recursive=True)):
            seg = f.replace("flair", "seg")
            if os.path.exists(seg):
                pairs.append((f, seg))
    return pairs


def extract_dataset(root, out_path="data/slices.npz", max_patients=40, size=IMG_SIZE,
                    channel=0, keep_empty_ratio=0.3, min_tumor_px=30, seed=42):
    """Convert 3D volumes -> 2D axial slices (uint8) + binary masks. Saved as .npz.
    All tumor slices are kept; only `keep_empty_ratio` of tumor-free slices are kept."""
    rng = np.random.default_rng(seed)
    pairs = find_pairs(root)
    if not pairs:
        raise RuntimeError(f"No NIfTI image/label pairs found under: {root}")
    pairs = pairs[:max_patients]
    X, Y, P, Z = [], [], [], []
    for pid, (ip, lp) in enumerate(pairs):
        vol, _ = load_nifti(ip, channel)
        lab, _ = load_nifti(lp)
        if vol.shape != lab.shape:
            print("shape mismatch, skipped:", ip)
            continue
        vol8 = normalize_volume(vol)
        mask = (lab > 0).astype(np.uint8)
        for z in range(vol8.shape[2]):
            s = vol8[:, :, z]
            if (s > 0).sum() < 500:  # empty slice
                continue
            m = mask[:, :, z]
            if m.sum() < min_tumor_px and rng.random() > keep_empty_ratio:
                continue
            X.append(resize_img(np.rot90(s).copy(), size))
            Y.append(resize_img(np.rot90(m * 255).copy(), size, nearest=True) // 255)
            P.append(pid)
            Z.append(z)
        print(f"[{pid + 1}/{len(pairs)}] {os.path.basename(ip)} done, slices so far: {len(X)}")
    X = np.array(X, dtype=np.uint8)
    Y = np.array(Y, dtype=np.uint8)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    np.savez_compressed(out_path, X=X, Y=Y, pid=np.array(P), z=np.array(Z))
    print("Saved", out_path, "X:", X.shape, "tumor slices:", int((Y.reshape(len(Y), -1).sum(1) >= min_tumor_px).sum()))
    return out_path


if __name__ == "__main__":
    import sys
    root = sys.argv[1] if len(sys.argv) > 1 else "data/Task01_BrainTumour"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    extract_dataset(root, "data/slices.npz", max_patients=n)
