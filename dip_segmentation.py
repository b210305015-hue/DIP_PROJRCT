"""
Module 2 - Edge detection, thresholding, morphology, watershed, region growing, regionprops.
Classical tumor pipeline:
  smooth -> brain mask (skull/background removal) -> 2-level Otsu inside brain
  -> morphology (open, close, fill holes) -> watershed (distance transform) -> small-object removal
"""
import numpy as np
import cv2
from scipy import ndimage as ndi
from skimage import filters, measure, segmentation
import matplotlib.pyplot as plt


def _u8(x):
    x = np.asarray(x, dtype=np.float32)
    lo, hi = float(x.min()), float(x.max())
    return np.zeros(x.shape, np.uint8) if hi - lo < 1e-8 else ((x - lo) / (hi - lo) * 255).astype(np.uint8)


# ------------------------------------------------------------ edges
def edge_detectors(img):
    f = img.astype(np.float32)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    return {
        "Sobel": _u8(np.hypot(gx, gy)),
        "Prewitt": _u8(filters.prewitt(f)),
        "Roberts": _u8(filters.roberts(f)),
        "Canny": cv2.Canny(cv2.GaussianBlur(img, (5, 5), 1.4), 50, 150),
    }


# ------------------------------------------------------------ thresholding
def global_threshold(img, t=127):
    return cv2.threshold(img, t, 255, cv2.THRESH_BINARY)[1]


def adaptive_threshold(img, block=35, c=-5):
    return cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, c)


def otsu_threshold(img):
    t, m = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(t), m


# ------------------------------------------------------------ morphology
def structuring_element(kind="disk", size=5):
    shape = cv2.MORPH_ELLIPSE if kind == "disk" else cv2.MORPH_RECT
    return cv2.getStructuringElement(shape, (size, size))


def morph_ops(mask, kind="disk", size=5):
    se = structuring_element(kind, size)
    m = mask.astype(np.uint8)
    return {
        "Erosion": cv2.erode(m, se),
        "Dilation": cv2.dilate(m, se),
        "Opening": cv2.morphologyEx(m, cv2.MORPH_OPEN, se),
        "Closing": cv2.morphologyEx(m, cv2.MORPH_CLOSE, se),
        "Gradient": cv2.morphologyEx(m, cv2.MORPH_GRADIENT, se),
        "Top-hat": cv2.morphologyEx(m, cv2.MORPH_TOPHAT, se),
        "Black-hat": cv2.morphologyEx(m, cv2.MORPH_BLACKHAT, se),
    }


def fill_holes(mask):
    return ndi.binary_fill_holes(mask > 0).astype(np.uint8) * 255


def remove_small(mask, min_area=30):
    n, lab, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    out = np.zeros_like(mask, dtype=np.uint8)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[lab == i] = 255
    return out


def largest_component(mask):
    n, lab, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros_like(mask, dtype=np.uint8)
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return ((lab == i) * 255).astype(np.uint8)


def brain_mask(img, bg_thresh=8, erode_px=7):
    """Foreground = brain. Eroded to drop the skull rim / boundary artifacts."""
    m = (img > bg_thresh).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, structuring_element("disk", 7))
    m = largest_component(m)
    m = fill_holes(m)
    return cv2.erode(m, structuring_element("disk", erode_px))


# ------------------------------------------------------------ watershed / region growing / CCL
def watershed_segmentation(mask, frac=0.4):
    """Distance-transform based watershed. Returns label image (0 = background)."""
    m = mask > 0
    dist = ndi.distance_transform_edt(m)
    if dist.max() == 0:
        return np.zeros(mask.shape, np.int32)
    markers, _ = ndi.label(dist > frac * dist.max())
    return segmentation.watershed(-dist, markers, mask=m)


def region_growing(img, seed_xy, tol=15):
    """Region growing from a seed (x, y) using flood fill with fixed intensity range."""
    h, w = img.shape
    ff_mask = np.zeros((h + 2, w + 2), np.uint8)
    flags = 4 | cv2.FLOODFILL_FIXED_RANGE | cv2.FLOODFILL_MASK_ONLY | (255 << 8)
    cv2.floodFill(img.copy(), ff_mask, tuple(int(v) for v in seed_xy), 255, tol, tol, flags)
    return ff_mask[1:-1, 1:-1]


def connected_components(mask):
    return measure.label(mask > 0, connectivity=2)


# ------------------------------------------------------------ main classical pipeline
def classical_tumor_segmentation(img, min_area=30, return_steps=False):
    """Otsu + Morphology + Watershed. Input: uint8 grayscale (FLAIR-like: tumor is bright)."""
    den = cv2.GaussianBlur(cv2.medianBlur(img, 5), (5, 5), 0)
    bm = brain_mask(img)
    vals = den[bm > 0]
    steps = {"denoised": den, "brain_mask": bm}
    if vals.size < 200:
        empty = np.zeros(img.shape, np.uint8)
        return (empty, steps) if return_steps else empty
    t1 = filters.threshold_otsu(vals)
    upper = vals[vals > t1]
    t2 = filters.threshold_otsu(upper) if upper.size > 50 else t1  # 2-level Otsu: keep brightest class
    cand = ((den > t2) & (bm > 0)).astype(np.uint8) * 255
    steps["otsu"] = cand
    m = cv2.morphologyEx(cand, cv2.MORPH_OPEN, structuring_element("disk", 3))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, structuring_element("disk", 5))
    m = fill_holes(m)
    steps["morphology"] = m
    ws = watershed_segmentation(m)
    steps["watershed_labels"] = ws
    final = remove_small((ws > 0).astype(np.uint8) * 255, min_area)
    steps["thresholds"] = (float(t1), float(t2))
    return (final, steps) if return_steps else final


# ------------------------------------------------------------ feature extraction
def tumor_features(mask, img, spacing=(1.0, 1.0)):
    """regionprops-based metrics for every connected region. spacing = (sx, sy) in mm per pixel."""
    lab = measure.label(mask > 0, connectivity=2)
    rows = []
    for p in measure.regionprops(lab):
        vals = img[lab == p.label]
        per = p.perimeter
        circ = 4 * np.pi * p.area / (per ** 2) if per > 0 else 0.0
        rows.append({
            "label": p.label,
            "area_px": int(p.area),
            "area_mm2": round(float(p.area * spacing[0] * spacing[1]), 2),
            "perimeter_px": round(float(per), 2),
            "circularity": round(float(circ), 3),
            "compactness": round(float(1 / circ), 3) if circ > 0 else 0.0,
            "eccentricity": round(float(p.eccentricity), 3),
            "bbox(min_r,min_c,max_r,max_c)": tuple(int(b) for b in p.bbox),
            "centroid(r,c)": tuple(round(float(c), 1) for c in p.centroid),
            "mean_intensity": round(float(vals.mean()), 2),
            "variance": round(float(vals.var()), 2),
            "entropy": round(float(measure.shannon_entropy(vals)), 3),
        })
    rows.sort(key=lambda r: -r["area_px"])
    return rows


def overlay_mask(img, mask, color=(255, 0, 0), draw_bbox=True):
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    cnts, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(rgb, cnts, -1, color, 1)
    if draw_bbox:
        for p in measure.regionprops(measure.label(mask > 0)):
            r0, c0, r1, c1 = p.bbox
            cv2.rectangle(rgb, (c0, r0), (c1, r1), (0, 255, 0), 1)
    return rgb


# ------------------------------------------------------------ demos
def demo_edges_thresholds(img):
    e = edge_detectors(img)
    _, otsu = otsu_threshold(img)
    imgs = [img] + list(e.values()) + [global_threshold(img), adaptive_threshold(img), otsu]
    titles = ["Original"] + list(e.keys()) + ["Global T=127", "Adaptive", "Otsu"]
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for ax, im, t in zip(axes.ravel(), imgs, titles):
        ax.imshow(im, cmap="gray")
        ax.set_title(t)
        ax.axis("off")
    fig.tight_layout()
    return fig


def demo_morphology(mask, kind="disk", size=5):
    ops = morph_ops(mask, kind, size)
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for ax, (t, im) in zip(axes.ravel(), [("Input mask", mask)] + list(ops.items())):
        ax.imshow(im, cmap="gray")
        ax.set_title(t)
        ax.axis("off")
    fig.tight_layout()
    return fig


def demo_pipeline(img):
    final, st = classical_tumor_segmentation(img, return_steps=True)
    feats = tumor_features(final, img)
    ws = st["watershed_labels"]
    imgs = [img, st["brain_mask"], st["otsu"], st["morphology"],
            segmentation.mark_boundaries(img, ws, color=(1, 0, 0)), overlay_mask(img, final)]
    titles = ["Input", "Brain mask (skull removed)", f"Otsu (T={st['thresholds'][1]:.0f})", "Morphology",
              "Watershed", "Final + bbox"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for ax, im, t in zip(axes.ravel(), imgs, titles):
        ax.imshow(im, cmap="gray")
        ax.set_title(t)
        ax.axis("off")
    fig.tight_layout()
    return fig, feats


if __name__ == "__main__":
    import os
    import matplotlib
    from dip_preprocessing import synthetic_phantom
    os.makedirs("outputs/seg_demo", exist_ok=True)
    image = synthetic_phantom()
    demo_edges_thresholds(image).savefig("outputs/seg_demo/edges_thresholds.png", dpi=110)
    _, otsu_mask = otsu_threshold(image)
    demo_morphology(otsu_mask).savefig("outputs/seg_demo/morphology.png", dpi=110)
    fig, feats = demo_pipeline(image)
    fig.savefig("outputs/seg_demo/pipeline.png", dpi=110)
    for f in feats:
        print(f)
    if "agg" not in matplotlib.get_backend().lower():
        plt.show()
