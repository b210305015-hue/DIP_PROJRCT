import cv2
import numpy as np


def to_grayscale_uint8(image: np.ndarray) -> np.ndarray:
    """Convert 2D/3D array or float/uint16 image safely to uint8 [0, 255]."""
    arr = np.asarray(image)
    if arr.ndim == 3:
        if arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
            arr = np.moveaxis(arr, 0, -1)
        if arr.shape[-1] == 1:
            arr = arr[..., 0]
        elif arr.shape[-1] >= 3:
            arr = cv2.cvtColor(arr.astype(np.float32), cv2.COLOR_BGR2GRAY)

    arr = arr.astype(np.float32)
    min_val, max_val = np.min(arr), np.max(arr)
    if max_val - min_val < 1e-8:
        return np.zeros(arr.shape, dtype=np.uint8)
    norm = (arr - min_val) / (max_val - min_val)
    return np.clip(norm * 255.0, 0, 255).astype(np.uint8)


def bit_plane_slicing(gray_img: np.ndarray) -> dict[int, np.ndarray]:
    """Return bit planes 0 (LSB) to 7 (MSB) scaled to [0, 255] uint8."""
    gray = to_grayscale_uint8(gray_img)
    return {bit: (((gray >> bit) & 1) * 255).astype(np.uint8) for bit in range(8)}


def log_transform(gray_img: np.ndarray, gain: float = 1.0) -> np.ndarray:
    """Apply s = c * log(1 + r) normalized to [0, 255] uint8."""
    gray = to_grayscale_uint8(gray_img).astype(np.float32) / 255.0
    c = gain / (np.log1p(1.0) + 1e-8)
    transformed = np.clip(c * np.log1p(gray), 0.0, 1.0)
    return (transformed * 255.0).astype(np.uint8)


def gamma_transform(gray_img: np.ndarray, gamma: float = 1.0, gain: float = 1.0) -> np.ndarray:
    """Apply power-law s = c * r^gamma normalized to [0, 255] uint8."""
    gray = to_grayscale_uint8(gray_img).astype(np.float32) / 255.0
    transformed = np.clip(gain * np.power(gray, gamma), 0.0, 1.0)
    return (transformed * 255.0).astype(np.uint8)


def contrast_stretching(
    gray_img: np.ndarray,
    low_percentile: float = 2.0,
    high_percentile: float = 98.0,
) -> np.ndarray:
    """Stretch intensity range between low and high percentiles to [0, 255] uint8."""
    gray = to_grayscale_uint8(gray_img)
    p_low, p_high = np.percentile(gray, (low_percentile, high_percentile))
    if p_high - p_low < 1e-8:
        return gray.copy()
    stretched = (gray.astype(np.float32) - p_low) / (p_high - p_low)
    return (np.clip(stretched, 0.0, 1.0) * 255.0).astype(np.uint8)


def compute_histogram(gray_img: np.ndarray, bins: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Compute histogram counts and bin centers for a grayscale image."""
    gray = to_grayscale_uint8(gray_img)
    hist, bin_edges = np.histogram(gray.ravel(), bins=bins, range=(0, 256))
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    return hist, bin_centers


def global_histogram_equalization(gray_img: np.ndarray) -> np.ndarray:
    """Apply Global Histogram Equalization (HE)."""
    return cv2.equalizeHist(to_grayscale_uint8(gray_img))


def apply_clahe(
    gray_img: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply Contrast Limited Adaptive Histogram Equalization (CLAHE)."""
    gray = to_grayscale_uint8(gray_img)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tile_grid_size)
    return clahe.apply(gray)


def run_intensity_histogram_suite(image: np.ndarray) -> dict:
    """Run all intensity and histogram operations and return structured results."""
    gray = to_grayscale_uint8(image)
    hist_orig, bins = compute_histogram(gray)
    he_img = global_histogram_equalization(gray)
    hist_he, _ = compute_histogram(he_img)
    clahe_img = apply_clahe(gray, clip_limit=2.5, tile_grid_size=(8, 8))
    hist_clahe, _ = compute_histogram(clahe_img)

    return {
        "gray": gray,
        "bit_planes": bit_plane_slicing(gray),
        "log": log_transform(gray),
        "gamma_0_5": gamma_transform(gray, gamma=0.5),
        "gamma_1_8": gamma_transform(gray, gamma=1.8),
        "contrast_stretched": contrast_stretching(gray),
        "global_he": he_img,
        "clahe": clahe_img,
        "histograms": {
            "bins": bins,
            "original": hist_orig,
            "global_he": hist_he,
            "clahe": hist_clahe,
        },
    }


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    yy, xx = np.mgrid[0:256, 0:256]
    dist_center = np.sqrt((xx - 128) ** 2 + (yy - 128) ** 2)
    brain = np.where(dist_center <= 95, 110.0 + 25.0 * np.cos(dist_center / 45.0), 15.0)
    tumor = 95.0 * np.exp(-((xx - 152) ** 2 + (yy - 108) ** 2) / (2 * 14.0 ** 2))
    sample = to_grayscale_uint8(brain + tumor)

    res = run_intensity_histogram_suite(sample)

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    panels = [
        ("Original Grayscale", res["gray"]),
        ("Log Transform", res["log"]),
        ("Gamma = 0.5 (Brighten)", res["gamma_0_5"]),
        ("Contrast Stretched", res["contrast_stretched"]),
        ("Global HE", res["global_he"]),
        ("CLAHE (clip=2.5)", res["clahe"]),
        ("Bit Plane 7 (MSB)", res["bit_planes"][7]),
        ("Bit Plane 0 (LSB)", res["bit_planes"][0]),
    ]
    for ax, (title, img) in zip(axes.ravel(), panels):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(8, 3.5))
    plt.plot(res["histograms"]["bins"], res["histograms"]["original"], label="Original")
    plt.plot(res["histograms"]["bins"], res["histograms"]["global_he"], label="Global HE")
    plt.plot(res["histograms"]["bins"], res["histograms"]["clahe"], label="CLAHE")
    plt.title("Gray-Level Histograms")
    plt.xlabel("Intensity (0-255)")
    plt.ylabel("Pixel Count")
    plt.legend()
    plt.tight_layout()
    plt.show()
