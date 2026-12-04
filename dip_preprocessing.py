"""
Module 1 - Classical DIP preprocessing (Gonzalez & Woods topics)
 1. Intensity transforms : grayscale, bit-plane slicing, log, gamma (power-law), contrast stretching
 2. Histogram processing : histogram, global equalisation, CLAHE
 3. Noise + spatial filters (mean/gaussian/median/bilateral) with PSNR & SSIM
 4. Sharpening           : Laplacian, unsharp masking
 5. Frequency domain     : 2D FFT, ideal/gaussian low-pass & high-pass, spectrum
"""
import os
import numpy as np
import cv2
import matplotlib
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as _psnr
from skimage.metrics import structural_similarity as _ssim


# ---------------------------------------------------------------- helpers
def to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def to_uint8(x):
    """Min-max scale any float array to uint8."""
    x = np.asarray(x, dtype=np.float32)
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-8:
        return np.zeros(x.shape, np.uint8)
    return ((x - lo) / (hi - lo) * 255).astype(np.uint8)


# ---------------------------------------------------------------- 1. intensity transforms
def bit_plane_slicing(img):
    """Returns list of 8 binary images (plane 0 = LSB ... plane 7 = MSB)."""
    return [(((img >> k) & 1) * 255).astype(np.uint8) for k in range(8)]


def log_transform(img):
    mx = float(img.max())
    if mx == 0:
        return img.copy()
    c = 255.0 / np.log1p(mx)
    return np.clip(c * np.log1p(img.astype(np.float32)), 0, 255).astype(np.uint8)


def gamma_transform(img, gamma=0.7):
    out = 255.0 * (img.astype(np.float32) / 255.0) ** gamma
    return np.clip(out, 0, 255).astype(np.uint8)


def contrast_stretch(img, low=2, high=98):
    nz = img[img > 0] if (img > 0).any() else img
    lo, hi = np.percentile(nz, (low, high))
    out = (img.astype(np.float32) - lo) / (hi - lo + 1e-8)
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


# ---------------------------------------------------------------- 2. histogram
def compute_histogram(img):
    return np.bincount(img.ravel(), minlength=256)


def hist_equalize(img):
    return cv2.equalizeHist(img)


def apply_clahe(img, clip=2.0, tile=8):
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(img)


# ---------------------------------------------------------------- 3. noise + filters
def add_salt_pepper(img, amount=0.02, seed=0):
    rng = np.random.default_rng(seed)
    out = img.copy()
    r = rng.random(img.shape)
    out[r < amount / 2] = 0
    out[r > 1 - amount / 2] = 255
    return out


def add_gaussian_noise(img, sigma=15, seed=0):
    rng = np.random.default_rng(seed)
    return np.clip(img + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


def denoise_all(noisy):
    return {
        "Mean 5x5": cv2.blur(noisy, (5, 5)),
        "Gaussian 5x5": cv2.GaussianBlur(noisy, (5, 5), 1.2),
        "Median 5x5": cv2.medianBlur(noisy, 5),
        "Bilateral": cv2.bilateralFilter(noisy, 9, 75, 75),
    }


def psnr(ref, test):
    return float(_psnr(ref, test, data_range=255))


def ssim(ref, test):
    return float(_ssim(ref, test, data_range=255))


def evaluate_filters(clean, noisy):
    """Returns list of (name, PSNR, SSIM, image) - includes the noisy image as baseline."""
    rows = [("Noisy", psnr(clean, noisy), ssim(clean, noisy), noisy)]
    for name, out in denoise_all(noisy).items():
        rows.append((name, psnr(clean, out), ssim(clean, out), out))
    return rows


# ---------------------------------------------------------------- 4. sharpening
def laplacian_sharpen(img):
    lap = cv2.Laplacian(img.astype(np.float32), cv2.CV_32F, ksize=3)
    return np.clip(img.astype(np.float32) - lap, 0, 255).astype(np.uint8), to_uint8(lap)


def unsharp_mask(img, sigma=2.0, amount=1.5):
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    out = img.astype(np.float32) + amount * (img.astype(np.float32) - blur.astype(np.float32))
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- 5. frequency domain
def fft_spectrum(img):
    F = np.fft.fftshift(np.fft.fft2(img.astype(np.float32)))
    return F, np.log1p(np.abs(F))


def freq_mask(shape, cutoff, kind="gaussian", ftype="lowpass"):
    rows, cols = shape
    u = np.arange(rows) - rows / 2
    v = np.arange(cols) - cols / 2
    V, U = np.meshgrid(v, u)
    D = np.sqrt(U ** 2 + V ** 2)
    if kind == "ideal":
        H = (D <= cutoff).astype(np.float32)
    else:
        H = np.exp(-(D ** 2) / (2 * cutoff ** 2)).astype(np.float32)
    return H if ftype == "lowpass" else 1.0 - H


def fft_filter(img, cutoff=30, kind="gaussian", ftype="lowpass"):
    """Returns (filtered uint8 image, filter H, log-magnitude spectrum after filtering)."""
    F, _ = fft_spectrum(img)
    H = freq_mask(img.shape, cutoff, kind, ftype)
    G = F * H
    out = np.real(np.fft.ifft2(np.fft.ifftshift(G)))
    out = np.clip(out, 0, 255).astype(np.uint8) if ftype == "lowpass" else to_uint8(np.abs(out))
    return out, H, np.log1p(np.abs(G))


# ---------------------------------------------------------------- visual demos
def _grid(images, titles, ncols=4, cmap="gray", figsize=None, suptitle=None):
    n = len(images)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize or (3.2 * ncols, 3.2 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, im, t in zip(axes, images, titles):
        ax.imshow(im, cmap=cmap, vmin=0 if im.dtype == np.uint8 else None, vmax=255 if im.dtype == np.uint8 else None)
        ax.set_title(t, fontsize=9)
    if suptitle:
        fig.suptitle(suptitle, fontsize=13)
    fig.tight_layout()
    return fig


def demo_intensity(img):
    planes = bit_plane_slicing(img)
    imgs = [img, log_transform(img), gamma_transform(img, 0.5), gamma_transform(img, 2.0),
            contrast_stretch(img), planes[7], planes[6], planes[5]]
    titles = ["Original", "Log", "Gamma 0.5", "Gamma 2.0", "Contrast stretch",
              "Bit-plane 7 (MSB)", "Bit-plane 6", "Bit-plane 5"]
    return _grid(imgs, titles, suptitle="Intensity transformations")


def demo_histogram(img):
    eq, cl = hist_equalize(img), apply_clahe(img)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for col, (im, t) in enumerate([(img, "Original"), (eq, "Global HE"), (cl, "CLAHE")]):
        axes[0, col].imshow(im, cmap="gray", vmin=0, vmax=255)
        axes[0, col].set_title(t)
        axes[0, col].axis("off")
        h = compute_histogram(im)
        h[0] = 0  # ignore black background so the histogram is readable
        axes[1, col].bar(range(256), h, width=1.0)
        axes[1, col].set_title(f"Histogram - {t} (bg excluded)")
    fig.tight_layout()
    return fig


def demo_noise_filters(img):
    out_figs = []
    for ntype, noisy in [("Salt & Pepper", add_salt_pepper(img)), ("Gaussian", add_gaussian_noise(img))]:
        rows = evaluate_filters(img, noisy)
        imgs = [img] + [r[3] for r in rows]
        titles = ["Clean"] + [f"{r[0]}\nPSNR {r[1]:.1f} dB | SSIM {r[2]:.3f}" for r in rows]
        out_figs.append(_grid(imgs, titles, ncols=3, suptitle=f"{ntype} noise - denoising comparison"))
    return out_figs


def demo_sharpen(img):
    lap_sharp, lap = laplacian_sharpen(img)
    return _grid([img, lap, lap_sharp, unsharp_mask(img)],
                 ["Original", "Laplacian", "Laplacian sharpened", "Unsharp masking"], suptitle="Sharpening")


def demo_fft(img, cutoff=30):
    _, spec = fft_spectrum(img)
    imgs, titles = [img, to_uint8(spec)], ["Original", "Magnitude spectrum (log)"]
    for ftype in ("lowpass", "highpass"):
        for kind in ("ideal", "gaussian"):
            out, H, gs = fft_filter(img, cutoff, kind, ftype)
            imgs += [out, to_uint8(gs)]
            titles += [f"{kind} {ftype} D0={cutoff}", "Filtered spectrum"]
    return _grid(imgs, titles, ncols=4, suptitle="Frequency-domain filtering (2D FFT)")


def run_all_demos(img, save_dir=None, show=True):
    figs = {"01_intensity": demo_intensity(img), "02_histogram": demo_histogram(img),
            "04_sharpen": demo_sharpen(img), "05_fft": demo_fft(img)}
    nf = demo_noise_filters(img)
    figs["03a_noise_sp"], figs["03b_noise_gauss"] = nf[0], nf[1]
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        for k, f in figs.items():
            f.savefig(os.path.join(save_dir, k + ".png"), dpi=120)
    if show:
        plt.show()
    return figs


def synthetic_phantom(size=256):
    """Fake brain slice with a bright 'tumor' - only used to test the code without data."""
    img = np.zeros((size, size), np.uint8)
    cv2.ellipse(img, (size // 2, size // 2), (size // 3, int(size / 2.6)), 0, 0, 360, 110, -1)
    cv2.ellipse(img, (size // 2, size // 2), (size // 5, size // 4), 0, 0, 360, 140, -1)
    cv2.circle(img, (int(size * 0.62), int(size * 0.4)), size // 12, 235, -1)
    img = cv2.GaussianBlur(img, (5, 5), 0)
    return np.clip(img + np.random.default_rng(1).normal(0, 4, img.shape), 0, 255).astype(np.uint8)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        p = sys.argv[1]
        if p.endswith((".nii", ".nii.gz")):
            from data_utils import load_nifti, normalize_volume, axial_slice
            v, _ = load_nifti(p)
            v8 = normalize_volume(v)
            image = axial_slice(v8, v8.shape[2] // 2)
        else:
            image = to_gray(cv2.imread(p))
    else:
        print("No input given - using synthetic phantom.")
        image = synthetic_phantom()
    run_all_demos(image, save_dir="outputs/dip_demo", show=("agg" not in matplotlib.get_backend().lower()))
