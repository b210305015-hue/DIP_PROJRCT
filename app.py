import os
import tempfile
import numpy as np
import cv2
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import dip_preprocessing as dp
import dip_segmentation as ds
import data_utils as du

st.set_page_config(page_title="Brain MRI Tumor Analysis", layout="wide")
st.title("Brain MRI Tumor Detection, Segmentation & Analysis System")


def show(images, titles, ncols=4, cmap="gray"):
    n = len(images)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.3 * ncols, 3.3 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, im, t in zip(axes, images, titles):
        ax.imshow(im, cmap=cmap)
        ax.set_title(t, fontsize=9)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


@st.cache_data(show_spinner=False)
def read_nifti_bytes(data, suffix, channel):
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(data)
        path = f.name
    vol, zooms = du.load_nifti(path, channel)
    os.remove(path)
    return du.normalize_volume(vol), zooms


@st.cache_resource(show_spinner=False)
def get_unet(path="models/unet.keras"):
    if not os.path.exists(path):
        return None
    from evaluate import load_unet
    return load_unet(path)


@st.cache_resource(show_spinner=False)
def get_cnn():
    candidates = ["brain_mri_cnn.keras", "models/brain_mri_cnn.keras", "models/cnn.keras"]
    found = next((p for p in candidates if os.path.exists(p)), None)
    if found is None:
        return None
    from tensorflow.keras.models import load_model
    return load_model(found, compile=False)


def predict_cnn_tumor(cnn_model, slice_img):
    if cnn_model is None:
        return None, None
    in_shape = cnn_model.input_shape
    if isinstance(in_shape, list):
        in_shape = in_shape[0]
    h = in_shape[1] if len(in_shape) > 1 and in_shape[1] else 128
    w = in_shape[2] if len(in_shape) > 2 and in_shape[2] else 128
    c = in_shape[3] if len(in_shape) > 3 and in_shape[3] else 3

    resized = cv2.resize(slice_img.astype(np.uint8), (w, h), interpolation=cv2.INTER_AREA)
    if c == 1:
        arr = resized.astype(np.float32) / 255.0
        arr = np.expand_dims(arr, axis=(0, -1))
    else:
        rgb = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)
        arr = np.expand_dims(rgb.astype(np.float32) / 255.0, axis=0)

    pred = cnn_model.predict(arr, verbose=0)
    raw = float(np.squeeze(pred))
    if pred.shape[-1] == 2:
        probs = np.squeeze(pred)
        tumor_prob = float(probs[1])
    else:
        tumor_prob = raw
    has_tumor = tumor_prob >= 0.5
    conf = tumor_prob if has_tumor else (1.0 - tumor_prob)
    return has_tumor, round(conf * 100.0, 2)


st.sidebar.header("1. Upload MRI")
up = st.sidebar.file_uploader("PNG / JPG / NIfTI (.nii, .nii.gz)", type=["png", "jpg", "jpeg", "nii", "gz"])
gt_up = st.sidebar.file_uploader("Optional ground-truth mask (PNG or NIfTI)", type=["png", "jpg", "nii", "gz"])
channel = st.sidebar.selectbox("Modality channel (4D NIfTI)", [0, 1, 2, 3], format_func=lambda c: ["FLAIR", "T1w", "T1gd", "T2w"][c])

vol8, zooms, gt_vol, gt2d = None, (1.0, 1.0, 1.0), None, None
if up is None:
    st.info("Upload an MRI image or NIfTI volume from the sidebar. (Demo mode: synthetic phantom)")
    img = dp.synthetic_phantom(256)
    spacing = (1.0, 1.0)
else:
    name = up.name.lower()
    if name.endswith((".nii", ".nii.gz", ".gz")):
        vol8, zooms = read_nifti_bytes(up.getvalue(), ".nii.gz" if name.endswith("gz") else ".nii", channel)
        z = st.sidebar.slider("Axial slice", 0, vol8.shape[2] - 1, vol8.shape[2] // 2)
        img = du.axial_slice(vol8, z)
        spacing = (zooms[0], zooms[1])
        if gt_up is not None and gt_up.name.lower().endswith((".nii", ".gz")):
            gv, _ = read_nifti_bytes(gt_up.getvalue(), ".nii.gz" if gt_up.name.lower().endswith("gz") else ".nii", 0)
            gt2d = (du.axial_slice(gv, z) > 0).astype(np.uint8) * 255
    else:
        arr = cv2.imdecode(np.frombuffer(up.getvalue(), np.uint8), cv2.IMREAD_GRAYSCALE)
        img = arr
        sp = st.sidebar.number_input("Pixel spacing (mm)", 0.1, 5.0, 1.0, 0.1)
        spacing = (sp, sp)
    if gt2d is None and gt_up is not None and gt_up.name.lower().endswith((".png", ".jpg")):
        g = cv2.imdecode(np.frombuffer(gt_up.getvalue(), np.uint8), cv2.IMREAD_GRAYSCALE)
        gt2d = ((cv2.resize(g, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST) > 0) * 255).astype(np.uint8)

img = np.ascontiguousarray(img.astype(np.uint8))
st.sidebar.image(img, caption="Current slice", clamp=True, use_container_width=True)

cnn_model = get_cnn()
has_tumor, conf_pct = predict_cnn_tumor(cnn_model, img)
if has_tumor is not None:
    if has_tumor:
        st.error(f"CNN Detection Result: Tumor Detected (Confidence: {conf_pct}%)")
    else:
        st.success(f"CNN Detection Result: No Tumor Detected (Confidence: {conf_pct}%)")
else:
    st.warning("CNN model (brain_mri_cnn.keras) not found in dashboard folder.")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["1. DIP Preprocessing & Frequency", "2. Edge & Morphology Lab",
                                        "3. Classical vs U-Net", "4. Tumor Morphometrics", "5. 3D Visualization"])

with tab1:
    st.subheader("Toggle DIP pipeline steps")
    c1, c2, c3 = st.columns(3)
    do_int = c1.checkbox("Intensity transforms (log/gamma/stretch/bit-plane)", True)
    do_hist = c1.checkbox("Histogram + HE + CLAHE", True)
    do_noise = c2.checkbox("Noise + spatial filters (PSNR/SSIM)")
    do_sharp = c2.checkbox("Sharpening (Laplacian / Unsharp)")
    do_fft = c3.checkbox("FFT filtering + spectrum")

    if do_int:
        g = st.slider("Gamma", 0.2, 3.0, 0.6, 0.1)
        planes = dp.bit_plane_slicing(img)
        show([img, dp.log_transform(img), dp.gamma_transform(img, g), dp.contrast_stretch(img),
              planes[7], planes[6], planes[5], planes[4]],
             ["Original", "Log", f"Gamma {g}", "Contrast stretch", "Bit-plane 7", "Bit-plane 6", "Bit-plane 5", "Bit-plane 4"])
    if do_hist:
        eq, cl = dp.hist_equalize(img), dp.apply_clahe(img)
        show([img, eq, cl], ["Original", "Global HE", "CLAHE"], ncols=3)
        fig, ax = plt.subplots(1, 3, figsize=(12, 3))
        for a, (im, t) in zip(ax, [(img, "Original"), (eq, "Global HE"), (cl, "CLAHE")]):
            h = dp.compute_histogram(im)
            h[0] = 0
            a.bar(range(256), h, width=1)
            a.set_title("Histogram - " + t)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    if do_noise:
        ntype = st.radio("Noise type", ["Salt & Pepper", "Gaussian"], horizontal=True)
        amt = st.slider("Noise level", 0.01, 0.15, 0.03, 0.01) if ntype == "Salt & Pepper" else st.slider("Sigma", 5, 50, 20)
        noisy = dp.add_salt_pepper(img, amt) if ntype == "Salt & Pepper" else dp.add_gaussian_noise(img, amt)
        rows = dp.evaluate_filters(img, noisy)
        show([img] + [r[3] for r in rows], ["Clean"] + [r[0] for r in rows], ncols=3)
        st.dataframe(pd.DataFrame([(r[0], round(r[1], 2), round(r[2], 4)) for r in rows], columns=["Filter", "PSNR (dB)", "SSIM"]))
    if do_sharp:
        ls, lap = dp.laplacian_sharpen(img)
        show([img, lap, ls, dp.unsharp_mask(img)], ["Original", "Laplacian", "Laplacian sharpened", "Unsharp mask"])
    if do_fft:
        cutoff = st.slider("Cutoff D0", 5, 100, 30)
        _, spec = dp.fft_spectrum(img)
        imgs, titles = [img, dp.to_uint8(spec)], ["Original", "Magnitude spectrum"]
        for ftype in ("lowpass", "highpass"):
            for kind in ("ideal", "gaussian"):
                out, H, gs = dp.fft_filter(img, cutoff, kind, ftype)
                imgs += [out, dp.to_uint8(gs)]
                titles += [f"{kind} {ftype}", "Filtered spectrum"]
        show(imgs, titles)

with tab2:
    st.subheader("Edge detection, thresholding & morphology")
    e = ds.edge_detectors(img)
    t_otsu, otsu = ds.otsu_threshold(img)
    gt_val = st.slider("Global threshold", 0, 255, 127)
    show([img] + list(e.values()) + [ds.global_threshold(img, gt_val), ds.adaptive_threshold(img), otsu],
         ["Original"] + list(e.keys()) + [f"Global T={gt_val}", "Adaptive", f"Otsu T={t_otsu:.0f}"])
    st.markdown("**Morphological operations**")
    m1, m2, m3 = st.columns(3)
    src = m1.selectbox("Input mask", ["Otsu mask", "Brain mask (skull removed)", "Classical tumor mask"])
    kind = m2.radio("Structuring element", ["disk", "rect"], horizontal=True)
    size = m3.slider("SE size", 3, 15, 5, 2)
    final, steps = ds.classical_tumor_segmentation(img, return_steps=True)
    base = {"Otsu mask": otsu, "Brain mask (skull removed)": steps["brain_mask"], "Classical tumor mask": final}[src]
    ops = ds.morph_ops(base, kind, size)
    show([base] + list(ops.values()), ["Input"] + list(ops.keys()))
    st.markdown("**Watershed & region growing**")
    ws = ds.watershed_segmentation(steps["morphology"])
    seed = np.unravel_index(np.argmax(steps["denoised"] * (steps["brain_mask"] > 0)), img.shape)
    rg = ds.region_growing(steps["denoised"], (seed[1], seed[0]), tol=st.slider("Region-growing tolerance", 5, 60, 25))
    from skimage.segmentation import mark_boundaries
    show([mark_boundaries(img, ws, color=(1, 0, 0)), rg, ds.overlay_mask(img, final)],
         ["Watershed boundaries", "Region growing (auto seed)", "Final classical mask"], ncols=3)

with tab3:
    st.subheader("Classical (Otsu + Morphology + Watershed) vs U-Net")
    if has_tumor is not None:
        st.metric("CNN Classifier Prediction", "Tumor Detected" if has_tumor else "No Tumor Detected", f"{conf_pct}% confidence")
    unet = get_unet()
    final = ds.classical_tumor_segmentation(img)
    panels, titles = [img, ds.overlay_mask(img, final, (255, 0, 0), False)], ["Input", "Classical overlay"]
    unet_mask = None
    if unet is None:
        st.warning("models/unet.keras not found - train the model first (train_models.py). Showing classical only.")
    else:
        from evaluate import predict_slice_mask
        unet_mask = predict_slice_mask(unet, img)
        panels.append(ds.overlay_mask(img, unet_mask, (0, 200, 255), False))
        titles.append("U-Net overlay")
    if gt2d is not None:
        panels.append(ds.overlay_mask(img, gt2d, (255, 255, 0), False))
        titles.append("Ground truth")
    show(panels, titles)
    if gt2d is not None:
        from evaluate import seg_metrics
        res = {"Classical": seg_metrics(gt2d, final)}
        if unet_mask is not None:
            res["U-Net"] = seg_metrics(gt2d, unet_mask)
        st.dataframe(pd.DataFrame(res).T.round(4))
    else:
        st.caption("Upload a ground-truth mask in the sidebar to compute Dice / IoU / Precision / Recall.")
    if os.path.exists("outputs/comparison_table.csv"):
        st.markdown("**Test-set results (from evaluate.py)**")
        st.dataframe(pd.read_csv("outputs/comparison_table.csv", index_col=0))

with tab4:
    st.subheader("Quantitative tumor morphometrics (2D slice)")
    final = ds.classical_tumor_segmentation(img)
    which = st.radio("Mask source", ["Classical", "U-Net"], horizontal=True)
    mask = final
    if which == "U-Net":
        u = get_unet()
        if u is None:
            st.warning("U-Net model not found, using classical mask.")
        else:
            from evaluate import predict_slice_mask
            mask = predict_slice_mask(u, img)
    feats = ds.tumor_features(mask, img, spacing)
    st.image(ds.overlay_mask(img, mask), caption="Mask contour + bounding box", width=350)
    if feats:
        st.dataframe(pd.DataFrame(feats))
    else:
        st.info("No tumor region detected in this slice.")

    if vol8 is not None:
        st.markdown("**3D tumor volume (all axial slices)**")
        if st.button("Compute 3D volume with U-Net"):
            u = get_unet()
            if u is None:
                st.error("U-Net model not found.")
            else:
                from evaluate import predict_volume, volume_mm3
                with st.spinner("Predicting slice by slice..."):
                    m3d = predict_volume(u, vol8)
                v = volume_mm3(m3d, zooms)
                st.metric("Tumor volume", f"{v:,.0f} mm³  ({v / 1000:.2f} cm³)")
                per = (m3d > 0).sum(axis=(0, 1))
                fig, ax = plt.subplots(figsize=(8, 2.5))
                ax.plot(per)
                ax.set_xlabel("axial slice")
                ax.set_ylabel("tumor pixels")
                st.pyplot(fig)
                plt.close(fig)

with tab5:
    st.subheader("3D Brain MRI & Tumor Visualization")
    mode_3d = st.radio(
        "3D View Mode",
        ["3D Surface / Tumor Relief (2D Slice + Mask)", "3D Volume / Slice Stack (NIfTI or Synthetic Stack)"],
        horizontal=True,
    )
    mask_3d = ds.classical_tumor_segmentation(img)
    u_3d = get_unet()
    if u_3d is not None and st.checkbox("Use U-Net mask for 3D highlight", value=True):
        from evaluate import predict_slice_mask
        mask_3d = predict_slice_mask(u_3d, img)

    has_plotly = False
    try:
        import plotly.graph_objects as go
        has_plotly = True
    except ImportError:
        pass

    if mode_3d.startswith("3D Surface"):
        step = st.slider("Downsample step (faster rendering)", 2, 8, 4)
        z_scale = st.slider("Tumor elevation scale", 0.2, 3.0, 1.2, 0.1)
        sub_img = img[::step, ::step].astype(np.float32)
        sub_mask = (mask_3d[::step, ::step] > 0).astype(np.float32)
        elev = sub_img * 0.25 + sub_mask * (65.0 * z_scale)
        yy, xx = np.mgrid[0:sub_img.shape[0], 0:sub_img.shape[1]]

        if has_plotly:
            fig3d = go.Figure()
            fig3d.add_trace(go.Surface(
                x=xx, y=yy, z=elev,
                surfacecolor=np.where(sub_mask > 0, 1.0, sub_img / 255.0),
                colorscale="Magma",
                colorbar=dict(title="Intensity / Tumor"),
            ))
            fig3d.update_layout(
                title="Interactive 3D MRI Surface & Tumor Relief",
                scene=dict(xaxis_title="X", yaxis_title="Y", zaxis_title="Elevation"),
                height=520,
            )
            st.plotly_chart(fig3d, use_container_width=True)
        else:
            from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
            fig = plt.figure(figsize=(8, 6))
            ax = fig.add_subplot(111, projection="3d")
            ax.plot_surface(xx, yy, elev, cmap="inferno", linewidth=0, antialiased=True)
            ax.set_title("3D MRI Surface & Tumor Relief")
            st.pyplot(fig)
            plt.close(fig)
    else:
        if vol8 is not None and vol8.ndim == 3:
            vol_3d = vol8
            src_label = "Uploaded NIfTI 3D Volume"
        else:
            n_slices = 24
            stack = []
            for k in range(n_slices):
                scale = 0.65 + 0.35 * np.sin(np.pi * (k + 1) / (n_slices + 1))
                stack.append(np.clip(img.astype(np.float32) * scale, 0, 255).astype(np.uint8))
            vol_3d = np.stack(stack, axis=-1)
            src_label = "Simulated 3D Slice Stack from Current Slice"

        st.caption(f"Source: {src_label} — shape: {vol_3d.shape}")
        stride = st.slider("Slice step", 1, max(1, vol_3d.shape[2] // 6), max(1, vol_3d.shape[2] // 12))
        thresh = st.slider("3D voxel intensity threshold", 30, 230, 120)

        zs, ys, xs = np.where(vol_3d[::2, ::2, ::stride] >= thresh)
        max_pts = 8000
        if len(xs) > max_pts:
            idx = np.random.choice(len(xs), max_pts, replace=False)
            xs, ys, zs = xs[idx], ys[idx], zs[idx]

        if has_plotly:
            fig3d = go.Figure(data=[go.Scatter3d(
                x=xs, y=ys, z=zs,
                mode="markers",
                marker=dict(size=2.5, color=zs, colorscale="Turbo", opacity=0.75),
            )])
            fig3d.update_layout(
                title="3D Voxel / Slice Stack View",
                scene=dict(xaxis_title="X", yaxis_title="Y", zaxis_title="Slice (Z)"),
                height=520,
            )
            st.plotly_chart(fig3d, use_container_width=True)
        else:
            from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
            fig = plt.figure(figsize=(8, 6))
            ax = fig.add_subplot(111, projection="3d")
            ax.scatter(xs, ys, zs, c=zs, cmap="turbo", s=3, alpha=0.7)
            ax.set_title("3D Voxel / Slice Stack View")
            st.pyplot(fig)
            plt.close(fig)