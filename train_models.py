"""
Module 3 - Deep learning: CNN classifier (tumor / no tumor) + U-Net segmentation (Keras / TensorFlow).
Run in Colab (GPU):   !python train_models.py
Needs data/slices.npz  (create it with: python data_utils.py <dataset_root> <num_patients>)
"""
import os
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorflow.keras import layers, models
from sklearn.metrics import classification_report, confusion_matrix

SEED = 42
MIN_TUMOR_PX = 30
os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)


# ----------------------------------------------------------- losses / metrics
def dice_coef(y_true, y_pred, smooth=1.0):
    y_true = tf.reshape(tf.cast(y_true, tf.float32), [-1])
    y_pred = tf.reshape(y_pred, [-1])
    inter = tf.reduce_sum(y_true * y_pred)
    return (2.0 * inter + smooth) / (tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) + smooth)


def dice_loss(y_true, y_pred):
    return 1.0 - dice_coef(y_true, y_pred)


def bce_dice_loss(y_true, y_pred):
    bce = tf.reduce_mean(tf.keras.losses.binary_crossentropy(y_true, y_pred))
    return bce + dice_loss(y_true, y_pred)


def iou_metric(y_true, y_pred, smooth=1.0):
    y_true = tf.reshape(tf.cast(y_true, tf.float32), [-1])
    y_pred = tf.reshape(tf.cast(y_pred > 0.5, tf.float32), [-1])
    inter = tf.reduce_sum(y_true * y_pred)
    union = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) - inter
    return (inter + smooth) / (union + smooth)


# ----------------------------------------------------------- models
def conv_block(x, f):
    x = layers.Conv2D(f, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(f, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    return x


def build_unet(input_shape=(128, 128, 1), base=16):
    inp = layers.Input(input_shape)
    skips, x = [], inp
    for i in range(4):                                    # encoder
        x = conv_block(x, base * 2 ** i)
        skips.append(x)
        x = layers.MaxPooling2D()(x)
    x = conv_block(x, base * 16)                          # bottleneck
    for i in reversed(range(4)):                          # decoder
        x = layers.Conv2DTranspose(base * 2 ** i, 2, strides=2, padding="same")(x)
        x = layers.Concatenate()([x, skips[i]])
        x = conv_block(x, base * 2 ** i)
    out = layers.Conv2D(1, 1, activation="sigmoid")(x)
    return models.Model(inp, out, name="unet")


def build_cnn(input_shape=(128, 128, 1)):
    m = models.Sequential([
        layers.Input(input_shape),
        layers.Conv2D(32, 3, activation="relu", padding="same"), layers.BatchNormalization(), layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu", padding="same"), layers.BatchNormalization(), layers.MaxPooling2D(),
        layers.Conv2D(128, 3, activation="relu", padding="same"), layers.BatchNormalization(), layers.MaxPooling2D(),
        layers.GlobalAveragePooling2D(),
        layers.Dense(64, activation="relu"), layers.Dropout(0.4),
        layers.Dense(1, activation="sigmoid"),
    ], name="cnn_classifier")
    return m


# ----------------------------------------------------------- data
def load_split(path="data/slices.npz"):
    d = np.load(path)
    X, Y, pid = d["X"], d["Y"], d["pid"]
    rng = np.random.default_rng(SEED)
    pats = np.unique(pid)
    rng.shuffle(pats)
    n = len(pats)
    n_test, n_val = max(1, int(0.15 * n)), max(1, int(0.15 * n))
    test_p, val_p, train_p = pats[:n_test], pats[n_test:n_test + n_val], pats[n_test + n_val:]
    idx = lambda ps: np.where(np.isin(pid, ps))[0]            # split by PATIENT (no leakage)
    tr, va, te = idx(train_p), idx(val_p), idx(test_p)
    np.savez("models/split.npz", train=tr, val=va, test=te)
    return X, Y, tr, va, te


def prep(X):
    return (X.astype("float32") / 255.0)[..., None]


def plot_history(h, keys, title, path):
    fig, axes = plt.subplots(1, len(keys), figsize=(5 * len(keys), 4))
    axes = np.atleast_1d(axes)
    for ax, k in zip(axes, keys):
        ax.plot(h.history[k], label="train")
        ax.plot(h.history["val_" + k], label="val")
        ax.set_title(f"{title} - {k}")
        ax.set_xlabel("epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ----------------------------------------------------------- training
def main(unet_epochs=15, cnn_epochs=10, batch=16):
    tf.keras.utils.set_random_seed(SEED)
    print("GPU:", tf.config.list_physical_devices("GPU"))
    X, Y, tr, va, te = load_split()
    Xtr, Ytr = prep(X[tr]), Y[tr][..., None].astype("float32")
    Xva, Yva = prep(X[va]), Y[va][..., None].astype("float32")
    Xte, Yte = prep(X[te]), Y[te][..., None].astype("float32")
    # simple augmentation: horizontal flip
    Xtr = np.concatenate([Xtr, Xtr[:, :, ::-1]])
    Ytr = np.concatenate([Ytr, Ytr[:, :, ::-1]])
    print("train/val/test slices:", len(Xtr), len(Xva), len(Xte))

    # ---- U-Net
    unet = build_unet()
    unet.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=bce_dice_loss, metrics=[dice_coef, iou_metric])
    cb = [tf.keras.callbacks.ModelCheckpoint("models/unet.keras", monitor="val_dice_coef", mode="max", save_best_only=True),
          tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3)]
    h = unet.fit(Xtr, Ytr, validation_data=(Xva, Yva), epochs=unet_epochs, batch_size=batch, callbacks=cb)
    plot_history(h, ["loss", "dice_coef", "iou_metric"], "U-Net", "outputs/unet_history.png")
    best = tf.keras.models.load_model("models/unet.keras", compile=False)
    best.compile(loss=bce_dice_loss, metrics=[dice_coef, iou_metric])
    print("U-Net TEST [loss, dice, iou]:", best.evaluate(Xte, Yte, verbose=0))

    # ---- CNN classifier (label = slice contains tumor)
    lab = lambda Yb: (Yb.reshape(len(Yb), -1).sum(1) >= MIN_TUMOR_PX).astype("float32")
    ctr, cva, cte = lab(Ytr), lab(Yva), lab(Yte)
    cnn = build_cnn()
    cnn.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=["accuracy"])
    cb2 = [tf.keras.callbacks.ModelCheckpoint("models/cnn.keras", monitor="val_accuracy", mode="max", save_best_only=True)]
    h2 = cnn.fit(Xtr, ctr, validation_data=(Xva, cva), epochs=cnn_epochs, batch_size=32, callbacks=cb2)
    plot_history(h2, ["loss", "accuracy"], "CNN", "outputs/cnn_history.png")
    best_cnn = tf.keras.models.load_model("models/cnn.keras", compile=False)
    pred = (best_cnn.predict(Xte, verbose=0).ravel() > 0.5).astype(int)
    print("CNN confusion matrix:\n", confusion_matrix(cte, pred))
    print(classification_report(cte, pred, target_names=["No tumor", "Tumor"], zero_division=0))
    print("Done. Models saved in models/, plots in outputs/")


if __name__ == "__main__":
    main()
