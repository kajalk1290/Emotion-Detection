"""
data_preprocessing.py — FER-2013 Dataset Loading & Augmentation
----------------------------------------------------------------
Expected dataset layout (Kaggle msambare/fer2013):

    fer2013/
    ├── train/
    │   ├── Angry/     (*.jpg / *.png)
    │   ├── Disgust/
    │   ├── Fear/
    │   ├── Happy/
    │   ├── Neutral/
    │   ├── Sad/
    │   └── Surprise/
    └── test/
        ├── Angry/
        └── ...

Public API
----------
    load_data(dataset_path)
        → (X_train, y_train), (X_val, y_val), (X_test, y_test)

    get_data_generators(X_train, y_train, X_val, y_val, batch_size)
        → train_gen, val_gen

    compute_class_weights(y_train_ohe)
        → dict  {0: w0, 1: w1, …, 6: w6}
"""

import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ── Constants ─────────────────────────────────────────────────────────────────

EMOTIONS    = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
IMG_SIZE    = 48
NUM_CLASSES = len(EMOTIONS)
VAL_SPLIT   = 0.15   # 15 % of training images used for validation


# ── Internal helpers ──────────────────────────────────────────────────────────

def _clahe():
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def _load_split(root: str) -> tuple:
    """
    Load all images from  root/<EmotionClass>/*.jpg  folders.

    Returns
    -------
    X : np.ndarray  shape (N, 48, 48, 1)  float32  [0, 1]
    y : np.ndarray  shape (N,)            int       class indices
    """
    X, y = [], []
    clahe = _clahe()

    for idx, emotion in enumerate(EMOTIONS):
        folder = os.path.join(root, emotion)
        if not os.path.isdir(folder):
            # Try case-insensitive match
            for d in os.listdir(root):
                if d.lower() == emotion.lower() and os.path.isdir(os.path.join(root, d)):
                    folder = os.path.join(root, d)
                    break
            else:
                print(f"  ⚠️  Folder nahi mila: {folder}  (skip)")
                continue

        loaded = 0
        for fname in os.listdir(folder):
            if not fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                continue
            img_path = os.path.join(folder, fname)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = clahe.apply(img)
            X.append(img)
            y.append(idx)
            loaded += 1

        print(f"  ✅  {emotion:10s}: {loaded:5d} images")

    if len(X) == 0:
        raise ValueError(
            f"Koi bhi image nahi mili '{root}' mein. "
            "FER-2013 dataset sahi jagah rakha hai? "
            "Expected: fer2013/train/<EmotionClass>/*.jpg"
        )

    X = np.array(X, dtype=np.float32)[:, :, :, np.newaxis] / 255.0
    y = np.array(y, dtype=np.int32)
    return X, y


# ── Public API ────────────────────────────────────────────────────────────────

def load_data(dataset_path: str = "fer2013"):
    """
    Load FER-2013 from  dataset_path/train/  and  dataset_path/test/.

    Returns
    -------
    (X_train, y_train_ohe), (X_val, y_val_ohe), (X_test, y_test_ohe)
        • X_*  : float32 numpy arrays  (N, 48, 48, 1)
        • y_*  : one-hot encoded       (N, 7)
    """
    train_root = os.path.join(dataset_path, "train")
    test_root  = os.path.join(dataset_path, "test")

    if not os.path.isdir(train_root):
        raise FileNotFoundError(
            f"Train folder nahi mila: '{train_root}'\n"
            "Kaggle se FER-2013 download karo aur extract karo."
        )

    print(f"\n📦  Training data load ho raha hai  ({train_root}) …")
    X_all, y_all = _load_split(train_root)

    # Stratified train / val split
    X_train, X_val, y_train, y_val = train_test_split(
        X_all, y_all,
        test_size=VAL_SPLIT,
        stratify=y_all,
        random_state=42,
    )

    if os.path.isdir(test_root):
        print(f"\n📦  Test data load ho raha hai  ({test_root}) …")
        X_test, y_test = _load_split(test_root)
    else:
        # Fallback: carve 15 % of train as test
        print(f"\n⚠️   Test folder nahi mila — train data ka 15% use kiya jaayega test ke liye.")
        X_train, X_test, y_train, y_test = train_test_split(
            X_train, y_train,
            test_size=0.15,
            stratify=y_train,
            random_state=0,
        )

    print(
        f"\n  Train : {X_train.shape[0]:,}  |  "
        f"Val : {X_val.shape[0]:,}  |  "
        f"Test : {X_test.shape[0]:,}\n"
    )

    return (
        (X_train, to_categorical(y_train, NUM_CLASSES)),
        (X_val,   to_categorical(y_val,   NUM_CLASSES)),
        (X_test,  to_categorical(y_test,  NUM_CLASSES)),
    )


def get_data_generators(X_train, y_train, X_val, y_val, batch_size: int = 64):
    """
    Create augmented Keras ImageDataGenerators.

    Returns
    -------
    train_gen, val_gen
    """
    train_datagen = ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.10,
        height_shift_range=0.10,
        horizontal_flip=True,
        zoom_range=0.10,
        shear_range=0.05,
        brightness_range=[0.85, 1.15],
    )
    val_datagen = ImageDataGenerator()   # no augmentation for validation

    train_gen = train_datagen.flow(X_train, y_train, batch_size=batch_size, shuffle=True)
    val_gen   = val_datagen.flow(X_val,   y_val,   batch_size=batch_size, shuffle=False)

    return train_gen, val_gen


def compute_class_weights(y_train_ohe: np.ndarray) -> dict:
    """
    Compute inverse-frequency class weights to handle class imbalance.

    Parameters
    ----------
    y_train_ohe : one-hot encoded labels  (N, 7)

    Returns
    -------
    dict  {0: w0, 1: w1, …, 6: w6}
    """
    y_int = np.argmax(y_train_ohe, axis=1)
    classes = np.arange(NUM_CLASSES)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_int)
    return dict(enumerate(weights))


# ── Quick sanity check ────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "fer2013"
    (Xtr, ytr), (Xv, yv), (Xte, yte) = load_data(path)
    print("X_train:", Xtr.shape, "y_train:", ytr.shape)
    print("X_val  :", Xv.shape,  "y_val  :", yv.shape)
    print("X_test :", Xte.shape, "y_test :", yte.shape)
    cw = compute_class_weights(ytr)
    print("Class weights:", cw)
