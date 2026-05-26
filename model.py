"""
model.py — CNN Architectures for EmotionAI
Two models:
  • build_emotion_cnn()  — Full CNN  (~3.5M params), best accuracy
  • build_lite_cnn()     — Lite CNN  (~400K params), real-time optimised
Input shape: (48, 48, 1)
Output:      7 softmax probabilities  (Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise)
"""

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers

EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
NUM_CLASSES = len(EMOTIONS)
INPUT_SHAPE = (48, 48, 1)


# ─── Shared helpers ────────────────────────────────────────────────────────────

def _bn_relu(x):
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    return x


def _residual_block(x, filters):
    """
    Pre-activation residual block.
    shortcut uses 1×1 conv when channel count changes.
    """
    shortcut = x
    # Main path
    x = _bn_relu(x)
    x = layers.Conv2D(filters, 3, padding="same",
                      kernel_regularizer=regularizers.l2(1e-4),
                      use_bias=False)(x)
    x = _bn_relu(x)
    x = layers.Conv2D(filters, 3, padding="same",
                      kernel_regularizer=regularizers.l2(1e-4),
                      use_bias=False)(x)
    # Shortcut projection if shape differs
    if shortcut.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, 1, padding="same",
                                 use_bias=False)(shortcut)
    x = layers.Add()([x, shortcut])
    return x


# ─── Full CNN (~3.5 M params) ─────────────────────────────────────────────────

def build_emotion_cnn(input_shape=INPUT_SHAPE, num_classes=NUM_CLASSES,
                      learning_rate=1e-3):
    """
    Block 1 : Conv64×2  → MaxPool → Dropout(0.25)
    Block 2 : Conv128×2 → MaxPool → Dropout(0.25)
    Block 3 : ResBlock(256) → MaxPool → Dropout(0.30)
    Block 4 : ResBlock(512) → MaxPool → Dropout(0.30)
    → GlobalAvgPool → Dense(512) → Dense(256) → Dense(7, softmax)
    """
    inp = layers.Input(shape=input_shape)

    # Block 1
    x = layers.Conv2D(64, 3, padding="same", use_bias=False)(inp)
    x = _bn_relu(x)
    x = layers.Conv2D(64, 3, padding="same", use_bias=False)(x)
    x = _bn_relu(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.25)(x)

    # Block 2
    x = layers.Conv2D(128, 3, padding="same", use_bias=False)(x)
    x = _bn_relu(x)
    x = layers.Conv2D(128, 3, padding="same", use_bias=False)(x)
    x = _bn_relu(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.25)(x)

    # Block 3 — residual
    x = _residual_block(x, 256)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.30)(x)

    # Block 4 — residual
    x = _residual_block(x, 512)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Dropout(0.30)(x)

    # Head
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(512, kernel_regularizer=regularizers.l2(1e-4))(x)
    x = _bn_relu(x)
    x = layers.Dropout(0.50)(x)
    x = layers.Dense(256, kernel_regularizer=regularizers.l2(1e-4))(x)
    x = _bn_relu(x)
    x = layers.Dropout(0.30)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inp, out, name="EmotionCNN_Full")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ─── Lite CNN (~400 K params) ─────────────────────────────────────────────────

def _dw_block(x, filters, strides=1, dropout=0.25):
    """Depthwise-separable convolution block."""
    x = layers.DepthwiseConv2D(3, padding="same", strides=strides,
                                use_bias=False)(x)
    x = _bn_relu(x)
    x = layers.Conv2D(filters, 1, padding="same", use_bias=False)(x)
    x = _bn_relu(x)
    x = layers.Dropout(dropout)(x)
    return x


def build_lite_cnn(input_shape=INPUT_SHAPE, num_classes=NUM_CLASSES,
                   learning_rate=1e-3):
    """
    Depthwise-separable convolutions — ~5× faster than Full CNN.
    """
    inp = layers.Input(shape=input_shape)

    x = layers.Conv2D(32, 3, padding="same", use_bias=False)(inp)
    x = _bn_relu(x)

    x = _dw_block(x, 64)
    x = layers.MaxPooling2D(2)(x)

    x = _dw_block(x, 128)
    x = layers.MaxPooling2D(2)(x)

    x = _dw_block(x, 256, dropout=0.30)
    x = layers.MaxPooling2D(2)(x)

    x = _dw_block(x, 256, dropout=0.30)
    x = layers.MaxPooling2D(2)(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256)(x)
    x = _bn_relu(x)
    x = layers.Dropout(0.40)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inp, out, name="EmotionCNN_Lite")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ─── Quick sanity check ───────────────────────────────────────────────────────
if __name__ == "__main__":
    full = build_emotion_cnn()
    lite = build_lite_cnn()
    full.summary()
    lite.summary()
    print(f"\nFull CNN params : {full.count_params():,}")
    print(f"Lite CNN params : {lite.count_params():,}")
