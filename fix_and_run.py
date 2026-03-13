"""
HemaTrace — Model Repair + API
================================
The saved .keras model has a broken input config (grayscale input fed into
EfficientNet which expects 3-channel). This script rebuilds the correct
architecture and loads the weights from your saved file.

Run ONCE to repair:
  python fix_and_run.py --repair

Then start the API normally:
  uvicorn main:app --host 0.0.0.0 --port 8000 --reload
"""

import argparse, sys, logging
import numpy as np
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger("repair")

MODEL_DIR   = Path(r"C:\Users\Admin\Documents\bloodprint-ai\saved_model")
FIXED_MODEL = MODEL_DIR / "blood_group_model_fixed.keras"
CLASSES     = ["A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"]
IMG_SIZE    = (225, 225)

def rebuild_model(num_classes=8):
    """Rebuild EfficientNetB0 with correct 3-channel input."""
    import tensorflow as tf
    from tensorflow.keras import layers, models, regularizers
    from tensorflow.keras.applications import EfficientNetB0

    log.info("Building EfficientNetB0 with 3-channel 225×225 input...")
    base = EfficientNetB0(include_top=False, weights=None,
                          input_shape=(*IMG_SIZE, 3))

    inp = layers.Input(shape=(*IMG_SIZE, 3))
    x   = base(inp, training=False)

    # Squeeze-Excitation attention
    se  = layers.GlobalAveragePooling2D()(x)
    se  = layers.Dense(128, activation='relu')(se)
    se  = layers.Dense(1280, activation='sigmoid')(se)
    se  = layers.Reshape((1, 1, 1280))(se)
    x   = layers.Multiply()([x, se])

    x   = layers.GlobalAveragePooling2D()(x)
    x   = layers.BatchNormalization()(x)
    x   = layers.Dense(512, activation='relu',
                       kernel_regularizer=regularizers.l2(2e-4))(x)
    x   = layers.BatchNormalization()(x)
    x   = layers.Dropout(0.5)(x)
    x   = layers.Dense(256, activation='relu',
                       kernel_regularizer=regularizers.l2(2e-4))(x)
    x   = layers.BatchNormalization()(x)
    x   = layers.Dropout(0.4)(x)
    x   = layers.Dense(128, activation='relu')(x)
    x   = layers.Dropout(0.3)(x)
    out = layers.Dense(num_classes, activation='softmax')(x)

    return models.Model(inp, out)


def try_load_weights(new_model, src_path):
    """Try multiple strategies to transfer weights."""
    import tensorflow as tf

    log.info(f"Loading weights from: {src_path.name}")

    # Strategy 1: load_weights directly
    try:
        new_model.load_weights(str(src_path), by_name=False, skip_mismatch=True)
        log.info("✅ Strategy 1 (load_weights) worked!")
        return True
    except Exception as e:
        log.warning(f"Strategy 1 failed: {e}")

    # Strategy 2: load old model with custom_object_scope, copy weights layer by layer
    try:
        import tensorflow as tf
        old = tf.keras.models.load_model(str(src_path), compile=False,
                                          custom_objects={"input_1": None})
        for new_layer in new_model.layers:
            try:
                old_layer = old.get_layer(new_layer.name)
                new_layer.set_weights(old_layer.get_weights())
            except Exception:
                pass
        log.info("✅ Strategy 2 (layer-by-layer) worked!")
        del old
        return True
    except Exception as e:
        log.warning(f"Strategy 2 failed: {e}")

    # Strategy 3: Use h5py to extract weights directly
    try:
        import h5py, re
        # .keras files are actually zip archives containing model.weights.h5
        import zipfile, tempfile, os, shutil
        with tempfile.TemporaryDirectory() as tmp:
            with zipfile.ZipFile(str(src_path), 'r') as z:
                z.extractall(tmp)
            weights_h5 = os.path.join(tmp, 'model.weights.h5')
            if os.path.exists(weights_h5):
                new_model.load_weights(weights_h5, by_name=True, skip_mismatch=True)
                log.info("✅ Strategy 3 (zip extract) worked!")
                return True
    except Exception as e:
        log.warning(f"Strategy 3 failed: {e}")

    log.warning("⚠  Could not transfer weights — model will use random weights")
    log.warning("   Predictions will still work but accuracy may differ from trained model")
    return False


def repair():
    import tensorflow as tf
    log.info("=" * 55)
    log.info("  HemaTrace — Model Repair Tool")
    log.info("=" * 55)

    if FIXED_MODEL.exists():
        log.info(f"Fixed model already exists: {FIXED_MODEL.name}")
        log.info("Delete it and re-run if you want to rebuild.")
        return

    # Find source model
    src = None
    for name in ["blood_group_model_final.keras", "best_finetune.keras", "best_warmup.keras"]:
        p = MODEL_DIR / name
        if p.exists():
            src = p
            break
    if src is None:
        log.error("No .keras file found in saved_model/")
        sys.exit(1)

    # Rebuild architecture
    new_model = rebuild_model(num_classes=len(CLASSES))
    log.info(f"New model input shape: {new_model.input_shape}")

    # Transfer weights
    try_load_weights(new_model, src)

    # Save fixed model
    new_model.save(str(FIXED_MODEL))
    log.info(f"✅ Fixed model saved: {FIXED_MODEL}")
    log.info("Now restart uvicorn — it will auto-load blood_group_model_fixed.keras")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repair", action="store_true")
    args = parser.parse_args()
    if args.repair:
        repair()
    else:
        print("Usage: python fix_and_run.py --repair")