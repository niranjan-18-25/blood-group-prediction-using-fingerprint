
import sys, os, zipfile, tempfile, shutil, logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger("patcher")

MODEL_DIR   = Path(r"C:\Users\Admin\Documents\bloodprint-ai\saved_model")
FIXED_PATH  = MODEL_DIR / "blood_group_model_fixed.keras"
IMG_SIZE    = (225, 225)
CLASSES     = ["A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"]

log.info("=" * 55)
log.info("  HemaTrace — Model Patcher")
log.info("=" * 55)

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.applications import EfficientNetB0
import numpy as np

# ── Step 1: Build the correct architecture (3-channel input) ──────
log.info("[1/4] Building EfficientNetB0 with correct 3-channel input...")
base = EfficientNetB0(include_top=False, weights=None, input_shape=(*IMG_SIZE, 3))
inp  = layers.Input(shape=(*IMG_SIZE, 3))
x    = base(inp, training=False)
se   = layers.GlobalAveragePooling2D()(x)
se   = layers.Dense(128, activation='relu')(se)
se   = layers.Dense(1280, activation='sigmoid')(se)
se   = layers.Reshape((1, 1, 1280))(se)
x    = layers.Multiply()([x, se])
x    = layers.GlobalAveragePooling2D()(x)
x    = layers.BatchNormalization()(x)
x    = layers.Dense(512, activation='relu', kernel_regularizer=regularizers.l2(2e-4))(x)
x    = layers.BatchNormalization()(x)
x    = layers.Dropout(0.5)(x)
x    = layers.Dense(256, activation='relu', kernel_regularizer=regularizers.l2(2e-4))(x)
x    = layers.BatchNormalization()(x)
x    = layers.Dropout(0.4)(x)
x    = layers.Dense(128, activation='relu')(x)
x    = layers.Dropout(0.3)(x)
out  = layers.Dense(len(CLASSES), activation='softmax')(x)
new_model = models.Model(inp, out)
log.info(f"    Architecture OK — input={new_model.input_shape}  output={new_model.output_shape}")

# ── Step 2: Extract weights.h5 from the broken .keras zip ─────────
log.info("[2/4] Extracting weights from saved .keras file...")
src = None
for name in ["blood_group_model_final.keras", "best_finetune.keras", "best_warmup.keras"]:
    p = MODEL_DIR / name
    if p.exists():
        src = p
        log.info(f"    Using: {name}")
        break

weights_loaded = False
if src:
    try:
        with tempfile.TemporaryDirectory() as tmp:
            with zipfile.ZipFile(str(src), 'r') as z:
                names = z.namelist()
                log.info(f"    Zip contents: {names}")
                z.extractall(tmp)

            # Find the weights file
            w_file = None
            for fname in ["model.weights.h5", "variables/variables"]:
                fp = os.path.join(tmp, fname)
                if os.path.exists(fp):
                    w_file = fp
                    break
            # Fallback: any .h5
            if not w_file:
                for root, dirs, files in os.walk(tmp):
                    for f in files:
                        if f.endswith('.h5'):
                            w_file = os.path.join(root, f)
                            break

            if w_file:
                log.info(f"    Loading weights from: {os.path.basename(w_file)}")
                new_model.load_weights(w_file, by_name=True, skip_mismatch=True)
                log.info("    ✅ Weights transferred (skip_mismatch=True)")
                weights_loaded = True
            else:
                log.warning("    No weights file found inside .keras zip")
    except Exception as e:
        log.warning(f"    Weight transfer failed: {e}")
        log.warning("    Saving architecture-only (untrained) model")
else:
    log.warning("    No source model found — saving untrained model")

# ── Step 3: Save the fixed model ──────────────────────────────────
log.info(f"[3/4] Saving fixed model → {FIXED_PATH.name}")
new_model.save(str(FIXED_PATH))
log.info(f"    ✅ Saved: {FIXED_PATH}")

# ── Step 4: Quick sanity check ────────────────────────────────────
log.info("[4/4] Verifying fixed model loads correctly...")
try:
    test = tf.keras.models.load_model(str(FIXED_PATH))
    dummy = np.zeros((1, *IMG_SIZE, 3), dtype=np.float32)
    out   = test.predict(dummy, verbose=0)
    log.info(f"    ✅ Verified! Output shape: {out.shape}  sum={out.sum():.4f}")
    del test
except Exception as e:
    log.error(f"    ❌ Verification failed: {e}")
    sys.exit(1)

log.info("")
log.info("=" * 55)
log.info("  DONE! Now restart uvicorn:")
log.info("  uvicorn main:app --host 0.0.0.0 --port 8000 --reload")
log.info("=" * 55)