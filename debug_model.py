import os, sys
from pathlib import Path

MODEL_DIR = Path(r"C:\Users\Admin\Documents\bloodprint-ai\saved_model")

print("=" * 60)
print("  HemaTrace — Model Debug Tool")
print("=" * 60)

# 1. Check folder exists
print(f"\n[1] Model directory: {MODEL_DIR}")
print(f"    Exists: {MODEL_DIR.exists()}")

if not MODEL_DIR.exists():
    print("\n❌ FOLDER NOT FOUND — check path above")
    sys.exit(1)

# 2. List all files
print(f"\n[2] Files found in saved_model/:")
files = list(MODEL_DIR.iterdir())
if not files:
    print("    ❌ FOLDER IS EMPTY")
    sys.exit(1)
for f in sorted(files):
    size_mb = f.stat().st_size / 1024 / 1024
    print(f"    {f.name:<45}  {size_mb:.1f} MB")

# 3. Try loading each keras file
print(f"\n[3] Attempting to load model...")
import tensorflow as tf
print(f"    TensorFlow version: {tf.__version__}")

loaded = False
for name in ["blood_group_model_final.keras","best_finetune.keras",
             "best_warmup.keras","blood_group_model_v2.keras"]:
    p = MODEL_DIR / name
    if not p.exists():
        print(f"    SKIP  {name}  (not found)")
        continue
    print(f"    Trying {name} ...", end=" ", flush=True)
    try:
        m = tf.keras.models.load_model(str(p))
        print(f"✅ LOADED   input={m.input_shape}  output={m.output_shape}")
        loaded = True
        break
    except Exception as e:
        print(f"❌ FAILED")
        print(f"           Error: {e}")

# 4. Check label encoder
print(f"\n[4] Label encoder classes:")
npy = MODEL_DIR / "label_encoder_classes.npy"
if npy.exists():
    import numpy as np
    classes = np.load(str(npy), allow_pickle=True)
    print(f"    ✅ Found: {list(classes)}")
else:
    print(f"    ⚠  Not found — will use defaults")

# 5. Summary
print(f"\n{'=' * 60}")
if loaded:
    print("  ✅ Model loads OK — server should work!")
    print("  If still getting 503, restart uvicorn.")
else:
    print("  ❌ Model FAILED to load")
    print("  Fix the error above, then restart uvicorn.")
print("=" * 60)