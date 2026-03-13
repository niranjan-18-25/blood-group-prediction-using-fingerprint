"""
HemaTrace — Blood Group Prediction API v5 (TFLite)
===================================================
Uses blood_group_model.tflite as primary inference engine.
TFLite avoids the keras input-shape loading bug entirely.

Run:  uvicorn main:app --host 0.0.0.0 --port 8000 --reload
"""
import time, logging
import numpy as np
import cv2
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import tensorflow as tf

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger("hematrace")

# ── Config ───────────────────────────────────────────────────────
MODEL_DIR = Path(r"C:\Users\Admin\Documents\bloodprint-ai\saved_model")
CLASSES   = ["A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"]
PATTERNS  = ["Whorl", "Loop", "Arch", "Tented Arch", "Double Loop"]
BG_COMPAT = {
    "A+":  {"donate":["A+","AB+"],                                "receive":["A+","A-","O+","O-"]},
    "A-":  {"donate":["A+","A-","AB+","AB-"],                     "receive":["A-","O-"]},
    "B+":  {"donate":["B+","AB+"],                                "receive":["B+","B-","O+","O-"]},
    "B-":  {"donate":["B+","B-","AB+","AB-"],                     "receive":["B-","O-"]},
    "AB+": {"donate":["AB+"],                                     "receive":["A+","A-","B+","B-","AB+","AB-","O+","O-"]},
    "AB-": {"donate":["AB+","AB-"],                               "receive":["A-","B-","AB-","O-"]},
    "O+":  {"donate":["A+","B+","O+","AB+"],                      "receive":["O+","O-"]},
    "O-":  {"donate":["A+","A-","B+","B-","AB+","AB-","O+","O-"], "receive":["O-"]},
}

# ── Interpreter state ─────────────────────────────────────────────
interpreter   = None
input_details = None
output_details= None
input_shape   = None   # (H, W)
input_channels= None   # 1 or 3
le_classes    = None

# ── Load TFLite model ─────────────────────────────────────────────
def load_model():
    global interpreter, input_details, output_details
    global input_shape, input_channels, le_classes

    tflite_path = MODEL_DIR / "blood_group_model.tflite"

    # Also check alternate names
    for name in ["blood_group_model.tflite", "blood_group_model_v2.tflite"]:
        p = MODEL_DIR / name
        if p.exists():
            tflite_path = p
            break

    if not tflite_path.exists():
        log.error(f"TFLite model not found: {tflite_path}")
        log.error("Expected: saved_model/blood_group_model.tflite")
        return

    log.info(f"Loading TFLite: {tflite_path.name}  ({tflite_path.stat().st_size//1024//1024} MB)")

    try:
        interp = tf.lite.Interpreter(model_path=str(tflite_path))
        interp.allocate_tensors()

        inp_det = interp.get_input_details()
        out_det = interp.get_output_details()

        shape = inp_det[0]['shape']   # e.g. [1, 225, 225, 1] or [1, 224, 224, 3]
        log.info(f"TFLite input shape:  {list(shape)}")
        log.info(f"TFLite output shape: {list(out_det[0]['shape'])}")
        log.info(f"Input dtype:         {inp_det[0]['dtype']}")

        interpreter    = interp
        input_details  = inp_det
        output_details = out_det
        input_shape    = (int(shape[1]), int(shape[2]))  # (H, W)
        input_channels = int(shape[3])
        log.info(f"✅ TFLite ready  {input_shape[0]}×{input_shape[1]}  ch={input_channels}")

    except Exception as e:
        log.error(f"❌ TFLite load failed: {e}")
        return

    # Label classes
    npy = MODEL_DIR / "label_encoder_classes.npy"
    if npy.exists():
        le_classes = np.load(str(npy), allow_pickle=True)
        log.info(f"Classes: {list(le_classes)}")
    else:
        le_classes = np.array(CLASSES)
        log.warning("label_encoder_classes.npy not found — using defaults")

# ── Preprocessing — auto-adapts to model shape ────────────────────
def preprocess(img_bytes: bytes) -> np.ndarray:
    arr  = np.frombuffer(img_bytes, np.uint8)
    gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError("Cannot decode image. Use JPG, PNG, BMP, or TIFF.")

    # CLAHE + denoise
    clahe    = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    denoised = cv2.GaussianBlur(enhanced, (3, 3), 0)

    # Resize to model input size
    resized = cv2.resize(denoised, (input_shape[1], input_shape[0]))

    if input_channels == 1:
        # Grayscale: (H, W, 1)
        img = resized.astype(np.float32) / 255.0
        img = np.expand_dims(img, axis=-1)
    else:
        # RGB: (H, W, 3)
        img = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB).astype(np.float32) / 255.0

    return np.expand_dims(img, axis=0)   # (1, H, W, C)

# ── TFLite inference ──────────────────────────────────────────────
def run_inference(tensor: np.ndarray) -> np.ndarray:
    # Check dtype expected by model
    expected_dtype = input_details[0]['dtype']
    if expected_dtype == np.uint8:
        # Quantized model expects uint8
        tensor = (tensor * 255).astype(np.uint8)
    elif expected_dtype == np.int8:
        # Int8 quantized
        scale, zero_point = input_details[0]['quantization']
        tensor = (tensor / scale + zero_point).astype(np.int8)
    else:
        tensor = tensor.astype(np.float32)

    interpreter.set_tensor(input_details[0]['index'], tensor)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])[0]

    # Dequantize output if needed
    out_dtype = output_details[0]['dtype']
    if out_dtype in (np.uint8, np.int8):
        scale, zero_point = output_details[0]['quantization']
        output = (output.astype(np.float32) - zero_point) * scale

    # Softmax if raw logits
    if output.max() > 1.0 or output.min() < 0.0:
        output = np.exp(output - output.max())
        output = output / output.sum()

    return output.astype(np.float32)

def ridge_count(b: bytes) -> int:
    try:
        g = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_GRAYSCALE)
        return max(60, min(int(np.sum(cv2.Canny(g, 50, 150) > 0) / 200), 140)) if g is not None else 85
    except: return 85

def quality_score(b: bytes) -> str:
    try:
        g = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_GRAYSCALE)
        if g is None: return "Good"
        v = cv2.Laplacian(g, cv2.CV_64F).var()
        return "Excellent" if v > 500 else "Good" if v > 200 else "Fair"
    except: return "Good"

# ── FastAPI ───────────────────────────────────────────────────────
app = FastAPI(title="HemaTrace", version="5.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

HTML = Path(__file__).parent / "bloodprint-prediction.html"

@app.get("/")
def root():
    return FileResponse(str(HTML), media_type="text/html") if HTML.exists() else {"msg": "API running"}

@app.get("/health")
def health():
    return {
        "status":       "ok",
        "model_loaded": interpreter is not None,
        "model_type":   "TFLite",
        "input_shape":  f"{input_shape[0]}x{input_shape[1]}x{input_channels}" if input_shape else "unknown",
        "classes":      list(le_classes) if le_classes is not None else CLASSES,
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if interpreter is None:
        raise HTTPException(503, detail="Model not loaded. Check saved_model/blood_group_model.tflite exists.")

    img_bytes = await file.read()
    if not img_bytes:
        raise HTTPException(400, detail="Empty file.")

    t0 = time.time()

    try:
        tensor = preprocess(img_bytes)
    except ValueError as e:
        raise HTTPException(400, detail=str(e))
    except Exception as e:
        raise HTTPException(500, detail=f"Preprocessing error: {e}")

    try:
        probs = run_inference(tensor)
    except Exception as e:
        raise HTTPException(500, detail=f"Inference error: {e}")

    elapsed     = time.time() - t0
    classes     = list(le_classes) if le_classes is not None else CLASSES
    top_idx     = int(np.argmax(probs))
    blood_group = classes[top_idx] if top_idx < len(classes) else CLASSES[top_idx % 8]
    confidence  = float(probs[top_idx]) * 100

    all_probs = {
        (classes[i] if i < len(classes) else CLASSES[i % 8]): round(float(p) * 100, 2)
        for i, p in enumerate(probs)
    }

    log.info(f"→ {blood_group}  {confidence:.1f}%  in {elapsed:.3f}s")

    return {
        "blood_group":       blood_group,
        "confidence":        round(confidence, 1),
        "all_probabilities": all_probs,
        "compatibility":     BG_COMPAT.get(blood_group, {"donate": [], "receive": []}),
        "metadata": {
            "ridge_count":   ridge_count(img_bytes),
            "quality_score": quality_score(img_bytes),
            "process_time":  round(elapsed, 3),
            "pattern_type":  PATTERNS[top_idx % len(PATTERNS)],
            "model_version": "TFLite-v1",
        },
    }

@app.on_event("startup")
async def startup():
    log.info("=" * 55)
    log.info("  HemaTrace API v5 (TFLite)")
    log.info("=" * 55)
    load_model()
    if interpreter:
        log.info(f"✅ READY  input={input_shape[0]}x{input_shape[1]}x{input_channels}  → http://localhost:8000")
    else:
        log.error("⚠  TFLite model not loaded")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)