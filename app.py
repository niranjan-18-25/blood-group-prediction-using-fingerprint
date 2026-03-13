"""
FastAPI backend — exposes the model as a REST API.
Run: uvicorn app:app --host 0.0.0.0 --port 8000

Android calls: POST /predict  with multipart fingerprint image
"""
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import cv2
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder
from pathlib import Path
import tempfile, shutil

app = FastAPI(title="BloodPrint API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

MODEL_PATH = "saved_model/blood_group_model_final.h5"
LE_PATH = "saved_model/label_encoder_classes.npy"
IMG_SIZE = (224, 224)

# Load model once on startup
model = tf.keras.models.load_model(MODEL_PATH)
le = LabelEncoder()
le.classes_ = np.load(LE_PATH, allow_pickle=True)


def preprocess(image_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Invalid image")
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img = clahe.apply(img)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    img = cv2.resize(img, IMG_SIZE).astype(np.float32) / 255.0
    return np.expand_dims(img, 0)


@app.get("/health")
def health(): return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(400, "File must be an image")
    data = await file.read()
    inp = preprocess(data)
    probs = model.predict(inp)[0]
    idx = int(np.argmax(probs))
    return {
        "blood_group": le.inverse_transform([idx])[0],
        "confidence":  round(float(probs[idx]) * 100, 1),
        "all_probs":   {
            le.inverse_transform([i])[0]: round(float(p) * 100, 1)
            for i, p in enumerate(probs)
        }
    }