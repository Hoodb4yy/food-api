# app.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional
import base64, io, os
from PIL import Image
import numpy as np
import tensorflow as tf
import requests

# --- Config ---
MODEL_PATH = os.environ.get("MODEL_PATH", "model") # either path to SavedModel folder or model.h5
LABELS_PATH = os.environ.get("LABELS_PATH", "labels.txt")
TARGET_SIZE = (224,224) # change if your model expects a different input size

# --- FastAPI init ---
app = FastAPI(title="Food Classifier API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# --- load labels ---
with open(LABELS_PATH, "r", encoding="utf-8") as f:
labels = [line.strip() for line in f if line.strip()]

# --- load model ---
print("Loading model from", MODEL_PATH)
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded. Input shape:", model.input_shape)

def preprocess_pil(img: Image.Image, target_size=TARGET_SIZE):
img = img.convert("RGB").resize(target_size)
arr = np.asarray(img).astype("float32") / 255.0
if len(arr.shape) == 3:
arr = np.expand_dims(arr, 0)
return arr

class PredictPayload(BaseModel):
image: str # data URL or base64 or URL
top_k: Optional[int] = 1

@app.post("/predict")
def predict(payload: PredictPayload):
img_src = payload.image
# handle data URL (data:image/jpeg;base64,...)
try:
if img_src.startswith("data:"):
header, b64 = img_src.split(",", 1)
img_bytes = base64.b64decode(b64)
img = Image.open(io.BytesIO(img_bytes))
elif img_src.startswith("http://") or img_src.startswith("https://"):
# Thunkable sometimes gives temporary URL; download it
r = requests.get(img_src, timeout=10)
r.raise_for_status()
img = Image.open(io.BytesIO(r.content))
else:
# assume raw base64 without prefix
img_bytes = base64.b64decode(img_src)
img = Image.open(io.BytesIO(img_bytes))
except Exception as e:
raise HTTPException(status_code=400, detail=f"Could not read image: {e}")

x = preprocess_pil(img, target_size=TARGET_SIZE)
preds = model.predict(x)[0]
# sort top_k
top_k = max(1, int(payload.top_k))
idxs = np.argsort(preds)[::-1][:top_k]
results = []
for i in idxs:
results.append({
"label": labels[int(i)] if i < len(labels) else str(i),
"confidence": float(preds[int(i)])
})
return {"predictions": results}