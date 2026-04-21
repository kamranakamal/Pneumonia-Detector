from fastapi import FastAPI, Request, UploadFile, File
from fastapi.responses import JSONResponse
import onnxruntime as ort
from PIL import Image
import numpy as np
import io
import time
from torchvision import transforms
from collections import deque
from fastapi.staticfiles import StaticFiles

app = FastAPI()

import logging
import time

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("inference")


session = ort.InferenceSession("model.onnx")
input_name = session.get_inputs()[0].name

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])


request_count = 0
latencies = deque(maxlen=100)  # last 100 requests

THRESHOLD = 0.5
dummy = np.zeros((1, 3, 224, 224), dtype=np.float32)
session.run(None, {input_name: dummy})

def sigmoid(x):
    return 1 / (1 + np.exp(-x))


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    global request_count

    start = time.time()

    image = Image.open(io.BytesIO(await file.read())).convert("RGB")
    x = transform(image).unsqueeze(0).numpy().astype(np.float32)

    outputs = session.run(None, {input_name: x})
    logit = outputs[0][0][0]

    prob = sigmoid(logit)
    pred = "PNEUMONIA" if prob >= THRESHOLD else "NORMAL"

    latency = (time.time() - start) * 1000

    request_count += 1
    latencies.append(latency)

    logger.info({
        "prediction": pred,
        "prob": float(prob),
        "latency_ms": round(latency, 2)
    })

    return {
        "prediction": pred,
        "probability": float(prob),
        "latency_ms": round(latency, 2)
    }


@app.get("/metrics")
def metrics():
    if len(latencies) == 0:
        avg_latency = 0
    else:
        avg_latency = sum(latencies) / len(latencies)

    return {
        "total_requests": request_count,
        "avg_latency_ms": round(avg_latency, 2),
        "last_latency_ms": round(latencies[-1], 2) if latencies else 0
    }



app.mount("/", StaticFiles(directory="static", html=True), name="static")
