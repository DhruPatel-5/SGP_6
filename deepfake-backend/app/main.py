from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from torchvision import transforms
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIST = PROJECT_ROOT / "deepfake-ui" / "dist"
MODEL_CANDIDATES = [
    PROJECT_ROOT / "models" / "best_model-v3.pt",
    PROJECT_ROOT / "models" / "best_model.pt",
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

app = FastAPI(title="Deepfake Detector API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


preprocess = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def load_model() -> tuple[torch.nn.Module | None, str | None]:
    for model_path in MODEL_CANDIDATES:
        if not model_path.exists():
            continue

        weights = EfficientNet_B0_Weights.IMAGENET1K_V1
        model = efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = torch.nn.Sequential(
            torch.nn.Dropout(0.4),
            torch.nn.Linear(in_features, 2),
        )
        state_dict = torch.load(model_path, map_location=DEVICE)
        model.load_state_dict(state_dict)
        model.to(DEVICE)
        model.eval()
        return model, model_path.name

    return None, None


MODEL, MODEL_NAME = load_model()


def _predict_with_model(image: Image.Image) -> dict:
    assert MODEL is not None
    tensor = preprocess(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = MODEL(tensor)
        probabilities = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()

    real_prob = float(probabilities[0] * 100)
    fake_prob = float(probabilities[1] * 100)
    prediction = "Fake" if fake_prob >= real_prob else "Real"
    confidence = max(real_prob, fake_prob)
    return {
        "prediction": prediction,
        "confidence": round(confidence, 2),
        "real_prob": round(real_prob, 2),
        "fake_prob": round(fake_prob, 2),
        "note": f"Model: {MODEL_NAME}",
    }


def _predict_with_fallback(image: Image.Image) -> dict:
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    brightness = float(rgb.mean())
    contrast = float(rgb.std())

    fake_prob = np.clip(0.25 + (0.35 * (1.0 - brightness)) + (0.25 * contrast), 0.05, 0.95)
    real_prob = 1.0 - fake_prob
    prediction = "Fake" if fake_prob >= real_prob else "Real"
    confidence = max(real_prob, fake_prob) * 100
    return {
        "prediction": prediction,
        "confidence": round(confidence, 2),
        "real_prob": round(real_prob * 100, 2),
        "fake_prob": round(fake_prob * 100, 2),
        "note": "Fallback heuristic used because no trained checkpoint was found.",
    }


def predict_image_bytes(data: bytes) -> dict:
    image = Image.open(io.BytesIO(data)).convert("RGB")
    if MODEL is not None:
        return _predict_with_model(image)
    return _predict_with_fallback(image)


def predict_video_bytes(data: bytes) -> dict:
    temp_path = PROJECT_ROOT / "_upload_video_temp.mp4"
    temp_path.write_bytes(data)
    try:
        capture = cv2.VideoCapture(str(temp_path))
        ok, frame = capture.read()
        capture.release()
        if not ok:
            raise HTTPException(status_code=400, detail="Could not read the first video frame.")

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(frame_rgb)
        result = _predict_with_model(image) if MODEL is not None else _predict_with_fallback(image)
        result["note"] = f"Video analyzed from first frame. {result['note']}"
        return result
    finally:
        if temp_path.exists():
            temp_path.unlink()


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model_loaded": MODEL is not None,
        "model_name": MODEL_NAME,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")
    return predict_image_bytes(data)


@app.post("/predict-video")
async def predict_video(file: UploadFile = File(...)) -> dict:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")
    return predict_video_bytes(data)


if FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")


@app.get("/")
def index() -> FileResponse:
    index_file = FRONTEND_DIST / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend bundle not found.")
    return FileResponse(index_file)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)