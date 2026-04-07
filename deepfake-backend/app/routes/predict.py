from fastapi import APIRouter, File, HTTPException, UploadFile

from app.services.model_loader import ModelService
from app.utils.preprocess import preprocess_image_bytes, preprocess_video_bytes

router = APIRouter(prefix="", tags=["prediction"])

ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png"}
ALLOWED_VIDEO_TYPES = {"video/mp4", "video/quicktime"}  # MOV is often quicktime


def _format_response(real_prob: float, fake_prob: float):
    prediction = "Real" if real_prob >= fake_prob else "Fake"
    confidence = max(real_prob, fake_prob)
    return {
        "prediction": prediction,
        "confidence": round(confidence * 100, 2),
        "real_prob": round(real_prob * 100, 2),
        "fake_prob": round(fake_prob * 100, 2),
    }


def register_routes(model_service: ModelService) -> APIRouter:
    @router.post("/predict")
    async def predict(file: UploadFile = File(...)):
        if file.content_type not in ALLOWED_IMAGE_TYPES:
            raise HTTPException(status_code=400, detail="Only JPG/PNG images are supported for /predict")

        try:
            file_bytes = await file.read()
            input_tensor = preprocess_image_bytes(file_bytes)
            real_prob, fake_prob = model_service.predict_proba(input_tensor)
            return _format_response(real_prob, fake_prob)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Prediction failed: {str(exc)}")

    @router.post("/predict-video")
    async def predict_video(file: UploadFile = File(...)):
        if file.content_type not in ALLOWED_VIDEO_TYPES:
            raise HTTPException(status_code=400, detail="Only MP4/MOV videos are supported for /predict-video")

        try:
            file_bytes = await file.read()
            input_tensor = preprocess_video_bytes(file_bytes)
            real_prob, fake_prob = model_service.predict_proba(input_tensor)
            result = _format_response(real_prob, fake_prob)
            result["note"] = "Prediction based on first extracted frame"
            return result
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Video prediction failed: {str(exc)}")

    @router.get("/health")
    async def health_check():
        return {"status": "ok"}

    return router
