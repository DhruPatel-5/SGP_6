from io import BytesIO

import cv2
import torch
from PIL import Image
from torchvision import transforms

# ImageNet normalization stats used for EfficientNet preprocessing
IMAGE_MEAN = [0.485, 0.456, 0.406]
IMAGE_STD = [0.229, 0.224, 0.225]

transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD),
    ]
)


def preprocess_image_bytes(file_bytes: bytes) -> torch.Tensor:
    image = Image.open(BytesIO(file_bytes)).convert("RGB")
    tensor = transform(image).unsqueeze(0)
    return tensor


def preprocess_video_bytes(video_bytes: bytes) -> torch.Tensor:
    # Use a temp file for reliable first-frame extraction from video containers.
    import os
    import tempfile

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_file:
        tmp_file.write(video_bytes)
        tmp_path = tmp_file.name

    try:
        cap = cv2.VideoCapture(tmp_path)
        success, frame = cap.read()
        cap.release()

        if not success or frame is None:
            raise ValueError("Unable to extract frame from video")

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(frame_rgb)
        tensor = transform(pil_image).unsqueeze(0)
        return tensor
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
