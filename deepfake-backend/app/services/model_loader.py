from pathlib import Path
from typing import Dict, Tuple

import torch
from torchvision import models


class ModelService:
    """Loads and serves EfficientNet-B0 model inference."""

    def __init__(self, model_path: Path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_path = model_path
        self.model = self._load_model(model_path)

    def _clean_state_dict_keys(self, state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        cleaned = {}
        for key, value in state_dict.items():
            new_key = key
            # Common prefixes when model is saved from wrappers (Lightning/DataParallel)
            if new_key.startswith("model."):
                new_key = new_key[len("model.") :]
            if new_key.startswith("module."):
                new_key = new_key[len("module.") :]
            cleaned[new_key] = value
        return cleaned

    def _load_model(self, model_path: Path) -> torch.nn.Module:
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        model = models.efficientnet_b0(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier[1] = torch.nn.Linear(in_features, 2)

        checkpoint = torch.load(model_path, map_location=self.device)

        # Support common checkpoint formats
        if isinstance(checkpoint, torch.nn.Module):
            loaded_model = checkpoint.to(self.device)
            loaded_model.eval()
            return loaded_model

        if isinstance(checkpoint, dict):
            state_dict = checkpoint.get("state_dict") or checkpoint.get("model_state_dict") or checkpoint
            if not isinstance(state_dict, dict):
                raise ValueError("Unsupported checkpoint format: state_dict is not a dict")
            state_dict = self._clean_state_dict_keys(state_dict)
            model.load_state_dict(state_dict, strict=False)
        else:
            raise ValueError("Unsupported model checkpoint type")

        model.to(self.device)
        model.eval()
        return model

    @torch.inference_mode()
    def predict_proba(self, input_tensor: torch.Tensor) -> Tuple[float, float]:
        input_tensor = input_tensor.to(self.device)
        outputs = self.model(input_tensor)
        probs = torch.softmax(outputs, dim=1)[0].detach().cpu().numpy()
        real_prob, fake_prob = float(probs[0]), float(probs[1])
        return real_prob, fake_prob
