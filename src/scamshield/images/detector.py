"""Stage 5: use the trained image detector inside the API."""
import json
from pathlib import Path

from .. import config

ADVICE = (
    "A screenshot is never proof of payment. Open your bank or UPI app, or check your bank SMS, "
    "and confirm the money has really arrived before you send goods or money."
)


class ImageDetector:
    def __init__(self, model_dir: Path = config.IMAGE_MODEL_DIR):
        model_dir = Path(model_dir)
        if not (model_dir / "threshold.json").exists():
            raise FileNotFoundError(
                f"Image model not found at {model_dir}. Train it first: python -m scamshield.images.train_detector"
            )
        import torch  # lazy: the text-only app does not need PyTorch
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        self._torch = torch
        self.processor = AutoImageProcessor.from_pretrained(model_dir)
        self.model = AutoModelForImageClassification.from_pretrained(model_dir).eval()
        saved = json.loads((model_dir / "threshold.json").read_text())
        self.threshold = saved["threshold"]
        self.unsure_low = saved.get("unsure_low", self.threshold * 0.5)
        self.fake_index = next(i for i, name in self.model.config.id2label.items() if name == "fake")

    def predict(self, image) -> dict:
        inputs = self.processor(images=image, return_tensors="pt")
        with self._torch.no_grad():
            logits = self.model(**inputs).logits
        fake_probability = float(self._torch.softmax(logits, dim=1)[0, self.fake_index])
        if fake_probability >= self.threshold:
            verdict = "likely_fake"
        elif fake_probability >= self.unsure_low:
            verdict = "unsure"
        else:
            verdict = "likely_genuine"
        return {
            "verdict": verdict,
            "fake_probability": round(fake_probability, 3),
            "threshold": round(self.threshold, 3),
            "advice": ADVICE,
        }
