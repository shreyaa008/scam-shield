"""Stage 5: a small image dataset reader.

Expected folder layout (see data/images/README.md):

    data/images/train/fake/*.jpg      data/images/train/genuine/*.jpg
    data/images/val/fake/*.jpg        data/images/val/genuine/*.jpg
    data/images/test/fake/*.jpg       data/images/test/genuine/*.jpg

Class index: fake = 0, genuine = 1.
"""
from pathlib import Path

import torch
from PIL import Image

CLASS_NAMES = ["fake", "genuine"]
FAKE_INDEX = 0
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


class ImageFolderDataset(torch.utils.data.Dataset):
    def __init__(self, root: Path, processor):
        self.processor = processor
        self.samples = []
        for label, name in enumerate(CLASS_NAMES):
            folder = Path(root) / name
            if not folder.exists():
                raise FileNotFoundError(f"Missing folder: {folder}")
            for path in sorted(folder.iterdir()):
                if path.suffix.lower() in EXTENSIONS:
                    self.samples.append((path, label))
        if not self.samples:
            raise FileNotFoundError(f"No images found under {root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        image = Image.open(path).convert("RGB")
        pixel_values = self.processor(images=image, return_tensors="pt")["pixel_values"][0]
        return pixel_values, label

    def labels(self) -> list[int]:
        return [label for _, label in self.samples]
