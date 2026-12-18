import os
from pathlib import Path

PATH: str = os.getenv("FRUIT_DATASET_PATH", "data")

CLASSES: list[str] = [
    "freshapples",
    "freshbanana",
    "freshoranges"
]
VALID_EXTENSIONS: set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

IMG_SIZE: int = 64
if IMG_SIZE % 16 != 0:
    raise ValueError(f"IMG_SIZE must be divisible by 16, got {IMG_SIZE}.")

RANDOM_SEED: int = 42
OUTPUT_DIR: Path = Path("outputs")