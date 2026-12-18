from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

from src.config import CLASSES, IMG_SIZE, OUTPUT_DIR, PATH, VALID_EXTENSIONS

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _to_clean_rgb(img: Image.Image) -> Image.Image:
    """Convert an image to RGB while compositing transparency onto white."""
    has_alpha = img.mode in ("RGBA", "LA") or (
        img.mode == "P" and "transparency" in img.info
    )
    if has_alpha:
        rgba = img.convert("RGBA")
        white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        composited = Image.alpha_composite(white_bg, rgba)
        return composited.convert("RGB")
    return img.convert("RGB")


def load_and_preprocess_dataset(
    dataset_path: str = PATH,
    img_size: int = IMG_SIZE,
    classes: list[str] = CLASSES,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Load images from PATH in RGB mode, resize to a uniform square resolution,
    convert to float32, and normalize pixel values by dividing by 255.

    Returns:
        images: ndarray of shape (N, img_size, img_size, 3), dtype float32 in [0, 1]
        labels: ndarray of shape (N,), dtype int32
        class_names: list of class names matching label indices
    """
    root = Path(dataset_path)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset PATH not found: {root.resolve()}")

    image_list: list[np.ndarray] = []
    label_list: list[int] = []

    for label_idx, cls_name in enumerate(classes):
        cls_dir = root / cls_name
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"Class subfolder not found: {cls_dir}")

        for img_path in sorted(cls_dir.iterdir()):
            is_valid_img = (
                img_path.is_file() and img_path.suffix.lower() in VALID_EXTENSIONS
            )
            if not is_valid_img:
                continue
            try:
                with Image.open(img_path) as img:
                    rgb_img = _to_clean_rgb(img)
                    resized = rgb_img.resize(
                        (img_size, img_size),
                        Image.Resampling.LANCZOS,
                    )
                    arr = np.asarray(resized, dtype=np.float32) / 255.0
                image_list.append(arr)
                label_list.append(label_idx)
            except (OSError, ValueError, Image.DecompressionBombError) as exc:
                print(f"[SKIP] Failed to process {img_path.name}: {exc}")

    if not image_list:
        raise ValueError(f"No valid images loaded from {root.resolve()}")

    images = np.stack(image_list, axis=0).astype(np.float32)
    labels = np.asarray(label_list, dtype=np.int32)

    print("\n=== DATASET PREPROCESSING SUMMARY ===")
    print(f"Source PATH  : {root.resolve()}")
    print(f"Array shape  : {images.shape}")
    print(f"Data type    : {images.dtype}")
    print(f"Pixel range  : [{images.min():.4f}, {images.max():.4f}]")
    print(f"Total labels : {len(labels)} ({len(classes)} classes)")

    return images, labels, list(classes)


def save_preprocessing_preview(
    images: np.ndarray,
    labels: np.ndarray,
    class_names: list[str],
    output_dir: Path = OUTPUT_DIR,
    samples_per_class: int = 4,
) -> None:
    """Save a visual grid preview of resized and normalized RGB images."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(
        len(class_names),
        samples_per_class,
        figsize=(10, 7),
    )

    for r, cls_name in enumerate(class_names):
        idxs = np.where(labels == r)[0][:samples_per_class]
        for c in range(samples_per_class):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(idxs):
                ax.imshow(images[idxs[c]])
                ax.set_title(
                    f"{cls_name} ({images.shape[1]}x{images.shape[2]})",
                    fontsize=8,
                )

    plt.suptitle(
        "Preprocessing Preview (RGB, Resized, Float32, Normalized [0, 1])"
    )
    plt.tight_layout()
    plt.savefig(
        output_dir / "preprocessing_preview.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(fig)