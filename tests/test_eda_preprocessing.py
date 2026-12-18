from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.config import CLASSES
from src.eda import run_eda, scan_dataset_metadata
from src.preprocessing import load_and_preprocess_dataset


def _create_dummy_dataset(base_dir: Path) -> None:
    """Create a small synthetic dataset with RGB, RGBA, Grayscale, and a bad file."""
    modes_and_sizes = [
        ("RGB", (80, 60), ".jpg"),
        ("RGBA", (100, 100), ".png"),
        ("L", (70, 90), ".png"),
    ]
    for cls_idx, cls_name in enumerate(CLASSES):
        cls_dir = base_dir / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for idx, (mode, size, ext) in enumerate(modes_and_sizes):
            if mode == "RGBA":
                arr = np.full((size[1], size[0], 4), [120, 80, 40, 180], dtype=np.uint8)
            elif mode == "L":
                arr = np.full((size[1], size[0]), 150, dtype=np.uint8)
            else:
                rgb_val = [50 * (cls_idx + 1), 100, 150]
                arr = np.full((size[1], size[0], 3), rgb_val, dtype=np.uint8)
            Image.fromarray(arr, mode=mode).save(cls_dir / f"sample_{idx}{ext}")

    # Add one corrupted file to verify graceful error handling
    (base_dir / CLASSES[0] / "broken_image.jpg").write_bytes(b"not a valid image")


def test_eda_and_preprocessing_contract(tmp_path: Path) -> None:
    """Verify EDA artifacts, corrupted file skipping, and tensor output contract."""
    dataset_dir = tmp_path / "dummy_fruits"
    out_dir = tmp_path / "outputs"
    _create_dummy_dataset(dataset_dir)

    meta_df, corrupted = scan_dataset_metadata(str(dataset_dir))
    assert len(meta_df) == len(CLASSES) * 3
    assert len(corrupted) == 1

    run_eda(meta_df, corrupted, output_dir=out_dir)
    assert (out_dir / "eda_metadata.csv").is_file()
    assert (out_dir / "eda_class_and_stats.png").is_file()
    assert (out_dir / "eda_samples_grid.png").is_file()
    assert (out_dir / "eda_lighting_extremes.png").is_file()

    images, labels, class_names = load_and_preprocess_dataset(
        dataset_path=str(dataset_dir),
        img_size=64,
    )
    assert images.shape == (9, 64, 64, 3)
    assert images.dtype == np.float32
    assert float(images.min()) >= 0.0
    assert float(images.max()) <= 1.0
    assert labels.shape == (9,)
    assert class_names == CLASSES


def test_missing_dataset_path_raises_error(tmp_path: Path) -> None:
    """Verify FileNotFoundError is raised when PATH does not exist."""
    missing_dir = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError):
        scan_dataset_metadata(str(missing_dir))