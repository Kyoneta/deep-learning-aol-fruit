from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image

from src.config import CLASSES, OUTPUT_DIR, RANDOM_SEED, VALID_EXTENSIONS

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _to_rgb(img: Image.Image) -> Image.Image:
    """Convert image to RGB, compositing any transparency onto white."""
    has_alpha = img.mode in ("RGBA", "LA") or (
        img.mode == "P" and "transparency" in img.info
    )
    if has_alpha:
        rgba = img.convert("RGBA")
        white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(white_bg, rgba).convert("RGB")
    return img.convert("RGB")


def scan_dataset_metadata(dataset_path: str) -> tuple[pd.DataFrame, list[str]]:
    """Scan dataset directory and extract metadata for each image file."""
    root = Path(dataset_path)
    if not root.is_dir():
        raise FileNotFoundError(
            f"Folder PATH not found: {root.resolve()}. "
            "Ensure it contains subfolders for freshapples, freshbanana, "
            "and freshoranges."
        )

    records: list[dict] = []
    corrupted_files: list[str] = []

    for label_idx, cls_name in enumerate(CLASSES):
        cls_dir = root / cls_name
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"Class subfolder not found: {cls_dir}")

        for img_path in sorted(cls_dir.iterdir()):
            is_valid = (
                img_path.is_file()
                and img_path.suffix.lower() in VALID_EXTENSIONS
            )
            if not is_valid:
                continue

            try:
                with Image.open(img_path) as img:
                    width, height = img.size
                    orig_mode = img.mode
                    rgb_arr = np.asarray(_to_rgb(img), dtype=np.float32) / 255.0

                brightness = float(rgb_arr.mean())
                contrast = float(rgb_arr.std())

                border_pixels = np.concatenate(
                    [
                        rgb_arr[0, :, :],
                        rgb_arr[-1, :, :],
                        rgb_arr[:, 0, :],
                        rgb_arr[:, -1, :],
                    ],
                    axis=0,
                )
                border_brightness = float(border_pixels.mean())

                records.append(
                    {
                        "filepath": str(img_path),
                        "filename": img_path.name,
                        "class_name": cls_name,
                        "label": label_idx,
                        "width": width,
                        "height": height,
                        "aspect_ratio": width / max(height, 1),
                        "mode": orig_mode,
                        "extension": img_path.suffix.lower(),
                        "brightness": brightness,
                        "contrast": contrast,
                        "border_brightness": border_brightness,
                        "size_kb": img_path.stat().st_size / 1024.0,
                    }
                )
            except (OSError, ValueError, Image.DecompressionBombError) as exc:
                corrupted_files.append(f"{img_path} ({exc})")

    return pd.DataFrame(records), corrupted_files


def run_eda(
    meta_df: pd.DataFrame,
    corrupted_files: list[str],
    output_dir: Path = OUTPUT_DIR,
) -> None:
    """Print summary statistics and save EDA plots to the output directory."""
    if meta_df.empty:
        raise ValueError("No valid images found for EDA.")

    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n=== EXPLORATORY DATA ANALYSIS (EDA) SUMMARY ===")
    print(f"Total valid images   : {len(meta_df)}")
    print(f"Total corrupted files: {len(corrupted_files)}")
    if corrupted_files:
        print("Corrupted files (first 5 shown):", corrupted_files[:5])

    print("\n1. Image count distribution per class:")
    counts = meta_df["class_name"].value_counts().reindex(CLASSES, fill_value=0)
    print(counts.to_string())

    print("\n2. Color modes & file extensions:")
    print(meta_df["mode"].value_counts().to_string())
    print(meta_df["extension"].value_counts().to_string())

    print("\n3. Resolution, aspect ratio, and brightness statistics:")
    cols = ["width", "height", "aspect_ratio", "brightness", "contrast", "size_kb"]
    print(meta_df[cols].describe().round(3).to_string())

    unique_dims = meta_df[["width", "height"]].drop_duplicates()
    print(f"\n4. Unique resolution combinations: {len(unique_dims)}")
    print("Top 5 most frequent resolutions:")
    top_res = (
        meta_df.groupby(["width", "height"])
        .size()
        .sort_values(ascending=False)
        .head(5)
    )
    print(top_res.to_string())

    q_ar = meta_df["aspect_ratio"].quantile([0.05, 0.25, 0.5, 0.75, 0.95]).round(3)
    print("\nAspect ratio (W/H) quantiles:")
    print(q_ar.to_string())

    extreme = meta_df[
        (meta_df["aspect_ratio"] < 0.75) | (meta_df["aspect_ratio"] > 1.33)
    ]
    extreme_pct = len(extreme) / len(meta_df) * 100.0
    print(
        f"Images with extreme aspect ratio (<0.75 or >1.33): "
        f"{len(extreme)} ({extreme_pct:.1f}%)"
    )

    meta_df.to_csv(output_dir / "eda_metadata.csv", index=False)

    # Plot 1: Class distribution, resolutions, brightness, and aspect ratio
    colors = ["#2e7d32", "#f9a825", "#ef6c00"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    axes[0, 0].bar(CLASSES, counts.values, color=colors)
    axes[0, 0].set_title("Image Count Distribution per Class")
    axes[0, 0].set_ylabel("Number of Images")
    y_offset = max(int(counts.max()), 1) * 0.02
    for idx, val in enumerate(counts.values):
        axes[0, 0].text(idx, val + y_offset, str(val), ha="center")

    for cls_name, col in zip(CLASSES, colors):
        sub = meta_df[meta_df["class_name"] == cls_name]
        axes[0, 1].scatter(
            sub["width"],
            sub["height"],
            alpha=0.45,
            s=18,
            color=col,
            label=cls_name,
        )
    axes[0, 1].set_title("Original Image Resolutions (Width vs Height)")
    axes[0, 1].set_xlabel("Width (pixels)")
    axes[0, 1].set_ylabel("Height (pixels)")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(alpha=0.25)

    for cls_name, col in zip(CLASSES, colors):
        sub = meta_df[meta_df["class_name"] == cls_name]
        axes[1, 0].hist(
            sub["brightness"],
            bins=20,
            alpha=0.5,
            color=col,
            label=cls_name,
        )
    axes[1, 0].set_title("Image Brightness Distribution (Mean Brightness)")
    axes[1, 0].set_xlabel("Mean Pixel Intensity [0, 1]")
    axes[1, 0].set_ylabel("Frequency")
    axes[1, 0].legend(fontsize=8)

    for cls_name, col in zip(CLASSES, colors):
        sub = meta_df[meta_df["class_name"] == cls_name]
        axes[1, 1].hist(
            sub["aspect_ratio"],
            bins=20,
            alpha=0.5,
            color=col,
            label=cls_name,
        )
    axes[1, 1].axvline(
        1.0,
        color="black",
        linestyle="--",
        linewidth=1,
        label="1:1 Ratio",
    )
    axes[1, 1].set_title("Aspect Ratio Distribution (W / H)")
    axes[1, 1].set_xlabel("Aspect Ratio")
    axes[1, 1].set_ylabel("Frequency")
    axes[1, 1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(
        output_dir / "eda_class_and_stats.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(fig)

    # Plot 2: Random samples per class (lighting, resolution, and subject count)
    n_cols = 6
    fig, axes = plt.subplots(len(CLASSES), n_cols, figsize=(15, 7.5))
    for r, cls_name in enumerate(CLASSES):
        sub = meta_df[meta_df["class_name"] == cls_name]
        sample_df = sub.sample(n=min(n_cols, len(sub)), random_state=RANDOM_SEED)
        for c in range(n_cols):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(sample_df):
                row = sample_df.iloc[c]
                with Image.open(row["filepath"]) as img:
                    ax.imshow(_to_rgb(img))
                ax.set_title(
                    f"{row['width']}x{row['height']}\n"
                    f"B={row['brightness']:.2f} | {row['mode']}",
                    fontsize=8,
                )
            if c == 0:
                ax.text(
                    -0.12,
                    0.5,
                    cls_name,
                    transform=ax.transAxes,
                    va="center",
                    ha="right",
                    fontsize=10,
                    fontweight="bold",
                )
    plt.suptitle(
        "Sample Images per Class (Resolution, Lighting, and Subject Count)",
        fontsize=12,
    )
    plt.tight_layout()
    plt.savefig(
        output_dir / "eda_samples_grid.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(fig)

    # Plot 3: Extreme lighting samples (3 darkest & 3 brightest per class)
    fig, axes = plt.subplots(len(CLASSES), 6, figsize=(15, 7.5))
    for r, cls_name in enumerate(CLASSES):
        sub = meta_df[meta_df["class_name"] == cls_name].sort_values("brightness")
        darkest = sub.head(3)
        brightest = sub.tail(3)
        combined = pd.concat([darkest, brightest], ignore_index=True)
        for c in range(6):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(combined):
                row = combined.iloc[c]
                tag = "Dark" if c < 3 else "Bright"
                with Image.open(row["filepath"]) as img:
                    ax.imshow(_to_rgb(img))
                ax.set_title(f"{tag} (B={row['brightness']:.2f})", fontsize=8)
            if c == 0:
                ax.text(
                    -0.12,
                    0.5,
                    cls_name,
                    transform=ax.transAxes,
                    va="center",
                    ha="right",
                    fontsize=10,
                    fontweight="bold",
                )
    plt.suptitle(
        "Lighting Extremes per Class (Left: Darkest, Right: Brightest)",
        fontsize=12,
    )
    plt.tight_layout()
    plt.savefig(
        output_dir / "eda_lighting_extremes.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(fig)

    print(f"\nEDA artifacts saved successfully to: {output_dir.resolve()}")