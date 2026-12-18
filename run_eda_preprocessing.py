from src.config import IMG_SIZE, OUTPUT_DIR, PATH
from src.eda import run_eda, scan_dataset_metadata
from src.preprocessing import (
    load_and_preprocess_dataset,
    save_preprocessing_preview,
)


def main() -> None:
    """Run EDA and dataset preprocessing pipeline end-to-end."""
    meta_df, corrupted_files = scan_dataset_metadata(PATH)
    run_eda(meta_df, corrupted_files, output_dir=OUTPUT_DIR)

    images, labels, class_names = load_and_preprocess_dataset(
        dataset_path=PATH,
        img_size=IMG_SIZE,
    )
    save_preprocessing_preview(
        images=images,
        labels=labels,
        class_names=class_names,
        output_dir=OUTPUT_DIR,
    )


if __name__ == "__main__":
    main()