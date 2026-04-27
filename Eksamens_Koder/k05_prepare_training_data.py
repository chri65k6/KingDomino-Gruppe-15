import argparse
from pathlib import Path

from k02_kingdomino_exam_common import DATASET_DIR, DATA_DIR, ensure_output_dir
from k03_kingdomino_exam_training import build_ground_truth_manifest_from_labeled_csv, prepare_training_split_metadata


DEFAULT_LABELED_CSV = DATA_DIR / "source_labels" / "ground_truth_manifest_training_source.csv"
DEFAULT_OUTPUT_DIR = DATA_DIR / "ground_truth_dataset"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Byg et lokalt ground-truth datasæt i Eksamens Koder ud fra labels og board-billeder."
    )
    parser.add_argument("--labeled-csv", default=str(DEFAULT_LABELED_CSV), help="Path to labeled tile CSV.")
    parser.add_argument("--dataset-dir", default=str(DATASET_DIR), help="Path to Kingdomino board images.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Output folder for manifest and processed tiles.")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = ensure_output_dir(args.output_dir)
    filtered_df, metadata, metadata_path = prepare_training_split_metadata(
        labeled_csv_path=args.labeled_csv,
        dataset_dir=args.dataset_dir,
        output_dir=output_dir,
    )
    filtered_csv_path = output_dir / "training_labels_filtered.csv"
    filtered_df.to_csv(filtered_csv_path, index=False)

    manifest_df, manifest_path = build_ground_truth_manifest_from_labeled_csv(
        labeled_csv_path=filtered_csv_path,
        dataset_dir=args.dataset_dir,
        output_dir=output_dir,
    )

    print(f"Rows in manifest: {len(manifest_df)}")
    print(f"Manifest saved to: {manifest_path.resolve()}")
    print(f"Processed tiles saved to: {(Path(output_dir) / 'processed_tiles').resolve()}")
    print(f"Training ids declared: {len(metadata['training_image_ids_declared'])}")
    print(f"Training ids with labels right now: {len(metadata['training_image_ids_with_labels'])}")
    print(f"Missing training labels: {len(metadata['training_image_ids_missing_labels'])}")
    print(f"Test ids detected: {len(metadata['test_image_ids'])}")
    print(f"Split metadata saved to: {metadata_path.resolve()}")


if __name__ == "__main__":
    main()
