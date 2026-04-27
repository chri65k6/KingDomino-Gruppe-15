import argparse
from pathlib import Path

from k02_kingdomino_exam_common import ARTIFACTS_DIR, DATA_DIR
from k03_kingdomino_exam_training import train_model_package_from_manifest


DEFAULT_MANIFEST_PATH = DATA_DIR / "ground_truth_dataset" / "ground_truth_manifest.csv"
DEFAULT_MODEL_OUTPUT_PATH = ARTIFACTS_DIR / "king_domino_final_model.pkl"
DEFAULT_FEATURE_OUTPUT_PATH = DATA_DIR / "ground_truth_dataset" / "training_features_hsv_sift_hog.csv"

BEST_C = 100
BEST_GAMMA = 0.01
BEST_HSV_WEIGHT = 0.85
BEST_SIFT_WEIGHT = 0.10
BEST_HOG_WEIGHT = 0.05
SVM_KERNEL = "rbf"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the final King Domino HSV + SIFT + HOG SVM model locally inside Eksamens Koder."
    )
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST_PATH), help="Path to ground_truth_manifest.csv.")
    parser.add_argument("--model-output", default=str(DEFAULT_MODEL_OUTPUT_PATH), help="Where the trained model package should be saved.")
    parser.add_argument("--features-output", default=str(DEFAULT_FEATURE_OUTPUT_PATH), help="Optional CSV copy of the exact training features.")
    return parser.parse_args()


def main():
    args = parse_args()

    print("Training final HSV + SIFT + HOG SVM model locally...")
    print(f"Manifest: {Path(args.manifest).resolve()}")
    print(f"Model output: {Path(args.model_output).resolve()}")

    model_package, feature_df = train_model_package_from_manifest(
        manifest_path=args.manifest,
        model_output_path=args.model_output,
        features_output_path=args.features_output,
        c=BEST_C,
        gamma=BEST_GAMMA,
        hsv_weight=BEST_HSV_WEIGHT,
        sift_weight=BEST_SIFT_WEIGHT,
        hog_weight=BEST_HOG_WEIGHT,
        kernel=SVM_KERNEL,
    )

    print("\nDone.")
    print(f"Rows used for training: {len(feature_df)}")
    print(f"HSV columns: {len(model_package['hsv_cols'])}")
    print(f"SIFT columns: {len(model_package['sift_cols'])}")
    print(f"HOG columns: {len(model_package['hog_cols'])}")
    print(f"Classes: {', '.join(model_package['classes'])}")
    print(f"Saved model package: {Path(args.model_output).resolve()}")
    if args.features_output:
        print(f"Saved training features: {Path(args.features_output).resolve()}")


if __name__ == "__main__":
    main()
