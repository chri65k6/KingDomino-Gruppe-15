import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC

from k01_dataset_split import get_training_image_ids
from k02_kingdomino_exam_common import (
    BOARD_SIZE,
    DEFAULT_TILE_SIZE,
    HOG_BLOCK_NORM,
    HOG_CELLS_PER_BLOCK,
    HOG_ORIENTATIONS,
    HOG_PIXELS_PER_CELL,
    SIFT_MAX_DESCRIPTORS_PER_IMAGE,
    MultiFeatureWeighter,
    build_tile_feature_record,
    create_sift,
    descriptors_to_sift_histogram,
    ensure_output_dir,
    read_board_image,
    split_board,
)

sys.modules.setdefault("kingdomino_exam_training", sys.modules[__name__])


SIFT_VOCAB_SIZE = 40
RANDOM_STATE = 42


def build_ground_truth_manifest_from_labeled_csv(labeled_csv_path, dataset_dir, output_dir):
    dataset_dir = Path(dataset_dir)
    output_dir = ensure_output_dir(output_dir)
    processed_tiles_dir = ensure_output_dir(output_dir / "processed_tiles")
    manifest_path = output_dir / "ground_truth_manifest.csv"

    labeled_df = pd.read_csv(labeled_csv_path, sep=None, engine="python")
    required_columns = {"image_id", "row", "col", "label"}
    missing = required_columns - set(labeled_df.columns)
    if missing:
        raise ValueError(f"Labeled CSV is missing columns: {sorted(missing)}")

    records = []
    for image_id, image_rows in labeled_df.groupby("image_id"):
        image_path = None
        for extension in (".jpg", ".jpeg", ".png", ".bmp"):
            candidate = dataset_dir / f"{image_id}{extension}"
            if candidate.is_file():
                image_path = candidate
                break

        if image_path is None:
            raise FileNotFoundError(f"Could not find dataset image for image_id={image_id}")

        image = read_board_image(image_path, BOARD_SIZE, DEFAULT_TILE_SIZE)
        tiles = split_board(image, BOARD_SIZE, DEFAULT_TILE_SIZE)
        image_tile_dir = ensure_output_dir(processed_tiles_dir / f"image_{image_id}")

        for _, row_data in image_rows.iterrows():
            row = int(row_data["row"])
            col = int(row_data["col"])
            label = str(row_data["label"]).strip().lower()
            tile = tiles[row][col]
            tile_path = image_tile_dir / f"image_{image_id}_r{row}_c{col}.png"
            if not tile_path.is_file():
                import cv2 as cv

                cv.imwrite(str(tile_path), tile)

            hsv_values = {
                "hue": float(row_data["hue"]) if "hue" in labeled_df.columns else None,
                "saturation": float(row_data["saturation"]) if "saturation" in labeled_df.columns else None,
                "value": float(row_data["value"]) if "value" in labeled_df.columns else None,
            }

            record = {
                "image_id": int(image_id),
                "row": row,
                "col": col,
                "label": label,
                "tile_image_path": str(tile_path.relative_to(output_dir)),
                "csv_file": row_data.get("csv_path", ""),
                "hue": hsv_values["hue"],
                "saturation": hsv_values["saturation"],
                "value": hsv_values["value"],
            }
            records.append(record)

    manifest_df = pd.DataFrame(records).sort_values(["image_id", "row", "col"]).reset_index(drop=True)
    manifest_df.to_csv(manifest_path, index=False)
    return manifest_df, manifest_path


def prepare_training_split_metadata(labeled_csv_path, dataset_dir, output_dir):
    labeled_csv_path = Path(labeled_csv_path)
    dataset_dir = Path(dataset_dir)
    output_dir = ensure_output_dir(output_dir)

    labeled_df = pd.read_csv(labeled_csv_path, sep=None, engine="python")
    labeled_ids = sorted(labeled_df["image_id"].astype(int).unique().tolist())
    training_ids = sorted(get_training_image_ids())

    dataset_ids = []
    for path in dataset_dir.iterdir():
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        try:
            dataset_ids.append(int(path.stem))
        except ValueError:
            continue
    dataset_ids = sorted(set(dataset_ids))

    labeled_training_ids = sorted(image_id for image_id in labeled_ids if image_id in training_ids)
    missing_training_labels = sorted(image_id for image_id in training_ids if image_id not in labeled_ids)
    test_ids = sorted(image_id for image_id in dataset_ids if image_id not in training_ids)

    metadata = {
        "training_image_ids_declared": training_ids,
        "training_image_ids_with_labels": labeled_training_ids,
        "training_image_ids_missing_labels": missing_training_labels,
        "test_image_ids": test_ids,
        "labeled_image_ids_in_source_csv": labeled_ids,
    }

    metadata_path = output_dir / "dataset_split.json"
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    (output_dir / "training_image_ids.txt").write_text(
        ", ".join(str(image_id) for image_id in training_ids),
        encoding="utf-8",
    )
    (output_dir / "test_image_ids.txt").write_text(
        ", ".join(str(image_id) for image_id in test_ids),
        encoding="utf-8",
    )
    (output_dir / "training_image_ids_with_labels.txt").write_text(
        ", ".join(str(image_id) for image_id in labeled_training_ids),
        encoding="utf-8",
    )
    (output_dir / "missing_training_labels.txt").write_text(
        ", ".join(str(image_id) for image_id in missing_training_labels),
        encoding="utf-8",
    )

    filtered_df = labeled_df[labeled_df["image_id"].astype(int).isin(training_ids)].copy()
    return filtered_df, metadata, metadata_path


def collect_sift_descriptors_from_manifest(manifest_df, bundle):
    sift_detector = create_sift()
    all_descriptors = []
    per_tile_descriptors = []

    for _, row in manifest_df.iterrows():
        image_path = Path(row["tile_image_path"])
        if not image_path.is_absolute():
            image_path = bundle["manifest_root"] / image_path
        import cv2 as cv

        tile = cv.imread(str(image_path))
        if tile is None:
            raise FileNotFoundError(f"Could not read tile image: {image_path}")

        from k02_kingdomino_exam_common import extract_sift_descriptors

        descriptors, num_keypoints = extract_sift_descriptors(
            tile,
            sift_detector,
            tile_size=bundle["tile_size"],
            max_descriptors=bundle["feature_params"]["sift_max_descriptors_per_image"],
        )
        per_tile_descriptors.append((descriptors, num_keypoints, tile, image_path))
        if len(descriptors) > 0:
            all_descriptors.append(descriptors)

    if not all_descriptors:
        raise ValueError("No SIFT descriptors found in training data.")

    import numpy as np

    return np.vstack(all_descriptors), per_tile_descriptors


def build_sift_vocabulary(all_descriptors):
    if len(all_descriptors) < SIFT_VOCAB_SIZE:
        raise ValueError(f"Too few descriptors ({len(all_descriptors)}) for SIFT_VOCAB_SIZE={SIFT_VOCAB_SIZE}.")

    kmeans = MiniBatchKMeans(
        n_clusters=SIFT_VOCAB_SIZE,
        random_state=RANDOM_STATE,
        batch_size=1024,
        n_init=10,
    )
    kmeans.fit(all_descriptors)
    return kmeans


def build_training_feature_dataframe(manifest_df, manifest_root):
    manifest_df = manifest_df.copy().reset_index(drop=True)
    feature_params = {
        "hog_orientations": HOG_ORIENTATIONS,
        "hog_pixels_per_cell": HOG_PIXELS_PER_CELL,
        "hog_cells_per_block": HOG_CELLS_PER_BLOCK,
        "hog_block_norm": HOG_BLOCK_NORM,
        "sift_vocab_size": SIFT_VOCAB_SIZE,
        "sift_max_descriptors_per_image": SIFT_MAX_DESCRIPTORS_PER_IMAGE,
        "random_state": RANDOM_STATE,
    }
    bootstrap_bundle = {
        "tile_size": DEFAULT_TILE_SIZE,
        "feature_params": feature_params,
        "manifest_root": Path(manifest_root),
    }

    all_descriptors, per_tile_descriptors = collect_sift_descriptors_from_manifest(manifest_df, bootstrap_bundle)
    sift_kmeans = build_sift_vocabulary(all_descriptors)
    bootstrap_bundle["sift_kmeans"] = sift_kmeans

    rows = []
    sift_detector = create_sift()

    for index, row in manifest_df.iterrows():
        image_path = Path(row["tile_image_path"])
        if not image_path.is_absolute():
            image_path = Path(manifest_root) / image_path
        import cv2 as cv

        tile = cv.imread(str(image_path))
        if tile is None:
            raise FileNotFoundError(f"Could not read tile image: {image_path}")

        record = build_tile_feature_record(
            tile=tile,
            row=int(row["row"]),
            col=int(row["col"]),
            image_path=image_path,
            bundle=bootstrap_bundle,
            tile_image_path=image_path,
            label=str(row["label"]).strip().lower(),
            sift_detector=sift_detector,
        )
        for column in ("hue", "saturation", "value"):
            if column in manifest_df.columns and pd.notna(row[column]):
                record[column] = float(row[column])
        rows.append(record)

    feature_df = pd.DataFrame(rows)
    return feature_df, sift_kmeans, feature_params


def detect_feature_columns(feature_df):
    hsv_cols = [column for column in feature_df.columns if column in {"hue", "saturation", "value"}]
    sift_cols = [column for column in feature_df.columns if column == "num_sift_keypoints" or column.startswith("sift_")]
    hog_cols = [column for column in feature_df.columns if column.startswith("hog_")]
    return hsv_cols, sift_cols, hog_cols


def train_model_package_from_manifest(
    manifest_path,
    model_output_path,
    features_output_path=None,
    c=100,
    gamma=0.01,
    hsv_weight=0.85,
    sift_weight=0.10,
    hog_weight=0.05,
    kernel="rbf",
):
    manifest_path = Path(manifest_path)
    manifest_df = pd.read_csv(manifest_path)
    feature_df, sift_kmeans, feature_params = build_training_feature_dataframe(manifest_df, manifest_path.parent)

    X = feature_df.drop(columns=["label"])
    y = feature_df["label"].astype(str)
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    hsv_cols, sift_cols, hog_cols = detect_feature_columns(X)

    model = Pipeline(
        [
            (
                "feature_balance",
                MultiFeatureWeighter(
                    hsv_cols=hsv_cols,
                    sift_cols=sift_cols,
                    hog_cols=hog_cols,
                    hsv_weight=hsv_weight,
                    sift_weight=sift_weight,
                    hog_weight=hog_weight,
                ),
            ),
            (
                "clf",
                SVC(
                    kernel=kernel,
                    C=c,
                    gamma=gamma,
                    probability=False,
                ),
            ),
        ]
    )
    model.fit(X, y_encoded)

    model_package = {
        "model": model,
        "label_encoder": label_encoder,
        "sift_kmeans": sift_kmeans,
        "hsv_cols": hsv_cols,
        "sift_cols": sift_cols,
        "hog_cols": hog_cols,
        "feature_columns": list(X.columns),
        "board_size": BOARD_SIZE,
        "tile_size": DEFAULT_TILE_SIZE,
        "classes": label_encoder.classes_.tolist(),
        "best_params": {
            "C": c,
            "gamma": gamma,
            "kernel": kernel,
            "hsv_weight": hsv_weight,
            "sift_weight": sift_weight,
            "hog_weight": hog_weight,
        },
        "feature_params": feature_params,
    }

    model_output_path = Path(model_output_path)
    ensure_output_dir(model_output_path.parent)
    import pickle

    with model_output_path.open("wb") as file:
        pickle.dump(model_package, file)

    if features_output_path:
        features_output_path = Path(features_output_path)
        ensure_output_dir(features_output_path.parent)
        feature_df.to_csv(features_output_path, index=False, encoding="utf-8")

    return model_package, feature_df
