import argparse
from pathlib import Path

import cv2 as cv
import pandas as pd

from k02_kingdomino_exam_common import (
    BOARD_SIZE,
    DATASET_DIR,
    DEFAULT_MODEL_PKL,
    DEFAULT_TILE_SIZE,
    build_tile_feature_record,
    create_sift,
    ensure_output_dir,
    list_dataset_images,
    load_model_bundle,
    parse_tile_size,
    read_board_image,
    resolve_path,
    split_board,
)


DEFAULT_OUTPUT_CSV = Path(__file__).resolve().parent / "outputs" / "manual_labeling" / "tile_features_for_manual_ground_truth.csv"
DEFAULT_TILES_DIR = Path(__file__).resolve().parent / "outputs" / "manual_labeling" / "tiles"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generer en samlet CSV med HSV, HOG og SIFT for alle 25 felter pr. 500x500 Kingdomino-billede."
    )
    parser.add_argument(
        "images",
        nargs="*",
        help="Valgfri liste af billednavne, filstier eller billed-id'er. Udelad for at bruge hele datasættet.",
    )
    parser.add_argument("--model-pkl", default=DEFAULT_MODEL_PKL, help="Path to king_domino_final_model.pkl.")
    parser.add_argument("--output-csv", default=str(DEFAULT_OUTPUT_CSV), help="Hvor den samlede CSV skal gemmes.")
    parser.add_argument("--tiles-dir", default=str(DEFAULT_TILES_DIR), help="Mappe til de udklippede tile-billeder.")
    parser.add_argument("--limit", type=int, help="Valgfrit loft over antal billeder.")
    return parser.parse_args()


def collect_images(image_args):
    if not image_args:
        return list_dataset_images()

    resolved = []
    seen = set()

    for value in image_args:
        candidate = resolve_path(value)
        if candidate.is_file():
            key = str(candidate.resolve())
            if key not in seen:
                resolved.append(candidate)
                seen.add(key)
            continue

        found = False
        for extension in (".jpg", ".jpeg", ".png", ".bmp"):
            dataset_candidate = DATASET_DIR / f"{value}{extension}"
            if dataset_candidate.is_file():
                key = str(dataset_candidate.resolve())
                if key not in seen:
                    resolved.append(dataset_candidate)
                    seen.add(key)
                found = True
                break

        if not found:
            raise FileNotFoundError(f"Could not find dataset image for '{value}'.")

    return resolved


def export_tiles_and_features(image_path, bundle, tiles_dir):
    image = read_board_image(
        image_path,
        board_size=int(bundle.get("board_size", BOARD_SIZE)),
        tile_size=bundle.get("tile_size", DEFAULT_TILE_SIZE),
    )
    tile_size = bundle.get("tile_size", DEFAULT_TILE_SIZE)
    tile_width, tile_height = parse_tile_size(tile_size)

    if image.shape[0] != tile_height * BOARD_SIZE or image.shape[1] != tile_width * BOARD_SIZE:
        raise ValueError(f"Billedet {image_path} matcher ikke et 5x5 board på 500x500.")

    image_id = Path(image_path).stem
    image_tiles_dir = ensure_output_dir(tiles_dir / image_id)
    tile_rows = split_board(image, BOARD_SIZE, tile_size)
    sift_detector = create_sift()
    records = []

    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            tile = tile_rows[row][col]
            tile_path = image_tiles_dir / f"{image_id}_r{row}_c{col}.png"
            cv.imwrite(str(tile_path), tile)
            record = build_tile_feature_record(
                tile,
                row,
                col,
                image_path,
                bundle,
                tile_image_path=tile_path.resolve(),
                label="",
                sift_detector=sift_detector,
            )
            records.append(record)

    return records


def reorder_columns(dataframe):
    preferred = [
        "image_id",
        "row",
        "col",
        "tile_index",
        "label",
        "notes",
        "source_image_path",
        "tile_image_path",
        "csv_file",
        "img_width",
        "img_height",
        "hue",
        "saturation",
        "value",
        "mean_h",
        "mean_s",
        "mean_v",
        "std_h",
        "std_s",
        "std_v",
        "num_sift_keypoints",
    ]
    ordered = [column for column in preferred if column in dataframe.columns]
    ordered.extend(column for column in dataframe.columns if column not in ordered)
    return dataframe[ordered]


def main():
    args = parse_args()
    bundle = load_model_bundle(args.model_pkl)
    output_csv = Path(args.output_csv)
    tiles_dir = ensure_output_dir(args.tiles_dir)

    image_paths = collect_images(args.images)
    if args.limit:
        image_paths = image_paths[: args.limit]

    if not image_paths:
        raise FileNotFoundError(f"Ingen billeder fundet i {DATASET_DIR}")

    all_records = []
    for image_path in image_paths:
        print(f"Behandler {Path(image_path).name} ...")
        all_records.extend(export_tiles_and_features(image_path, bundle, tiles_dir))

    dataframe = reorder_columns(pd.DataFrame(all_records))
    ensure_output_dir(output_csv.parent)
    dataframe.to_csv(output_csv, index=False, sep=";")

    print()
    print(f"Billeder behandlet: {len(image_paths)}")
    print(f"Felter gemt: {len(dataframe)}")
    print(f"CSV gemt i: {output_csv.resolve()}")
    print(f"Tile-billeder gemt i: {tiles_dir.resolve()}")
    print("Kolonnen 'label' er tom og klar til manuel ground truth.")


if __name__ == "__main__":
    main()
