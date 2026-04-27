import argparse
import json
from pathlib import Path

import cv2 as cv
import pandas as pd

from k01_dataset_split import get_test_image_ids
from k02_kingdomino_exam_common import (
    DATASET_DIR,
    DEFAULT_MODEL_PKL,
    DEFAULT_PARAMS_JSON,
    apply_terrain_corrections,
    calculate_bonuses,
    classify_terrains,
    count_board_crowns,
    ensure_output_dir,
    load_model_bundle,
    load_params,
    read_board_image,
    render_score_image,
    resolve_path,
    result_to_dict,
    score_board,
)


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = BASE_DIR / "outputs" / "test_set_evaluation"
DEFAULT_SUMMARY_CSV = DEFAULT_OUTPUT_DIR / "test_set_summary.csv"
DEFAULT_RESULTS_JSON = DEFAULT_OUTPUT_DIR / "test_set_results.json"
DEFAULT_PREVIEW_DIR = DEFAULT_OUTPUT_DIR / "previews"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Koer den endelige model paa hele testsaettet og gem samlede resultater."
    )
    parser.add_argument(
        "--images",
        nargs="*",
        type=int,
        help="Valgfri liste af test-id'er. Udelad for at bruge hele det officielle testsaet.",
    )
    parser.add_argument("--params", default=str(DEFAULT_PARAMS_JSON), help="Path to kingdomino_params.json or .pkl.")
    parser.add_argument("--model-pkl", default=str(DEFAULT_MODEL_PKL), help="Path to king_domino_final_model.pkl.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Output folder for evaluation files.")
    parser.add_argument("--summary-csv", default=str(DEFAULT_SUMMARY_CSV), help="Path to summary CSV.")
    parser.add_argument("--results-json", default=str(DEFAULT_RESULTS_JSON), help="Path to full JSON results.")
    parser.add_argument(
        "--save-previews",
        action="store_true",
        help="Gem ogsaa et score-preview for hvert testbillede.",
    )
    return parser.parse_args()


def evaluate_one_image(image_id, params, bundle, save_previews=False, preview_dir=None):
    image_path = resolve_path(str(image_id))
    image = read_board_image(
        image_path,
        int(params.get("BOARD_SIZE", bundle.get("board_size", 5))),
        bundle.get("tile_size", params.get("TILE_SIZE", (100, 100))),
    )

    terrain_grid = classify_terrains(image, image_path, bundle)
    crown_grid = count_board_crowns(image, len(terrain_grid), bundle.get("tile_size", (100, 100)), params)
    terrain_grid, corrections = apply_terrain_corrections(terrain_grid, crown_grid)
    terrain_points, components = score_board(terrain_grid, crown_grid)
    bonuses = calculate_bonuses(terrain_grid)
    total_points = terrain_points + sum(bonus["points"] for bonus in bonuses)

    result = result_to_dict(
        image_path=image_path,
        terrain_grid=terrain_grid,
        crown_grid=crown_grid,
        components=components,
        terrain_points=terrain_points,
        total_points=total_points,
        bonuses=bonuses,
        corrections=corrections,
    )

    preview_path = None
    if save_previews and preview_dir is not None:
        preview = render_score_image(
            image,
            terrain_grid,
            crown_grid,
            components,
            terrain_points,
            total_points,
            bundle.get("tile_size", params.get("TILE_SIZE", (100, 100))),
            bonuses,
        )
        preview_path = preview_dir / f"{image_id}_score.png"
        cv.imwrite(str(preview_path), preview)

    summary_row = {
        "image_id": int(image_id),
        "image_path": str(image_path),
        "terrain_points": int(terrain_points),
        "bonus_points": int(sum(bonus["points"] for bonus in bonuses)),
        "total_points": int(total_points),
        "total_crowns": int(sum(sum(int(value) for value in row) for row in crown_grid)),
        "num_scoring_components": int(sum(1 for component in components if component["points"] > 0)),
        "num_corrections": int(len(corrections)),
        "bonuses": ", ".join(bonus["name"] for bonus in bonuses),
        "preview_path": str(preview_path) if preview_path else "",
    }

    return summary_row, result


def main():
    args = parse_args()
    params = load_params(args.params)
    bundle = load_model_bundle(args.model_pkl)

    output_dir = ensure_output_dir(args.output_dir)
    summary_csv_path = Path(args.summary_csv)
    results_json_path = Path(args.results_json)
    preview_dir = ensure_output_dir(DEFAULT_PREVIEW_DIR) if args.save_previews else None

    image_ids = args.images or get_test_image_ids()

    summary_rows = []
    full_results = []

    for image_id in image_ids:
        print(f"Evaluerer testbillede {image_id} ...")
        summary_row, result = evaluate_one_image(
            image_id=image_id,
            params=params,
            bundle=bundle,
            save_previews=args.save_previews,
            preview_dir=preview_dir,
        )
        summary_rows.append(summary_row)
        full_results.append(result)

    summary_df = pd.DataFrame(summary_rows).sort_values("image_id").reset_index(drop=True)
    ensure_output_dir(summary_csv_path.parent)
    summary_df.to_csv(summary_csv_path, index=False, sep=";")

    ensure_output_dir(results_json_path.parent)
    with results_json_path.open("w", encoding="utf-8") as file:
        json.dump(full_results, file, indent=2)

    print()
    print(f"Testbilleder evalueret: {len(summary_df)}")
    print(f"Summary CSV: {summary_csv_path.resolve()}")
    print(f"Results JSON: {results_json_path.resolve()}")
    if args.save_previews:
        print(f"Preview-billeder: {preview_dir.resolve()}")


if __name__ == "__main__":
    main()
