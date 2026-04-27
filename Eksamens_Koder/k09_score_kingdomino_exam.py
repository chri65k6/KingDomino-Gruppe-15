import argparse
from pathlib import Path

import cv2 as cv

from k02_kingdomino_exam_common import (
    DEFAULT_IMAGE,
    DEFAULT_MODEL_PKL,
    DEFAULT_PARAMS_JSON,
    apply_terrain_corrections,
    calculate_bonuses,
    classify_terrains,
    count_board_crowns,
    load_model_bundle,
    load_params,
    print_result,
    read_board_image,
    render_score_image,
    resolve_path,
    result_to_dict,
    save_json,
    score_board,
    show_image,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Classify a Kingdomino board image and calculate its score."
    )
    parser.add_argument(
        "image",
        nargs="?",
        default=str(DEFAULT_IMAGE),
        help=f"Path, filename, or image number for a cropped 5x5 board image. Default: {DEFAULT_IMAGE}",
    )
    parser.add_argument("--params", default=str(DEFAULT_PARAMS_JSON), help="Path to kingdomino_params.json or .pkl.")
    parser.add_argument("--model-pkl", default=str(DEFAULT_MODEL_PKL), help="Path to king_domino_final_model.pkl.")
    parser.add_argument("--json", dest="json_path", help="Optional path for saving the result as JSON.")
    parser.add_argument("--output-image", help="Optional path for saving the cluster/score visualization.")
    parser.add_argument("--no-show", action="store_true", help="Do not open the image window.")
    parser.add_argument(
        "--no-terrain-corrections",
        action="store_true",
        help="Disable crown-based terrain corrections after model prediction.",
    )
    parser.add_argument(
        "--no-middle-kingdom-bonus",
        action="store_true",
        help="Disable the +10 bonus for castle/home in the center tile.",
    )
    parser.add_argument(
        "--no-harmony-bonus",
        action="store_true",
        help="Disable the +5 Harmony bonus for a complete board.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    params = load_params(args.params)
    bundle = load_model_bundle(args.model_pkl)

    board_size = int(params.get("BOARD_SIZE", bundle.get("board_size", 5)))
    tile_size = bundle.get("tile_size", params.get("TILE_SIZE", (100, 100)))
    image_path = resolve_path(args.image)
    image = read_board_image(image_path, board_size, tile_size)

    terrain_grid = classify_terrains(image, image_path, bundle)
    crown_grid = count_board_crowns(image, board_size, tile_size, params)
    corrections = []

    if not args.no_terrain_corrections:
        terrain_grid, corrections = apply_terrain_corrections(terrain_grid, crown_grid)

    terrain_points, components = score_board(terrain_grid, crown_grid)
    bonuses = calculate_bonuses(
        terrain_grid,
        use_middle_kingdom_bonus=not args.no_middle_kingdom_bonus,
        use_harmony_bonus=not args.no_harmony_bonus,
    )
    total_points = terrain_points + sum(bonus["points"] for bonus in bonuses)

    result = result_to_dict(
        image_path,
        terrain_grid,
        crown_grid,
        components,
        terrain_points,
        total_points,
        bonuses,
        corrections,
    )
    visualization = render_score_image(
        image,
        terrain_grid,
        crown_grid,
        components,
        terrain_points,
        total_points,
        tile_size,
        bonuses,
    )

    print_result(
        image_path,
        terrain_grid,
        crown_grid,
        components,
        terrain_points,
        total_points,
        bonuses,
        corrections,
    )

    if args.json_path:
        save_json(args.json_path, result)
        print(f"\nSaved JSON result to {Path(args.json_path).resolve()}")

    if args.output_image:
        output_image_path = Path(args.output_image)
        output_image_path.parent.mkdir(parents=True, exist_ok=True)
        cv.imwrite(str(output_image_path), visualization)
        print(f"\nSaved visualization to {output_image_path.resolve()}")

    if not args.no_show:
        show_image("Kingdomino clusters and score", visualization)


if __name__ == "__main__":
    main()
