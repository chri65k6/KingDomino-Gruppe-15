import argparse
from pathlib import Path

import cv2 as cv

from k02_kingdomino_exam_common import (
    DEFAULT_IMAGE,
    DEFAULT_PARAMS_JSON,
    count_board_crowns,
    format_grid,
    load_params,
    parse_tile_size,
    read_board_image,
    render_crown_grid_image,
    resolve_path,
    save_json,
    show_image,
)


DEFAULT_OUTPUT_IMAGE = Path(__file__).resolve().parent / "outputs" / "crown_detection" / "crown_preview.png"
DEFAULT_OUTPUT_JSON = Path(__file__).resolve().parent / "outputs" / "crown_detection" / "crown_counts.json"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Genkend kroner i et 5x5 Kingdomino-board med templates."
    )
    parser.add_argument(
        "image",
        nargs="?",
        default=str(DEFAULT_IMAGE),
        help=f"Path, filnavn eller billede-id. Default: {DEFAULT_IMAGE}",
    )
    parser.add_argument("--params", default=str(DEFAULT_PARAMS_JSON), help="Path to kingdomino_params.json or .pkl.")
    parser.add_argument("--json", dest="json_path", default=str(DEFAULT_OUTPUT_JSON), help="Gem resultatet som JSON.")
    parser.add_argument("--output-image", default=str(DEFAULT_OUTPUT_IMAGE), help="Gem en visning med crown counts.")
    parser.add_argument("--no-show", action="store_true", help="Åbn ikke preview-vinduet.")
    return parser.parse_args()


def main():
    args = parse_args()
    params = load_params(args.params)
    board_size = int(params.get("BOARD_SIZE", 5))
    tile_size = params.get("TILE_SIZE", (100, 100))

    image_path = resolve_path(args.image)
    image = read_board_image(image_path, board_size, tile_size)
    crown_grid = count_board_crowns(image, board_size, tile_size, params)
    total_crowns = sum(sum(int(value) for value in row) for row in crown_grid)

    print(f"Image: {image_path}")
    print("\nCrown grid:")
    print(format_grid(crown_grid, width=3))
    print(f"\nTotal crowns: {total_crowns}")

    preview = render_crown_grid_image(image, crown_grid, tile_size)

    if args.output_image:
        output_image_path = Path(args.output_image)
        output_image_path.parent.mkdir(parents=True, exist_ok=True)
        cv.imwrite(str(output_image_path), preview)
        print(f"\nSaved crown preview to {output_image_path.resolve()}")

    if args.json_path:
        save_json(
            args.json_path,
            {
                "image_path": str(image_path),
                "tile_size": list(parse_tile_size(tile_size)),
                "crown_grid": crown_grid,
                "total_crowns": total_crowns,
            },
        )
        print(f"Saved JSON result to {Path(args.json_path).resolve()}")

    if not args.no_show:
        show_image("Kingdomino crown detection", preview)


if __name__ == "__main__":
    main()
