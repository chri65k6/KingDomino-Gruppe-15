import argparse
import json
import pickle
from pathlib import Path

import cv2 as cv
import numpy as np

from k02_kingdomino_exam_common import ARTIFACTS_DIR, BOARD_SIZE, DEFAULT_TILE_SIZE, TEMPLATE_DIR, ensure_output_dir


MATCH_SCALES = np.linspace(0.85, 1.15, 50)
TEMPLATE_MATCH_THRESHOLD = 0.78
COLOR_HIST_THRESHOLD = 0.60
TEMPLATE_SCORE_WEIGHT = 0.75
COLOR_SCORE_WEIGHT = 0.75
CROWN_SEARCH_BUFFER = 10
EDGE_PADDING_MODE = cv.BORDER_REPLICATE

DEFAULT_JSON_PATH = ARTIFACTS_DIR / "kingdomino_params.json"
DEFAULT_PKL_PATH = ARTIFACTS_DIR / "kingdomino_params.pkl"


def build_params():
    return {
        "MATCH_SCALES": MATCH_SCALES.tolist(),
        "MATCH_SCALE_START": float(MATCH_SCALES[0]),
        "MATCH_SCALE_END": float(MATCH_SCALES[-1]),
        "MATCH_SCALE_COUNT": int(len(MATCH_SCALES)),
        "TEMPLATE_MATCH_THRESHOLD": float(TEMPLATE_MATCH_THRESHOLD),
        "COLOR_HIST_THRESHOLD": float(COLOR_HIST_THRESHOLD),
        "TEMPLATE_SCORE_WEIGHT": float(TEMPLATE_SCORE_WEIGHT),
        "COLOR_SCORE_WEIGHT": float(COLOR_SCORE_WEIGHT),
        "BOARD_SIZE": int(BOARD_SIZE),
        "TILE_SIZE": list(DEFAULT_TILE_SIZE),
        "CROWN_SEARCH_BUFFER": int(CROWN_SEARCH_BUFFER),
        "EDGE_PADDING_MODE": int(EDGE_PADDING_MODE),
        "EDGE_PADDING_MODE_NAME": "cv.BORDER_REPLICATE",
        "TEMPLATE_DIR": str(TEMPLATE_DIR.resolve()),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Gem de lokale Kingdomino-params som JSON og valgfrit PKL.")
    parser.add_argument("--json-output", default=str(DEFAULT_JSON_PATH), help="Path to kingdomino_params.json.")
    parser.add_argument("--pkl-output", default=str(DEFAULT_PKL_PATH), help="Path to kingdomino_params.pkl.")
    parser.add_argument("--with-pkl", action="store_true", help="Gem også en legacy PKL-version af params.")
    return parser.parse_args()


def main():
    args = parse_args()
    params = build_params()

    json_path = Path(args.json_output)
    ensure_output_dir(json_path.parent)
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(params, file, indent=2)
    print(f"Saved JSON parameters to {json_path.resolve()}")

    if args.with_pkl:
        pkl_path = Path(args.pkl_output)
        ensure_output_dir(pkl_path.parent)
        with pkl_path.open("wb") as file:
            pickle.dump(params, file)
        print(f"Saved PKL parameters to {pkl_path.resolve()}")


if __name__ == "__main__":
    main()
