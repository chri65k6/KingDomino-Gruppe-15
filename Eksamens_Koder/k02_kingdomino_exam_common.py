import json
import pickle
import sys
import types
from collections import deque
from pathlib import Path

import cv2 as cv
import numpy as np
import pandas as pd
from skimage.feature import hog as skimage_hog
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler

sys.modules.setdefault("kingdomino_exam_common", sys.modules[__name__])


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATASET_DIR = DATA_DIR / "King Domino dataset"
TEMPLATE_DIR = DATA_DIR / "Templates"
OUTPUT_DIR = BASE_DIR / "outputs"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

DEFAULT_MODEL_PKL = ARTIFACTS_DIR / "king_domino_final_model.pkl"
DEFAULT_PARAMS_JSON = ARTIFACTS_DIR / "kingdomino_params.json"
DEFAULT_PARAMS_PKL = ARTIFACTS_DIR / "kingdomino_params.pkl"
DEFAULT_IMAGE = DATASET_DIR / "63.jpg"

BOARD_SIZE = 5
DEFAULT_TILE_SIZE = (100, 100)

HOG_ORIENTATIONS = 8
HOG_PIXELS_PER_CELL = (30, 30)
HOG_CELLS_PER_BLOCK = (2, 2)
HOG_BLOCK_NORM = "L2-Hys"
SIFT_MAX_DESCRIPTORS_PER_IMAGE = 50

TERRAIN_CLASSES = {"field", "forest", "grass", "mine", "swamp", "water"}
CASTLE_CLASSES = {"castle", "home"}
INVALID_HARMONY_CLASSES = {"", "x", "unknown", "empty", "none"}
MIDDLE_KINGDOM_BONUS = 10
HARMONY_BONUS = 5
CLUSTER_COLORS = [
    (64, 180, 255),
    (86, 204, 113),
    (255, 171, 64),
    (168, 102, 255),
    (255, 91, 91),
    (80, 220, 220),
    (190, 190, 80),
    (220, 120, 190),
    (120, 180, 120),
    (100, 150, 255),
]


class MultiFeatureWeighter(BaseEstimator, TransformerMixin):
    """Compatibility class used when loading the trained pickle bundle."""

    def __init__(
        self,
        hsv_cols=None,
        sift_cols=None,
        hog_cols=None,
        hsv_weight=1.0,
        sift_weight=1.0,
        hog_weight=1.0,
    ):
        self.hsv_cols = hsv_cols
        self.sift_cols = sift_cols
        self.hog_cols = hog_cols
        self.hsv_weight = hsv_weight
        self.sift_weight = sift_weight
        self.hog_weight = hog_weight

    def fit(self, X, y=None):
        X = self._as_frame(X)
        self.hsv_cols_ = self.hsv_cols or ["hue", "saturation", "value"]
        self.sift_cols_ = self.sift_cols or [
            column for column in X.columns if column == "num_sift_keypoints" or column.startswith("sift_")
        ]
        self.hog_cols_ = self.hog_cols or [column for column in X.columns if column.startswith("hog_")]

        self.hsv_scaler_ = StandardScaler().fit(X[self.hsv_cols_])
        self.sift_scaler_ = StandardScaler().fit(X[self.sift_cols_])
        self.hog_scaler_ = StandardScaler().fit(X[self.hog_cols_])
        return self

    def transform(self, X):
        X = self._as_frame(X)
        hsv = self.hsv_scaler_.transform(X[self.hsv_cols_]) * self.hsv_weight
        sift = self.sift_scaler_.transform(X[self.sift_cols_]) * self.sift_weight
        hog = self.hog_scaler_.transform(X[self.hog_cols_]) * self.hog_weight
        return np.hstack([hsv, sift, hog])

    @staticmethod
    def _as_frame(X):
        if isinstance(X, pd.DataFrame):
            return X
        return pd.DataFrame(X)


feature_pipeline_module = types.ModuleType("kingdomino_feature_pipeline")
feature_pipeline_module.MultiFeatureWeighter = MultiFeatureWeighter
sys.modules.setdefault("kingdomino_feature_pipeline", feature_pipeline_module)


def ensure_output_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def image_sort_key(path):
    path = Path(path)
    try:
        return int(path.stem)
    except ValueError:
        return path.stem


def list_dataset_images():
    images = []
    for pattern in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
        images.extend(DATASET_DIR.glob(pattern))
    return sorted(images, key=image_sort_key)


def resolve_path(path):
    path = Path(path)
    if path.is_file():
        return path

    search_roots = [BASE_DIR, DATA_DIR, DATASET_DIR, TEMPLATE_DIR, OUTPUT_DIR, ARTIFACTS_DIR]
    for root in search_roots:
        candidate = root / path
        if candidate.is_file():
            return candidate

    if not path.suffix:
        for root in (DATASET_DIR, BASE_DIR):
            for extension in (".jpg", ".jpeg", ".png", ".bmp"):
                candidate = root / f"{path}{extension}"
                if candidate.is_file():
                    return candidate

    return path


def load_pickle(path):
    with resolve_path(path).open("rb") as file:
        return pickle.load(file)


def load_json(path):
    with resolve_path(path).open("r", encoding="utf-8") as file:
        return json.load(file)


def load_params(path=None):
    if path is None:
        if DEFAULT_PARAMS_JSON.is_file():
            return load_json(DEFAULT_PARAMS_JSON)
        return load_pickle(DEFAULT_PARAMS_PKL)

    resolved = resolve_path(path)
    if resolved.suffix.lower() == ".json":
        return load_json(resolved)
    return load_pickle(resolved)


def load_model_bundle(path=DEFAULT_MODEL_PKL):
    return load_pickle(path)


def save_json(path, payload):
    path = Path(path)
    ensure_output_dir(path.parent)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


def parse_tile_size(tile_size):
    if isinstance(tile_size, (tuple, list)):
        return int(tile_size[0]), int(tile_size[1])
    return int(tile_size), int(tile_size)


def read_board_image(image_path, board_size=BOARD_SIZE, tile_size=DEFAULT_TILE_SIZE):
    image_path = resolve_path(image_path)
    image = cv.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")

    tile_width, tile_height = parse_tile_size(tile_size)
    target_width = board_size * tile_width
    target_height = board_size * tile_height

    if image.shape[1] != target_width or image.shape[0] != target_height:
        interpolation = cv.INTER_AREA if image.shape[1] > target_width else cv.INTER_LINEAR
        image = cv.resize(image, (target_width, target_height), interpolation=interpolation)

    return image


def get_tile(image, row, col, tile_width, tile_height, buffer=0, border_mode=cv.BORDER_REPLICATE):
    image_height, image_width = image.shape[:2]
    tile_x1 = col * tile_width
    tile_y1 = row * tile_height
    tile_x2 = (col + 1) * tile_width
    tile_y2 = (row + 1) * tile_height

    desired_x1 = tile_x1 - buffer
    desired_y1 = tile_y1 - buffer
    desired_x2 = tile_x2 + buffer
    desired_y2 = tile_y2 + buffer

    crop_x1 = max(0, desired_x1)
    crop_y1 = max(0, desired_y1)
    crop_x2 = min(image_width, desired_x2)
    crop_y2 = min(image_height, desired_y2)

    tile = image[crop_y1:crop_y2, crop_x1:crop_x2]

    pad_left = crop_x1 - desired_x1
    pad_top = crop_y1 - desired_y1
    pad_right = desired_x2 - crop_x2
    pad_bottom = desired_y2 - crop_y2

    if pad_left or pad_top or pad_right or pad_bottom:
        tile = cv.copyMakeBorder(tile, pad_top, pad_bottom, pad_left, pad_right, border_mode)

    count_area = (
        tile_x1 - desired_x1,
        tile_y1 - desired_y1,
        tile_x2 - desired_x1,
        tile_y2 - desired_y1,
    )
    return tile, count_area


def split_board(image, board_size=BOARD_SIZE, tile_size=DEFAULT_TILE_SIZE):
    tile_width, tile_height = parse_tile_size(tile_size)
    return [
        [get_tile(image, row, col, tile_width, tile_height)[0] for col in range(board_size)]
        for row in range(board_size)
    ]


def create_sift():
    if not hasattr(cv, "SIFT_create"):
        raise RuntimeError("OpenCV SIFT is not available in this Python environment.")
    return cv.SIFT_create()


def resize_tile(tile, tile_size=DEFAULT_TILE_SIZE):
    tile_width, tile_height = parse_tile_size(tile_size)
    if tile.shape[1] == tile_width and tile.shape[0] == tile_height:
        return tile
    return cv.resize(tile, (tile_width, tile_height), interpolation=cv.INTER_AREA)


def tile_to_gray(tile):
    if len(tile.shape) == 2:
        return tile
    return cv.cvtColor(tile, cv.COLOR_BGR2GRAY)


def extract_hsv_feature_values(tile, tile_size=DEFAULT_TILE_SIZE):
    tile = resize_tile(tile, tile_size)
    hsv = cv.cvtColor(tile, cv.COLOR_BGR2HSV)

    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    median_h = float(np.median(h))
    median_s = float(np.median(s))
    median_v = float(np.median(v))

    return {
        "hue": median_h,
        "saturation": median_s,
        "value": median_v,
        "mean_h": float(np.mean(h)),
        "mean_s": float(np.mean(s)),
        "mean_v": float(np.mean(v)),
        "std_h": float(np.std(h)),
        "std_s": float(np.std(s)),
        "std_v": float(np.std(v)),
        "hsv_hue": median_h,
        "hsv_saturation": median_s,
        "hsv_value": median_v,
    }


def extract_sift_descriptors(tile, sift_detector, tile_size=DEFAULT_TILE_SIZE, max_descriptors=SIFT_MAX_DESCRIPTORS_PER_IMAGE):
    tile = resize_tile(tile, tile_size)
    gray = tile_to_gray(tile)
    keypoints, descriptors = sift_detector.detectAndCompute(gray, None)

    if descriptors is None or len(descriptors) == 0:
        return np.empty((0, 128), dtype=np.float32), 0

    if len(descriptors) > max_descriptors:
        descriptors = descriptors[:max_descriptors]

    return descriptors.astype(np.float32), len(keypoints)


def descriptors_to_sift_histogram(descriptors, kmeans):
    hist = np.zeros(kmeans.n_clusters, dtype=np.float32)

    if descriptors is None or len(descriptors) == 0:
        return hist

    cluster_ids = kmeans.predict(descriptors)
    for cluster_id in cluster_ids:
        hist[cluster_id] += 1.0

    if hist.sum() > 0:
        hist = hist / hist.sum()

    return hist


def extract_hog_feature_array(tile, tile_size=DEFAULT_TILE_SIZE, feature_params=None):
    tile = resize_tile(tile, tile_size)
    gray = tile_to_gray(tile)
    feature_params = feature_params or {}
    orientations = int(feature_params.get("hog_orientations", HOG_ORIENTATIONS))
    pixels_per_cell = tuple(feature_params.get("hog_pixels_per_cell", HOG_PIXELS_PER_CELL))
    cells_per_block = tuple(feature_params.get("hog_cells_per_block", HOG_CELLS_PER_BLOCK))
    block_norm = feature_params.get("hog_block_norm", HOG_BLOCK_NORM)

    return skimage_hog(
        gray,
        orientations=orientations,
        pixels_per_cell=pixels_per_cell,
        cells_per_block=cells_per_block,
        block_norm=block_norm,
        visualize=False,
        feature_vector=True,
    )


def build_tile_feature_record(tile, row, col, image_path, bundle, tile_image_path="", label="", sift_detector=None):
    feature_params = bundle.get("feature_params", {})
    sift_detector = sift_detector or create_sift()
    descriptors, num_keypoints = extract_sift_descriptors(
        tile,
        sift_detector,
        bundle.get("tile_size", DEFAULT_TILE_SIZE),
        max_descriptors=int(feature_params.get("sift_max_descriptors_per_image", SIFT_MAX_DESCRIPTORS_PER_IMAGE)),
    )
    sift_histogram = descriptors_to_sift_histogram(descriptors, bundle["sift_kmeans"])
    hog_features = extract_hog_feature_array(tile, bundle.get("tile_size", DEFAULT_TILE_SIZE), feature_params)
    hsv_values = extract_hsv_feature_values(tile, bundle.get("tile_size", DEFAULT_TILE_SIZE))

    record = {
        "image_id": str(Path(image_path).stem),
        "row": int(row),
        "col": int(col),
        "tile_index": int(row * BOARD_SIZE + col),
        "source_image_path": str(Path(image_path).resolve()),
        "tile_image_path": str(tile_image_path),
        "label": label,
        "notes": "",
        "csv_file": "",
        "img_width": int(tile.shape[1]),
        "img_height": int(tile.shape[0]),
        "num_sift_keypoints": int(num_keypoints),
    }
    record.update(hsv_values)

    for index, value in enumerate(sift_histogram):
        record[f"sift_{index}"] = float(value)

    for index, value in enumerate(hog_features):
        record[f"hog_{index}"] = float(value)

    return record


def build_board_feature_dataframe(image_path, bundle):
    image = read_board_image(
        image_path,
        int(bundle.get("board_size", BOARD_SIZE)),
        bundle.get("tile_size", DEFAULT_TILE_SIZE),
    )
    board_size = int(bundle.get("board_size", BOARD_SIZE))
    tile_size = bundle.get("tile_size", DEFAULT_TILE_SIZE)
    tiles = split_board(image, board_size, tile_size)
    rows = []
    sift_detector = create_sift()

    for row in range(board_size):
        for col in range(board_size):
            rows.append(
                build_tile_feature_record(
                    tiles[row][col],
                    row,
                    col,
                    image_path,
                    bundle,
                    sift_detector=sift_detector,
                )
            )

    return pd.DataFrame(rows)


def align_features_for_model(feature_df, bundle):
    aligned = feature_df.copy()
    for column in bundle["feature_columns"]:
        if column not in aligned.columns:
            aligned[column] = 0.0
    return aligned[bundle["feature_columns"]]


def classify_terrains(image, image_path, bundle):
    board_size = int(bundle.get("board_size", BOARD_SIZE))
    tile_size = bundle.get("tile_size", DEFAULT_TILE_SIZE)
    tiles = split_board(image, board_size, tile_size)
    rows = []
    sift_detector = create_sift()

    for row in range(board_size):
        for col in range(board_size):
            rows.append(
                build_tile_feature_record(
                    tiles[row][col],
                    row,
                    col,
                    image_path,
                    bundle,
                    sift_detector=sift_detector,
                )
            )

    feature_frame = pd.DataFrame(rows)
    encoded_predictions = bundle["model"].predict(align_features_for_model(feature_frame, bundle))
    terrain_predictions = bundle["label_encoder"].inverse_transform(encoded_predictions)

    terrain_grid = []
    index = 0
    for _row in range(board_size):
        terrain_row = []
        for _col in range(board_size):
            terrain_row.append(str(terrain_predictions[index]))
            index += 1
        terrain_grid.append(terrain_row)

    return terrain_grid


def create_color_histogram(image):
    hsv_image = cv.cvtColor(image, cv.COLOR_BGR2HSV)
    hist = cv.calcHist([hsv_image], [0, 1], None, [16, 8], [0, 180, 0, 256])
    cv.normalize(hist, hist, 0, 1, cv.NORM_MINMAX)
    return hist


def compare_color_histograms(image, template_hist):
    image_hist = create_color_histogram(image)
    score = cv.compareHist(image_hist, template_hist, cv.HISTCMP_CORREL)

    if np.isnan(score):
        return 0.0

    return float(np.clip((score + 1) / 2, 0, 1))


def get_match_scales(params):
    if "MATCH_SCALES" in params:
        return np.asarray(params["MATCH_SCALES"], dtype=float)

    start = float(params.get("MATCH_SCALE_START", 0.85))
    end = float(params.get("MATCH_SCALE_END", 1.15))
    count = int(params.get("MATCH_SCALE_COUNT", 50))
    return np.linspace(start, end, count)


def load_crown_templates(params):
    template_dir = TEMPLATE_DIR
    params_template_dir = Path(params.get("TEMPLATE_DIR", TEMPLATE_DIR))

    if not template_dir.is_dir() and params_template_dir.is_dir():
        template_dir = params_template_dir

    templates = []
    for path in sorted(template_dir.glob("*.png")):
        template = cv.imread(str(path))
        if template is None:
            continue

        for scale in get_match_scales(params):
            resized = cv.resize(template, None, fx=float(scale), fy=float(scale))
            height, width = resized.shape[:2]

            if height == 0 or width == 0:
                continue

            templates.append(
                {
                    "filename": path.name,
                    "blur": cv.GaussianBlur(resized, (3, 3), 0),
                    "hist": create_color_histogram(resized),
                    "w": width,
                    "h": height,
                }
            )

    if not templates:
        raise FileNotFoundError(f"No crown templates found in {template_dir}")

    return templates


def is_match_inside_count_area(x, y, width, height, count_area):
    area_x1, area_y1, area_x2, area_y2 = count_area
    center_x = x + width / 2
    center_y = y + height / 2
    return area_x1 <= center_x < area_x2 and area_y1 <= center_y < area_y2


def count_crowns(tile, count_area, templates, params):
    threshold = float(params.get("TEMPLATE_MATCH_THRESHOLD", 0.78))
    color_threshold = float(params.get("COLOR_HIST_THRESHOLD", 0.60))
    template_weight = float(params.get("TEMPLATE_SCORE_WEIGHT", 0.75))
    color_weight = float(params.get("COLOR_SCORE_WEIGHT", 0.75))

    tile_blur = cv.GaussianBlur(tile, (3, 3), 0)
    matches = []

    for template in templates:
        height = template["h"]
        width = template["w"]

        if height > tile_blur.shape[0] or width > tile_blur.shape[1]:
            continue

        result = cv.matchTemplate(tile_blur, template["blur"], cv.TM_CCOEFF_NORMED)
        locations = np.where(result >= threshold)

        for point in zip(*locations[::-1]):
            x, y = point
            if not is_match_inside_count_area(x, y, width, height, count_area):
                continue

            candidate = tile[y : y + height, x : x + width]
            color_score = compare_color_histograms(candidate, template["hist"])

            if color_score < color_threshold:
                continue

            template_score = float(result[y, x])
            combined_score = (template_score * template_weight) + (color_score * color_weight)
            matches.append((x, y, width, height, combined_score))

    matches = sorted(matches, key=lambda match: match[4], reverse=True)
    filtered = []

    for match in matches:
        x, y, width, height, _ = match
        too_close = any(abs(x - fx) < width * 0.5 and abs(y - fy) < height * 0.5 for fx, fy, *_ in filtered)
        if not too_close:
            filtered.append(match)

    return len(filtered)


def count_board_crowns(image, board_size, tile_size, params):
    tile_width, tile_height = parse_tile_size(tile_size)
    buffer = int(params.get("CROWN_SEARCH_BUFFER", 10))
    border_mode = int(params.get("EDGE_PADDING_MODE", cv.BORDER_REPLICATE))
    templates = load_crown_templates(params)
    crown_grid = []

    for row in range(board_size):
        crown_row = []
        for col in range(board_size):
            tile, count_area = get_tile(image, row, col, tile_width, tile_height, buffer, border_mode)
            crown_row.append(count_crowns(tile, count_area, templates, params))
        crown_grid.append(crown_row)

    return crown_grid


def score_board(terrain_grid, crown_grid):
    board_size = len(terrain_grid)
    visited = [[False for _ in range(board_size)] for _ in range(board_size)]
    components = []
    total_points = 0

    for row in range(board_size):
        for col in range(board_size):
            if visited[row][col]:
                continue

            terrain = terrain_grid[row][col]
            queue = deque([(row, col)])
            visited[row][col] = True
            cells = []
            crowns = 0

            while queue:
                current_row, current_col = queue.popleft()
                cells.append([current_row, current_col])
                crowns += int(crown_grid[current_row][current_col])

                for next_row, next_col in (
                    (current_row - 1, current_col),
                    (current_row + 1, current_col),
                    (current_row, current_col - 1),
                    (current_row, current_col + 1),
                ):
                    if not (0 <= next_row < board_size and 0 <= next_col < board_size):
                        continue
                    if visited[next_row][next_col] or terrain_grid[next_row][next_col] != terrain:
                        continue
                    visited[next_row][next_col] = True
                    queue.append((next_row, next_col))

            size = len(cells)
            points = size * crowns if terrain in TERRAIN_CLASSES else 0
            total_points += points
            components.append(
                {
                    "terrain": terrain,
                    "cells": cells,
                    "size": size,
                    "crowns": crowns,
                    "points": points,
                }
            )

    return total_points, components


def has_complete_board_for_harmony(terrain_grid):
    board_size = len(terrain_grid)
    if board_size == 0:
        return False

    for row in terrain_grid:
        if len(row) != board_size:
            return False
        for terrain in row:
            if str(terrain).strip().lower() in INVALID_HARMONY_CLASSES:
                return False

    return True


def calculate_bonuses(terrain_grid, use_middle_kingdom_bonus=True, use_harmony_bonus=True):
    bonuses = []
    board_size = len(terrain_grid)

    if use_middle_kingdom_bonus and board_size % 2 == 1:
        center = board_size // 2
        center_terrain = terrain_grid[center][center]
        if center_terrain in CASTLE_CLASSES:
            bonuses.append(
                {
                    "name": "Middle Kingdom",
                    "points": MIDDLE_KINGDOM_BONUS,
                    "description": "castle/home is placed in the center tile",
                    "cell": [center, center],
                }
            )

    if use_harmony_bonus and has_complete_board_for_harmony(terrain_grid):
        bonuses.append(
            {
                "name": "Harmony",
                "points": HARMONY_BONUS,
                "description": "all board positions are filled",
            }
        )

    return bonuses


def apply_terrain_corrections(terrain_grid, crown_grid):
    corrected_grid = [row[:] for row in terrain_grid]
    board_size = len(terrain_grid)
    visited = [[False for _ in range(board_size)] for _ in range(board_size)]
    corrections = []

    for row in range(board_size):
        for col in range(board_size):
            if visited[row][col] or terrain_grid[row][col] != "forest":
                continue

            queue = deque([(row, col)])
            visited[row][col] = True
            cells = []
            max_crowns = 0

            while queue:
                current_row, current_col = queue.popleft()
                cells.append([current_row, current_col])
                max_crowns = max(max_crowns, int(crown_grid[current_row][current_col]))

                for next_row, next_col in (
                    (current_row - 1, current_col),
                    (current_row + 1, current_col),
                    (current_row, current_col - 1),
                    (current_row, current_col + 1),
                ):
                    if not (0 <= next_row < board_size and 0 <= next_col < board_size):
                        continue
                    if visited[next_row][next_col] or terrain_grid[next_row][next_col] != "forest":
                        continue
                    visited[next_row][next_col] = True
                    queue.append((next_row, next_col))

            if max_crowns < 2:
                continue

            for cell_row, cell_col in cells:
                corrected_grid[cell_row][cell_col] = "mine"

            corrections.append(
                {
                    "from": "forest",
                    "to": "mine",
                    "reason": "forest cluster contains a tile with 2 or more crowns",
                    "cells": cells,
                }
            )

    return corrected_grid, corrections


def format_grid(grid, width=8):
    return "\n".join("  " + " ".join(str(value).ljust(width) for value in row) for row in grid)


def print_result(
    image_path,
    terrain_grid,
    crown_grid,
    components,
    terrain_points,
    total_points,
    bonuses=None,
    corrections=None,
):
    print(f"Image: {image_path}")
    print("\nTerrain grid:")
    print(format_grid(terrain_grid))
    print("\nCrown grid:")
    print(format_grid(crown_grid, width=3))

    if corrections:
        print("\nTerrain corrections:")
        for correction in corrections:
            cells = ", ".join(f"({row},{col})" for row, col in correction["cells"])
            print(f"  {correction['from']} -> {correction['to']}: {cells}")

    print("\nScoring components:")
    for component in components:
        if component["points"] == 0:
            continue
        cells = ", ".join(f"({row},{col})" for row, col in component["cells"])
        print(
            f"  {component['terrain']}: "
            f"{component['size']} tiles * {component['crowns']} crowns = "
            f"{component['points']} points [{cells}]"
        )

    if bonuses:
        print("\nBonuses:")
        for bonus in bonuses:
            print(f"  {bonus['name']}: +{bonus['points']} points")

    print(f"\nTerrain points: {terrain_points}")
    print(f"\nTotal points: {total_points}")


def result_to_dict(
    image_path,
    terrain_grid,
    crown_grid,
    components,
    terrain_points,
    total_points,
    bonuses=None,
    corrections=None,
):
    return {
        "image_path": str(image_path),
        "terrain_grid": terrain_grid,
        "crown_grid": crown_grid,
        "components": components,
        "terrain_points": terrain_points,
        "bonus_points": sum(bonus["points"] for bonus in bonuses or []),
        "bonuses": bonuses or [],
        "total_points": total_points,
        "terrain_corrections": corrections or [],
    }


def draw_rounded_rect(image, top_left, bottom_right, color, radius=8, alpha=1.0):
    overlay = image.copy()
    x1, y1 = top_left
    x2, y2 = bottom_right
    radius = max(0, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))

    cv.rectangle(overlay, (x1 + radius, y1), (x2 - radius, y2), color, -1)
    cv.rectangle(overlay, (x1, y1 + radius), (x2, y2 - radius), color, -1)
    cv.circle(overlay, (x1 + radius, y1 + radius), radius, color, -1)
    cv.circle(overlay, (x2 - radius, y1 + radius), radius, color, -1)
    cv.circle(overlay, (x1 + radius, y2 - radius), radius, color, -1)
    cv.circle(overlay, (x2 - radius, y2 - radius), radius, color, -1)

    if alpha >= 1.0:
        image[:] = overlay
    else:
        cv.addWeighted(overlay, alpha, image, 1.0 - alpha, 0, image)


def draw_text_with_background(
    image,
    text,
    origin,
    font_scale,
    color,
    bg_color=(20, 24, 28),
    thickness=1,
    padding=(6, 5),
    radius=6,
    alpha=0.82,
):
    font = cv.FONT_HERSHEY_SIMPLEX
    x, y = origin
    (width, height), baseline = cv.getTextSize(text, font, font_scale, thickness)
    pad_x, pad_y = padding
    draw_rounded_rect(
        image,
        (max(0, x - pad_x), max(0, y - height - pad_y)),
        (min(image.shape[1] - 1, x + width + pad_x), min(image.shape[0] - 1, y + baseline + pad_y)),
        bg_color,
        radius=radius,
        alpha=alpha,
    )
    cv.putText(image, text, (x, y), font, font_scale, color, thickness, cv.LINE_AA)


def put_panel_text(image, text, origin, font_scale, color, thickness=1):
    cv.putText(image, text, origin, cv.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv.LINE_AA)


def build_component_lookup(components):
    lookup = {}
    for index, component in enumerate(components, start=1):
        for row, col in component["cells"]:
            lookup[(row, col)] = index
    return lookup


def draw_cluster_boundaries(canvas, component, color, tile_width, tile_height):
    cells = {(row, col) for row, col in component["cells"]}
    edges = []

    for row, col in cells:
        x1 = col * tile_width
        y1 = row * tile_height
        x2 = x1 + tile_width
        y2 = y1 + tile_height

        if (row - 1, col) not in cells:
            edges.append(((x1, y1), (x2, y1)))
        if (row + 1, col) not in cells:
            edges.append(((x1, y2), (x2, y2)))
        if (row, col - 1) not in cells:
            edges.append(((x1, y1), (x1, y2)))
        if (row, col + 1) not in cells:
            edges.append(((x2, y1), (x2, y2)))

    shadow_color = (24, 28, 32)
    for start, end in edges:
        cv.line(canvas, start, end, shadow_color, 7, cv.LINE_AA)
    for start, end in edges:
        cv.line(canvas, start, end, color, 4, cv.LINE_AA)


def choose_score_badge_cell(component, crown_grid):
    cells = [(row, col) for row, col in component["cells"]]
    cell_set = set(cells)
    center_row = sum(row for row, _col in cells) / len(cells)
    center_col = sum(col for _row, col in cells) / len(cells)

    def score_cell(cell):
        row, col = cell
        same_neighbors = sum(
            (next_row, next_col) in cell_set
            for next_row, next_col in (
                (row - 1, col),
                (row + 1, col),
                (row, col - 1),
                (row, col + 1),
            )
        )
        distance = abs(row - center_row) + abs(col - center_col)
        crowns = int(crown_grid[row][col])
        return (same_neighbors * 12) - (distance * 3) - (crowns * 2)

    return max(cells, key=score_cell)


def draw_score_badge(board, component, crown_grid, tile_width, tile_height):
    row, col = choose_score_badge_cell(component, crown_grid)
    label = f"{component['points']}p"
    font_scale = 0.48
    thickness = 2
    (label_width, _), _ = cv.getTextSize(label, cv.FONT_HERSHEY_SIMPLEX, font_scale, thickness)

    x1 = col * tile_width
    y1 = row * tile_height
    badge_x = x1 + tile_width - label_width - 14
    badge_y = y1 + 54

    draw_text_with_background(
        board,
        label,
        (badge_x, badge_y),
        font_scale,
        (255, 255, 255),
        bg_color=(24, 92, 46),
        thickness=thickness,
        padding=(7, 5),
        radius=8,
        alpha=0.88,
    )


def render_crown_grid_image(image, crown_grid, tile_size=DEFAULT_TILE_SIZE):
    board = image.copy()
    tile_width, tile_height = parse_tile_size(tile_size)
    board_size = len(crown_grid)

    for row in range(board_size + 1):
        y = row * tile_height
        cv.line(board, (0, y), (board.shape[1], y), (255, 255, 255), 1)

    for col in range(board_size + 1):
        x = col * tile_width
        cv.line(board, (x, 0), (x, board.shape[0]), (255, 255, 255), 1)

    for row in range(board_size):
        for col in range(board_size):
            x = col * tile_width
            y = row * tile_height
            crowns = int(crown_grid[row][col])
            badge_color = (31, 132, 198) if crowns else (36, 40, 44)
            draw_text_with_background(
                board,
                f"K: {crowns}",
                (x + 8, y + tile_height - 12),
                0.56,
                (255, 255, 255),
                bg_color=badge_color,
                alpha=0.84,
            )

    return board


def render_score_image(
    image,
    terrain_grid,
    crown_grid,
    components,
    terrain_points,
    total_points,
    tile_size,
    bonuses=None,
):
    bonuses = bonuses or []
    board = image.copy()
    tile_width, tile_height = parse_tile_size(tile_size)
    board_size = len(terrain_grid)
    overlay = board.copy()

    for index, component in enumerate(components, start=1):
        color = CLUSTER_COLORS[(index - 1) % len(CLUSTER_COLORS)]
        for row, col in component["cells"]:
            x1 = col * tile_width
            y1 = row * tile_height
            x2 = x1 + tile_width
            y2 = y1 + tile_height
            cv.rectangle(overlay, (x1, y1), (x2, y2), color, -1)

    board = cv.addWeighted(overlay, 0.16, board, 0.84, 0)

    for row in range(board_size + 1):
        y = row * tile_height
        cv.line(board, (0, y), (board.shape[1], y), (255, 255, 255), 1)

    for col in range(board_size + 1):
        x = col * tile_width
        cv.line(board, (x, 0), (x, board.shape[0]), (255, 255, 255), 1)

    component_lookup = build_component_lookup(components)

    for index, component in enumerate(components, start=1):
        color = CLUSTER_COLORS[(index - 1) % len(CLUSTER_COLORS)]
        draw_cluster_boundaries(board, component, color, tile_width, tile_height)

    for row in range(board_size):
        for col in range(board_size):
            x = col * tile_width
            y = row * tile_height
            terrain = terrain_grid[row][col]
            crowns = crown_grid[row][col]
            cluster_id = component_lookup[(row, col)]
            draw_text_with_background(
                board,
                f"{cluster_id}. {terrain}",
                (x + 7, y + 22),
                0.42,
                (255, 255, 255),
                bg_color=(22, 26, 30),
                alpha=0.72,
            )
            crown_bg = (31, 132, 198) if crowns else (36, 40, 44)
            draw_text_with_background(
                board,
                f"K: {crowns}",
                (x + 7, y + tile_height - 11),
                0.48,
                (255, 255, 255),
                bg_color=crown_bg,
                alpha=0.80,
            )

    for component in components:
        if component["points"] == 0:
            continue
        draw_score_badge(board, component, crown_grid, tile_width, tile_height)

    panel_width = 440
    panel = np.full((board.shape[0], panel_width, 3), (247, 246, 242), dtype=np.uint8)
    cv.line(panel, (0, 0), (0, panel.shape[0]), (218, 216, 208), 2)

    put_panel_text(panel, "Kingdomino", (24, 39), 0.92, (34, 34, 34), 2)
    put_panel_text(panel, "Pointberegner", (26, 66), 0.46, (110, 105, 96), 1)

    draw_rounded_rect(panel, (22, 86), (panel_width - 22, 158), (231, 246, 236), radius=14, alpha=1.0)
    put_panel_text(panel, "Samlet score", (42, 114), 0.50, (68, 92, 73), 1)
    put_panel_text(panel, str(total_points), (42, 146), 1.02, (23, 111, 54), 2)

    if bonuses:
        bonus_points = sum(bonus["points"] for bonus in bonuses)
        detail = f"Terrain {terrain_points}  +  bonus {bonus_points}"
        (detail_width, _), _ = cv.getTextSize(detail, cv.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        put_panel_text(panel, detail, (panel_width - 42 - detail_width, 146), 0.42, (71, 103, 78), 1)

    put_panel_text(panel, "Point pr. cluster", (24, 200), 0.62, (45, 45, 45), 2)
    put_panel_text(panel, "felter x kroner = point", (26, 224), 0.43, (115, 110, 100), 1)

    scoring_components = [
        (index, component)
        for index, component in enumerate(components, start=1)
        if component["points"] > 0
    ]

    if not scoring_components:
        draw_rounded_rect(panel, (24, 244), (panel_width - 24, 292), (255, 255, 255), radius=10, alpha=1.0)
        put_panel_text(panel, "Ingen scorende clusters.", (42, 275), 0.50, (70, 70, 70), 1)
    else:
        bonus_block_height = 0
        if bonuses:
            bonus_block_height = 36 + (len(bonuses) * 38)

        cluster_max_y = panel.shape[0] - 16 - bonus_block_height
        row_y = 244
        row_height = 42
        for index, component in scoring_components:
            if row_y + row_height > cluster_max_y:
                put_panel_text(panel, "...", (32, max(270, cluster_max_y - 6)), 0.58, (100, 100, 100), 1)
                break

            color = CLUSTER_COLORS[(index - 1) % len(CLUSTER_COLORS)]
            draw_rounded_rect(panel, (24, row_y), (panel_width - 24, row_y + 34), (255, 255, 255), radius=10, alpha=1.0)
            draw_rounded_rect(panel, (38, row_y + 9), (58, row_y + 27), color, radius=5, alpha=1.0)
            put_panel_text(panel, f"#{index} {component['terrain']}", (70, row_y + 23), 0.47, (45, 45, 45), 1)
            formula = f"{component['size']} x {component['crowns']} = {component['points']}"
            (formula_width, _), _ = cv.getTextSize(formula, cv.FONT_HERSHEY_SIMPLEX, 0.47, 1)
            put_panel_text(panel, formula, (panel_width - 42 - formula_width, row_y + 23), 0.47, (34, 92, 53), 1)
            row_y += row_height

    if bonuses:
        bonus_block_height = 36 + (len(bonuses) * 38)
        bonus_y = panel.shape[0] - bonus_block_height + 8
        put_panel_text(panel, "Bonus", (24, bonus_y), 0.58, (45, 45, 45), 2)
        bonus_y += 20
        for bonus in bonuses:
            if bonus_y + 32 > panel.shape[0] - 10:
                break
            draw_rounded_rect(panel, (24, bonus_y), (panel_width - 24, bonus_y + 32), (255, 255, 255), radius=9)
            put_panel_text(panel, bonus["name"], (42, bonus_y + 22), 0.44, (55, 55, 55), 1)
            text = f"+{bonus['points']}"
            (text_width, _), _ = cv.getTextSize(text, cv.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            put_panel_text(panel, text, (panel_width - 42 - text_width, bonus_y + 22), 0.48, (23, 111, 54), 1)
            bonus_y += 38

    return np.hstack([board, panel])


def show_image(window_name, image):
    cv.imshow(window_name, image)
    print(f"\nImage window opened: {window_name}. Press any key in the image window to close it.")
    cv.waitKey(0)
    cv.destroyAllWindows()
