import sys


sys.modules.setdefault("dataset_split", sys.modules[__name__])


TRAINING_IMAGE_IDS = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
    11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
    21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
    31, 32, 33, 34, 35, 36, 37, 38, 39, 40,
    41, 42, 43, 44, 45, 48, 49, 52, 55, 57,
    58, 59, 60, 64, 66, 67, 70, 71, 72, 74,
]

TEST_IMAGE_IDS = [46, 47, 50, 51, 53, 54, 56, 61, 62, 63, 65, 68, 69, 73]


def get_training_image_ids():
    return list(TRAINING_IMAGE_IDS)


def get_test_image_ids():
    return list(TEST_IMAGE_IDS)
