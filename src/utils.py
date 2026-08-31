"""Shared constants and small utilities used across the GasSense pipeline."""
import json
import random
import numpy as np

RANDOM_SEED = 42

TRAIN_BATCHES = [1, 2, 3, 4, 5]
VAL_BATCHES = [6, 7]
TEST_BATCHES = [8, 9, 10]

GAS_NAMES = {
    1: "Ethanol",
    2: "Ethylene",
    3: "Ammonia",
    4: "Acetaldehyde",
    5: "Acetone",
    6: "Toluene",
}
CLASS_NAMES_ORDERED = ["Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene"]


def set_seed(seed: int = RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def load_json(path):
    with open(path) as f:
        return json.load(f)
