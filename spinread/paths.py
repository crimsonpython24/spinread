import os

import numpy as np

CACHE_DIR = "cache"


def results_path(folder, file_name):
    os.makedirs(os.path.join("results", folder), exist_ok=True)
    return os.path.join("results", folder, file_name)


def cache_path(file_name):
    os.makedirs(CACHE_DIR, exist_ok=True)
    return os.path.join(CACHE_DIR, file_name)


def load_arrays(path):
    with np.load(path) as arrays:
        return {name: arrays[name] for name in arrays.files}


def dev_scores_path(method):
    return results_path("dev", f"{method}_dev.csv")


def dev_predictions_path(method, window, level):
    return cache_path(f"prediction_{method}_{window}_{level}.npz")


def test_predictions_path(window, level):
    return cache_path(f"test_predictions_{window}_{level}.npz")


def error_bins_path(window, level, component):
    return results_path("errors", f"error_bins_{window}_{level}_{component}.csv")
