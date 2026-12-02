import numpy as np
import pandas as pd

from spinread.inputs.cells import WINDOWS
from spinread.inputs.data import DEV
from spinread.paths import dev_predictions_path, dev_scores_path

METHODS = ["baseline", "launch", "ridge", "trees", "gru"]
READERS = [method for method in METHODS if method != "launch"]
ERROR_ANALYSIS_CELLS = [
    ("W2", "L3", "top"),
    ("W3", "L3", "gyro"),
]


def save_dev_predictions(method, window, level, cell, dev_predictions):
    is_dev = cell["split_code"] == DEV
    np.savez(
        dev_predictions_path(method, window, level),
        prediction=np.asarray(dev_predictions, dtype=np.float32),
        spin_label=cell["spin_label"][is_dev].astype(np.float32),
        row_in_cell=np.flatnonzero(is_dev),
    )


def load_dev_scores(method):
    table = pd.read_csv(dev_scores_path(method))
    if "window" not in table:
        table = pd.concat([table.assign(window=window) for window in WINDOWS])
    return table.set_index(["window", "level"])
