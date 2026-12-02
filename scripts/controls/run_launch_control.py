import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from spinread.inputs.cells import LEVELS, WINDOWS, load_cell
from spinread.inputs.data import DEV, TRAIN
from spinread.metrics import score
from spinread.paths import dev_scores_path
from spinread.readers.features import ridge_choices, ridge_tuned_on_dev
from spinread.readers.outputs import save_dev_predictions

pd.set_option("display.width", 200)


def launch_ridge_on_one_level(level):
    cell = load_cell("W1", level)
    labels = cell["spin_label"].astype(np.float64)
    is_train, is_dev = cell["split_code"] == TRAIN, cell["split_code"] == DEV
    predictions, best_strengths, _ = ridge_tuned_on_dev(
        cell["launch_features"].astype(np.float64), labels, is_train, is_dev
    )
    for window in WINDOWS:
        save_dev_predictions("launch", window, level, cell, predictions)
    return dict(
        level=level,
        **ridge_choices(best_strengths),
        **score(labels[is_dev], predictions),
    )


def main():
    launch = pd.DataFrame(launch_ridge_on_one_level(level) for level in LEVELS)
    launch.to_csv(dev_scores_path("launch"), index=False)
    print("Launch-only ridge, dev:\n", launch.round(3).to_string(index=False))
    print("\nWrote results/dev/launch_dev.csv")


if __name__ == "__main__":
    main()
