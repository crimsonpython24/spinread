import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from spinread.inputs.cells import CELLS, TOO_FEW_FRAMES_COLUMN, load_cell
from spinread.inputs.data import DEV, TRAIN
from spinread.metrics import score
from spinread.paths import dev_scores_path, results_path
from spinread.physics import SPIN_COMPONENT_NAMES
from spinread.readers.features import (
    REGULARIZATION_STRENGTHS,
    baseline_predictions,
    ridge_choices,
    ridge_tuned_on_dev,
    shown_tuning_rows,
)
from spinread.readers.outputs import save_dev_predictions

LAMBDA_TABLE_STRENGTHS = [1e-3, 1.0, 1e3, 1e5]
LAMBDA_TABLE_GRID_ROWS = [
    int(np.argmin(np.abs(np.log10(REGULARIZATION_STRENGTHS / strength))))
    for strength in LAMBDA_TABLE_STRENGTHS
]
pd.set_option("display.width", 200)


def baseline_on_one_cell(window, level, cell):
    is_train, is_dev = cell["split_code"] == TRAIN, cell["split_code"] == DEV
    predictions, one_over_k = baseline_predictions(cell, is_train, is_dev)
    save_dev_predictions("baseline", window, level, cell, predictions)
    too_few_frames = cell["features"][:, TOO_FEW_FRAMES_COLUMN] != 0
    return dict(
        window=window,
        level=level,
        k=1 / one_over_k,
        too_few_frames_dev=int((is_dev & too_few_frames).sum()),
        **score(cell["spin_label"][is_dev].astype(np.float64), predictions),
    )


def ridge_on_one_cell(window, level, cell):
    features = cell["features"].astype(np.float64)
    labels = cell["spin_label"].astype(np.float64)
    is_train, is_dev = cell["split_code"] == TRAIN, cell["split_code"] == DEV
    predictions, best_strengths, r2_per_lambda = ridge_tuned_on_dev(
        features, labels, is_train, is_dev
    )
    save_dev_predictions("ridge", window, level, cell, predictions)
    cell_row = dict(
        window=window,
        level=level,
        **ridge_choices(best_strengths),
        **score(labels[is_dev], predictions),
    )
    lambda_rows = [
        dict(cell=f"{window}-{level}", component=name)
        | {
            f"r2_at_{strength:g}": r2_per_lambda[row, c]
            for strength, row in zip(LAMBDA_TABLE_STRENGTHS, LAMBDA_TABLE_GRID_ROWS)
        }
        | dict(
            best_lambda=float(best_strengths[c]), r2_at_best=r2_per_lambda[:, c].max()
        )
        for c, name in enumerate(SPIN_COMPONENT_NAMES)
    ]
    return cell_row, lambda_rows


def main():
    baseline_rows, ridge_rows, lambda_rows = [], [], []
    for window, level in CELLS:
        cell = load_cell(window, level)
        baseline_rows.append(baseline_on_one_cell(window, level, cell))
        ridge_row, cell_lambda_rows = ridge_on_one_cell(window, level, cell)
        ridge_rows.append(ridge_row)
        lambda_rows += cell_lambda_rows
    baseline, ridge = pd.DataFrame(baseline_rows), pd.DataFrame(ridge_rows)
    lambda_table = shown_tuning_rows(lambda_rows)
    baseline.to_csv(dev_scores_path("baseline"), index=False)
    ridge.to_csv(dev_scores_path("ridge"), index=False)
    lambda_table.to_csv(results_path("tuning", "ridge_lambda_table.csv"), index=False)

    print("Baseline, dev:\n", baseline.round(3).to_string(index=False))
    print("\nRidge, dev:\n", ridge.round(3).to_string(index=False))
    print("\nLambda grid:\n", lambda_table.round(3).to_string(index=False))
    print(
        "\nWrote results/dev/baseline_dev.csv, results/dev/ridge_dev.csv,"
        " results/tuning/ridge_lambda_table.csv and cache/prediction_<method>_<cell>.npz"
    )


if __name__ == "__main__":
    main()
