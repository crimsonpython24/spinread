import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from spinread.inputs.cells import CELLS, LEVELS, WINDOWS, load_cell
from spinread.inputs.data import TEST, TRAIN
from spinread.inputs.sequences import check_same_trajectories, load_sequences
from spinread.metrics import R2_COLUMNS, minimum_readable_windows, score
from spinread.paths import results_path, test_predictions_path
from spinread.readers.features import (
    baseline_predictions,
    ridge_predictions,
    trees_predictions,
)
from spinread.readers.gru import load_best_model, predict
from spinread.readers.outputs import METHODS, READERS, load_dev_scores

pd.set_option("display.width", 200)


def horizon(scores):
    best = scores[scores.method.isin(READERS)].groupby(["window", "level"])[R2_COLUMNS]
    return pd.DataFrame(minimum_readable_windows(best.max(), WINDOWS, LEVELS))


def main():
    dev_scores = {method: load_dev_scores(method) for method in METHODS}
    gru = load_best_model()
    sequences_per_level = {level: load_sequences(level) for level in LEVELS}
    rows = []
    for window, level in CELLS:
        cell, sequences = load_cell(window, level), sequences_per_level[level]
        check_same_trajectories(cell, sequences)
        is_train, is_test = cell["split_code"] == TRAIN, cell["split_code"] == TEST
        features = cell["features"].astype(np.float64)
        labels = cell["spin_label"].astype(np.float64)
        splits = (labels, is_train, is_test)
        choices = {
            method: scores.loc[(window, level)] for method, scores in dev_scores.items()
        }
        predictions = dict(
            baseline=baseline_predictions(cell, is_train, is_test)[0],
            launch=ridge_predictions(
                cell["launch_features"].astype(np.float64), *splits, choices["launch"]
            ),
            ridge=ridge_predictions(features, *splits, choices["ridge"]),
            trees=trees_predictions(features, *splits, choices["trees"]),
            gru=predict(gru, sequences, window, np.flatnonzero(is_test)),
        )
        np.savez(
            test_predictions_path(window, level),
            spin_label=labels[is_test].astype(np.float32),
            row_in_cell=np.flatnonzero(is_test),
            **{
                method: prediction.astype(np.float32)
                for method, prediction in predictions.items()
            },
        )
        rows += [
            dict(method=method, window=window, level=level)
            | score(labels[is_test], predictions[method])
            for method in METHODS
        ]
        print(f"{window}-{level} done", flush=True)
    test = pd.DataFrame(rows)
    dev = pd.concat(
        scores.reset_index().assign(method=method)
        for method, scores in dev_scores.items()
    )[list(test.columns)]
    horizons = pd.concat(
        [horizon(dev).assign(split="dev"), horizon(test).assign(split="test")]
    )
    test.to_csv(results_path("test", "test_scores.csv"), index=False)
    horizons.to_csv(results_path("test", "reading_horizon.csv"), index=False)

    side_by_side = test.pivot(
        index=["window", "level"], columns="method", values=R2_COLUMNS
    ).loc[CELLS, [(column, method) for column in R2_COLUMNS for method in METHODS]]
    side_by_side.columns = [
        f"{column}_{method}" for column, method in side_by_side.columns
    ]
    by_cell = ["method", "window", "level"]
    gap = (
        test.set_index(by_cell)[R2_COLUMNS] - dev.set_index(by_cell)[R2_COLUMNS]
    ).abs()
    print("\nTest scores:\n", test.round(3).to_string(index=False))
    print("\nTest R^2, every cell:\n", side_by_side.round(3).to_string())
    print(
        "\nLargest |test - dev| R^2 per method:\n",
        gap.groupby("method").max().round(3).to_string(),
    )
    print("\nMinimum readable window:\n", horizons.to_string(index=False))
    print(
        "\nWrote results/test/test_scores.csv, results/test/reading_horizon.csv"
        " and cache/test_predictions_<cell>.npz"
    )


if __name__ == "__main__":
    main()
