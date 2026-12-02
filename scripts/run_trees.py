import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spinread.cells import LEVELS, WINDOWS, load_cell, save_dev_predictions
from spinread.data import DEV, TRAIN
from spinread.metrics import r_squared, score
from spinread.physics import SPIN_COMPONENT_NAMES

# Gradient-boosted regression trees on the same features as ridge (21 in W1 and W2, 35 in
# W3), one model per cell and component. Trees can combine features, which ridge cannot:
# the sideways kick that carries gyrospin depends on the impact speed, and the Magnus
# feature is only trustworthy when the window has enough frames.
# Tuned on dev: the tree depth, the learning rate and the number of trees.
TREE_DEPTHS = [4, 8]
LEARNING_RATES = [0.05, 0.2]
MOST_TREES = 400  # every count from 1 to this is scored on dev, the best one is kept
TUNING_TABLE_ROWS = [  # (cell, component), the rows of the ridge lambda table
    ("W1-L1", "top"),
    ("W2-L3", "top"),
    ("W2-L3", "side"),
    ("W3-L2", "gyro"),
]
RANDOM_SEED = 0
pd.set_option("display.width", 200)


def trees_on_one_component(train_features, train_labels, dev_features, dev_labels):
    # every (depth, learning rate) is fitted once with the most trees; the dev R^2 after
    # each added tree then gives the best number of trees for that setting
    tuning_rows, best = [], None
    for depth in TREE_DEPTHS:
        for learning_rate in LEARNING_RATES:
            model = HistGradientBoostingRegressor(
                max_depth=depth,
                learning_rate=learning_rate,
                max_iter=MOST_TREES,
                early_stopping=False,
                random_state=RANDOM_SEED,
            ).fit(train_features, train_labels)
            r2_per_tree_count, predictions_per_tree_count = [], []
            for predictions in model.staged_predict(dev_features):
                r2_per_tree_count.append(r_squared(dev_labels, predictions))
                predictions_per_tree_count.append(predictions)
            best_count = int(np.argmax(r2_per_tree_count))
            tuning_rows.append(
                dict(
                    depth=depth,
                    learning_rate=learning_rate,
                    trees=best_count + 1,
                    r2=r2_per_tree_count[best_count],
                    r2_with_most_trees=r2_per_tree_count[-1],
                )
            )
            if best is None or r2_per_tree_count[best_count] > best["r2"]:
                best = dict(
                    tuning_rows[-1],
                    predictions=predictions_per_tree_count[best_count],
                )
    return best, tuning_rows


def trees_on_one_cell(window, level, cell):
    features = cell["features"].astype(np.float64)
    labels = cell["spin_label"].astype(np.float64)
    is_train, is_dev = cell["split_code"] == TRAIN, cell["split_code"] == DEV
    cell_row, tuning_rows, predictions = dict(window=window, level=level), [], []
    for c, name in enumerate(SPIN_COMPONENT_NAMES):
        best, component_tuning_rows = trees_on_one_component(
            features[is_train], labels[is_train, c], features[is_dev], labels[is_dev, c]
        )
        cell_row |= {
            f"depth_{name}": best["depth"],
            f"learning_rate_{name}": best["learning_rate"],
            f"trees_{name}": best["trees"],
        }
        predictions.append(best["predictions"])
        tuning_rows += [
            dict(cell=f"{window}-{level}", component=name) | row
            for row in component_tuning_rows
        ]
    predictions = np.column_stack(predictions)
    save_dev_predictions("trees", window, level, cell, predictions)
    return cell_row | score(labels[is_dev], predictions), tuning_rows


def main():
    os.makedirs("results", exist_ok=True)
    cell_rows, tuning_rows = [], []
    for window in WINDOWS:
        for level in LEVELS:
            started_at = time.time()
            cell_row, cell_tuning_rows = trees_on_one_cell(
                window, level, load_cell(window, level)
            )
            cell_rows.append(cell_row)
            tuning_rows += cell_tuning_rows
            print(f"{window}-{level}: {time.time() - started_at:.0f} s", flush=True)
    trees, tuning = pd.DataFrame(cell_rows), pd.DataFrame(tuning_rows)
    trees.to_csv("results/trees_dev.csv", index=False)
    tuning_table = (
        tuning.set_index(["cell", "component"]).loc[TUNING_TABLE_ROWS].reset_index()
    )
    tuning_table.to_csv("results/trees_tuning_table.csv", index=False)
    print("\nBoosted trees, dev:\n", trees.round(3).to_string(index=False))
    print("\nTuning grid:\n", tuning_table.round(3).to_string(index=False))

    if os.path.exists("results/ridge_dev.csv"):
        ridge = pd.read_csv("results/ridge_dev.csv")
        side_by_side = trees[["window", "level"]].copy()
        for name in SPIN_COMPONENT_NAMES:
            side_by_side[f"r2_{name}_ridge"] = ridge[f"r2_{name}"]
            side_by_side[f"r2_{name}_trees"] = trees[f"r2_{name}"]
        side_by_side.to_csv("results/trees_against_ridge.csv", index=False)
        print(
            "\nTrees against ridge, dev R^2:\n",
            side_by_side.round(3).to_string(index=False),
        )
    print(
        "\nWrote results/trees_dev.csv, trees_tuning_table.csv, trees_against_ridge.csv"
        " and cache/prediction_trees_<cell>.npz"
    )


if __name__ == "__main__":
    main()
