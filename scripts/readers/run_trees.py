import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from spinread.inputs.cells import CELLS, load_cell
from spinread.inputs.data import DEV, TRAIN
from spinread.metrics import r_squared, score
from spinread.paths import dev_scores_path, results_path
from spinread.physics import SPIN_COMPONENT_NAMES
from spinread.readers.features import boosted_trees, shown_tuning_rows
from spinread.readers.outputs import save_dev_predictions

TREE_DEPTHS = [4, 8]
LEARNING_RATES = [0.05, 0.2]
MOST_TREES = 400
pd.set_option("display.width", 200)


def trees_on_one_component(train_features, train_labels, dev_features, dev_labels):
    tuning_rows, best = [], None
    for depth in TREE_DEPTHS:
        for learning_rate in LEARNING_RATES:
            model = boosted_trees(depth, learning_rate, MOST_TREES).fit(
                train_features, train_labels
            )
            predictions_per_tree_count = list(model.staged_predict(dev_features))
            r2_per_tree_count = [
                r_squared(dev_labels, predictions)
                for predictions in predictions_per_tree_count
            ]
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
    cell_rows, tuning_rows = [], []
    for window, level in CELLS:
        started_at = time.time()
        cell_row, cell_tuning_rows = trees_on_one_cell(
            window, level, load_cell(window, level)
        )
        cell_rows.append(cell_row)
        tuning_rows += cell_tuning_rows
        print(f"{window}-{level}: {time.time() - started_at:.0f} s", flush=True)
    trees = pd.DataFrame(cell_rows)
    tuning_table = shown_tuning_rows(tuning_rows)
    trees.to_csv(dev_scores_path("trees"), index=False)
    tuning_table.to_csv(results_path("tuning", "trees_tuning_table.csv"), index=False)
    print("\nBoosted trees, dev:\n", trees.round(3).to_string(index=False))
    print("\nTuning grid:\n", tuning_table.round(3).to_string(index=False))
    print(
        "\nWrote results/dev/trees_dev.csv, results/tuning/trees_tuning_table.csv"
        " and cache/prediction_trees_<cell>.npz"
    )


if __name__ == "__main__":
    main()
