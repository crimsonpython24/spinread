import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from spinread.inputs.cells import load_cell
from spinread.inputs.data import TRAIN
from spinread.inputs.spindoe import flight_of_one_track, load_spindoe
from spinread.metrics import R2_COLUMNS, score
from spinread.paths import results_path
from spinread.readers.features import baseline_predictions, ridge_predictions
from spinread.readers.outputs import load_dev_scores

WINDOW, LEVEL = "W2", "L2"
HOW_MANY_RESAMPLES, BOOTSTRAP_SEED = 2000, 0
pd.set_option("display.width", 250)


def score_with_intervals(labels, predictions):
    scores = score(labels, predictions)
    draws = np.random.default_rng(BOOTSTRAP_SEED)
    resampled = pd.DataFrame(
        score(labels[chosen], predictions[chosen])
        for chosen in draws.integers(0, len(labels), (HOW_MANY_RESAMPLES, len(labels)))
    )
    for column in resampled.columns:
        scores[f"{column}_lo"], scores[f"{column}_hi"] = np.percentile(
            resampled[column], [2.5, 97.5]
        )
    return scores


def main():
    tracks, spins = load_spindoe()
    features, labels, is_scored = map(
        np.array,
        zip(
            *[
                flight_of_one_track(track, spins[track_number])
                for track_number, track in tracks.items()
            ]
        ),
    )
    print(f"SpinDOE: {len(tracks)} tracks, {int(is_scored.sum())} scored")

    cell = load_cell(WINDOW, LEVEL)
    simulated = cell["split_code"] == TRAIN
    both = dict(
        features=np.vstack([cell["features"][simulated], features[is_scored]]),
        spin_label=np.vstack([cell["spin_label"][simulated], labels[is_scored]]),
    )
    is_train = np.arange(len(both["features"])) < simulated.sum()
    predictions = dict(
        baseline=baseline_predictions(both, is_train, ~is_train)[0],
        ridge=ridge_predictions(
            both["features"].astype(np.float64),
            both["spin_label"].astype(np.float64),
            is_train,
            ~is_train,
            load_dev_scores("ridge").loc[(WINDOW, LEVEL)],
        ),
    )
    scores = pd.DataFrame(
        dict(method=method) | score_with_intervals(labels[is_scored], prediction)
        for method, prediction in predictions.items()
    )
    scores.to_csv(results_path("spindoe", "spindoe_scores.csv"), index=False)

    shown = scores[["method", "how_many"]].copy()
    for column in R2_COLUMNS + ["sign_top"]:
        shown[column] = [
            f"{value:.2f} [{lo:.2f}, {hi:.2f}]"
            for value, lo, hi in zip(
                scores[column], scores[f"{column}_lo"], scores[f"{column}_hi"]
            )
        ]
    print("\nSpinDOE scores with 95% bootstrap intervals:")
    print(shown.to_string(index=False))
    print("\nWrote results/spindoe/spindoe_scores.csv")


if __name__ == "__main__":
    main()
