import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spinread.cells import LEVELS, WINDOWS, load_cell, save_dev_predictions
from spinread.data import DEV, TRAIN
from spinread.metrics import r_squared, score
from spinread.physics import SPIN_COMPONENT_NAMES

# The launch-only control. The simulator keeps only shots that land as intended, so where
# and how fast a ball starts may predict its spin without any reading of the flight's
# curvature. This ridge sees the nine launch features only (first position, start
# velocity); whatever R^2 it reaches is a shortcut, not spin reading, and is the floor the
# other readers have to beat
REGULARIZATION_STRENGTHS = np.logspace(-3, 5, 17)  # the grid of run_models.py
pd.set_option("display.width", 200)


def launch_ridge_on_one_level(level, cell):
    features = cell["launch_features"].astype(np.float64)
    labels = cell["spin_label"].astype(np.float64)
    is_train, is_dev = cell["split_code"] == TRAIN, cell["split_code"] == DEV
    scaler = StandardScaler().fit(features[is_train])
    train_features, dev_features = (
        scaler.transform(features[is_train]),
        scaler.transform(features[is_dev]),
    )
    dev_predictions = np.stack(
        [
            Ridge(alpha=strength)
            .fit(train_features, labels[is_train])
            .predict(dev_features)
            for strength in REGULARIZATION_STRENGTHS
        ]
    )  # lambda x dev row x component
    r2_per_lambda = np.array(
        [
            [
                r_squared(labels[is_dev, c], prediction[:, c])
                for c in range(len(SPIN_COMPONENT_NAMES))
            ]
            for prediction in dev_predictions
        ]
    )
    best = r2_per_lambda.argmax(axis=0)  # lambda is chosen on dev per component
    predictions = np.column_stack(
        [dev_predictions[best[c], :, c] for c in range(len(SPIN_COMPONENT_NAMES))]
    )
    for window in WINDOWS:  # the same predictions stand for every window of the level
        save_dev_predictions("launch", window, level, cell, predictions)
    return dict(
        level=level,
        **{
            f"lambda_{name}": float(REGULARIZATION_STRENGTHS[best[c]])
            for c, name in enumerate(SPIN_COMPONENT_NAMES)
        },
        **score(labels[is_dev], predictions),
    )


def main():
    os.makedirs("results", exist_ok=True)
    # the launch features are the same in every window, so one model per level
    launch = pd.DataFrame(
        launch_ridge_on_one_level(level, load_cell("W1", level)) for level in LEVELS
    )
    launch.to_csv("results/launch_dev.csv", index=False)
    print("Launch-only ridge, dev:\n", launch.round(3).to_string(index=False))

    # how much of the full ridge's R^2 the launch alone already reaches
    if os.path.exists("results/ridge_dev.csv"):
        ridge = pd.read_csv("results/ridge_dev.csv")
        side_by_side = ridge[["window", "level"]].copy()
        launch_by_level = launch.set_index("level")
        for name in SPIN_COMPONENT_NAMES:
            side_by_side[f"r2_{name}_launch"] = launch_by_level.loc[
                ridge.level, f"r2_{name}"
            ].to_numpy()
            side_by_side[f"r2_{name}_ridge"] = ridge[f"r2_{name}"]
        side_by_side.to_csv("results/launch_against_ridge.csv", index=False)
        print(
            "\nLaunch-only against the full ridge, dev R^2:\n",
            side_by_side.round(3).to_string(index=False),
        )
    print("\nWrote results/launch_dev.csv and results/launch_against_ridge.csv")


if __name__ == "__main__":
    main()
