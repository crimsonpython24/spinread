import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from spinread.inputs.cells import SPIN_TIMES_K_COLUMNS, TOO_FEW_FRAMES_COLUMN
from spinread.metrics import r_squared
from spinread.physics import SPIN_COMPONENT_NAMES

REGULARIZATION_STRENGTHS = np.logspace(-3, 5, 17)
LAMBDA_COLUMNS = [f"lambda_{name}" for name in SPIN_COMPONENT_NAMES]
TREE_SEED = 0
TUNING_TABLE_ROWS = [
    ("W1-L1", "top"),
    ("W2-L3", "top"),
    ("W2-L3", "side"),
    ("W3-L2", "gyro"),
]


def shown_tuning_rows(tuning_rows):
    return (
        pd.DataFrame(tuning_rows)
        .set_index(["cell", "component"])
        .loc[TUNING_TABLE_ROWS]
        .reset_index()
    )


def baseline_predictions(cell, is_train, is_scored):
    spin_times_k = cell["features"][:, SPIN_TIMES_K_COLUMNS].astype(np.float64)
    labels_in_rad_per_s = cell["spin_label"].astype(np.float64) * 2 * np.pi
    fitted_on = is_train & (cell["features"][:, TOO_FEW_FRAMES_COLUMN] == 0)
    one_over_k = float(
        np.sum(spin_times_k[fitted_on] * labels_in_rad_per_s[fitted_on])
        / np.sum(spin_times_k[fitted_on] ** 2)
    )
    return one_over_k * spin_times_k[is_scored] / (2 * np.pi), one_over_k


def standardized(features, is_train, is_scored):
    scaler = StandardScaler().fit(features[is_train])
    return scaler.transform(features[is_train]), scaler.transform(features[is_scored])


def ridge_tuned_on_dev(features, labels, is_train, is_dev):
    train_features, dev_features = standardized(features, is_train, is_dev)
    components = range(len(SPIN_COMPONENT_NAMES))
    predictions_per_lambda = [
        Ridge(alpha=strength)
        .fit(train_features, labels[is_train])
        .predict(dev_features)
        for strength in REGULARIZATION_STRENGTHS
    ]
    r2_per_lambda = np.array(
        [
            [r_squared(labels[is_dev, c], predictions[:, c]) for c in components]
            for predictions in predictions_per_lambda
        ]
    )
    best = r2_per_lambda.argmax(axis=0)
    predictions = np.column_stack(
        [predictions_per_lambda[best[c]][:, c] for c in components]
    )
    return predictions, REGULARIZATION_STRENGTHS[best], r2_per_lambda


def ridge_choices(best_strengths):
    return dict(zip(LAMBDA_COLUMNS, map(float, best_strengths)))


def ridge_predictions(features, labels, is_train, is_scored, choices):
    train_features, scored_features = standardized(features, is_train, is_scored)
    return np.column_stack(
        [
            Ridge(alpha=choices[column])
            .fit(train_features, labels[is_train, c])
            .predict(scored_features)
            for c, column in enumerate(LAMBDA_COLUMNS)
        ]
    )


def boosted_trees(depth, learning_rate, how_many_trees):
    return HistGradientBoostingRegressor(
        max_depth=depth,
        learning_rate=learning_rate,
        max_iter=how_many_trees,
        early_stopping=False,
        random_state=TREE_SEED,
    )


def trees_predictions(features, labels, is_train, is_scored, choices):
    return np.column_stack(
        [
            boosted_trees(
                int(choices[f"depth_{name}"]),
                float(choices[f"learning_rate_{name}"]),
                int(choices[f"trees_{name}"]),
            )
            .fit(features[is_train], labels[is_train, c])
            .predict(features[is_scored])
            for c, name in enumerate(SPIN_COMPONENT_NAMES)
        ]
    )
