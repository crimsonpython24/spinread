import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from spinread.inputs.cells import LEVELS
from spinread.inputs.data import DEV, TRAIN
from spinread.inputs.sequences import frames_of_one_trajectory, load_sequences
from spinread.metrics import r_squared
from spinread.paths import dev_scores_path, results_path
from spinread.physics import (
    DRAG_COEFFICIENT,
    GRAVITY_VECTOR,
    GYRO,
    MAGNUS_COEFFICIENT,
    fit_polynomial_per_axis,
    spin_label,
)
from spinread.readers.outputs import load_dev_scores

FLIGHT_WINDOWS = ["W1", "W2"]
FEWEST_FRAMES = 6
TRAIN_ROWS_FOR_THE_CONSTANT = 5000
RANDOM_SEED = 0
pd.set_option("display.width", 200)


def cross_matrix(vector):
    x, y, z = vector
    return np.array([[0.0, z, -y], [-z, 0.0, x], [y, -x, 0.0]])


def gyro_from_a_cubic_arc(times, positions):
    if len(times) < FEWEST_FRAMES:
        return 0.0
    centre = times.mean()
    coefficients, _ = fit_polynomial_per_axis(times, positions, 3, centre)
    velocity, acceleration, jerk = (
        coefficients[1],
        2 * coefficients[2],
        6 * coefficients[3],
    )
    velocity_at_start = (
        velocity
        + acceleration * (times[0] - centre)
        + jerk / 2 * (times[0] - centre) ** 2
    )
    if np.hypot(velocity_at_start[0], velocity_at_start[1]) < 1e-6:
        return 0.0
    speed = np.linalg.norm(velocity)
    magnus_acceleration = (
        acceleration - GRAVITY_VECTOR + DRAG_COEFFICIENT * speed * velocity
    )
    magnus_jerk = jerk + DRAG_COEFFICIENT * (
        velocity @ acceleration / speed * velocity + speed * acceleration
    )
    spin, *_ = np.linalg.lstsq(
        MAGNUS_COEFFICIENT
        * np.vstack([cross_matrix(velocity), cross_matrix(acceleration)]),
        np.concatenate([magnus_acceleration, magnus_jerk]),
        rcond=None,
    )
    return float(spin_label(spin, velocity_at_start)[GYRO])


def gyro_readings(sequences, window, rows):
    readings = np.empty(len(rows))
    for number, row in enumerate(rows):
        frames = frames_of_one_trajectory(sequences, window, row).astype(np.float64)
        readings[number] = gyro_from_a_cubic_arc(frames[:, 0], frames[:, 1:])
    return readings


def main():
    rows = []
    for level in LEVELS:
        sequences = load_sequences(level)
        gyro_label = sequences["spin_label"][:, GYRO].astype(np.float64)
        dev_rows = np.flatnonzero(sequences["split_code"] == DEV)
        all_train_rows = np.flatnonzero(sequences["split_code"] == TRAIN)
        train_rows = np.random.default_rng(RANDOM_SEED).choice(
            all_train_rows,
            min(TRAIN_ROWS_FOR_THE_CONSTANT, len(all_train_rows)),
            replace=False,
        )
        for window in FLIGHT_WINDOWS:
            dev_reading = gyro_readings(sequences, window, dev_rows)
            train_reading = gyro_readings(sequences, window, train_rows)
            constant = float(
                train_reading
                @ gyro_label[train_rows]
                / max(train_reading @ train_reading, 1e-12)
            )
            rows.append(
                dict(
                    window=window,
                    level=level,
                    r2_gyro_no_learning=r_squared(gyro_label[dev_rows], dev_reading),
                    r2_gyro_fitted_constant=r_squared(
                        gyro_label[dev_rows], constant * dev_reading
                    ),
                    fitted_constant=constant,
                    how_many=len(dev_rows),
                )
            )
            print(f"{window}-{level} done", flush=True)
    table = pd.DataFrame(rows)
    cells = list(zip(table.window, table.level))
    for method in ["ridge", "gru"]:
        if os.path.exists(dev_scores_path(method)):
            scores = load_dev_scores(method)
            table[f"r2_gyro_{method}"] = scores.loc[cells, "r2_gyro"].to_numpy()
    table.to_csv(results_path("dev", "gyro_in_flight.csv"), index=False)
    print("\nGyrospin from a cubic arc, dev:\n", table.round(4).to_string(index=False))
    print("\nWrote results/dev/gyro_in_flight.csv")


if __name__ == "__main__":
    main()
