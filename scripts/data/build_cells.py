import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from spinread.inputs.cells import (
    FEATURE_NAMES_PER_WINDOW,
    FLIGHT_COLUMNS,
    LAUNCH_FEATURE_NAMES,
    LEVELS,
    TOO_FEW_FRAMES_COLUMN,
    WINDOWS,
    cell_path,
    features_of_frames,
    frames_of_packed_trajectory,
)
from spinread.inputs.data import (
    get_one_trajectory,
    in_every_folder,
    merge_folders,
    usable_trajectories,
)


def features_of_one_folder(shot_type, direction, level):
    folder, usable_numbers, per_trajectory = usable_trajectories(shot_type, direction)
    features, launch_features = {window: [] for window in WINDOWS}, []
    for number in usable_numbers:
        per_window, launch = features_of_frames(
            frames_of_packed_trajectory(
                shot_type, direction, get_one_trajectory(folder, number), level
            )
        )
        for window in WINDOWS:
            features[window].append(per_window[window])
        launch_features.append(launch)
    return dict(
        features={window: np.array(rows) for window, rows in features.items()},
        launch_features=np.array(launch_features),
        **per_trajectory,
        trajectory_number=usable_numbers,
        launch_speed=np.linalg.norm(folder["launch_velocity"][usable_numbers], axis=1),
        spin_magnitude=np.linalg.norm(folder["launch_spin"][usable_numbers], axis=1)
        / (2 * np.pi),
    )


def write_cells(level, per_folder):
    per_trajectory = merge_folders(per_folder, skip=["features"])
    per_trajectory["launch_features"] = per_trajectory["launch_features"].astype(
        np.float32
    )
    for window in WINDOWS:
        flight = np.concatenate([result["features"][window] for result in per_folder])
        np.savez(
            cell_path(window, level),
            features=flight.astype(np.float32),
            window_duration=flight[:, FLIGHT_COLUMNS["window_duration"]].astype(
                np.float32
            ),
            feature_names=np.array(FEATURE_NAMES_PER_WINDOW[window]),
            launch_feature_names=np.array(LAUNCH_FEATURE_NAMES),
            **per_trajectory,
        )
        print(
            f"  {window}-{level}: {len(flight)} trajectories, "
            f"{int(flight[:, TOO_FEW_FRAMES_COLUMN].sum())} with too few frames"
        )


def main():
    for level in LEVELS:
        started_at = time.time()
        per_folder = in_every_folder(features_of_one_folder, level)
        print(f"{level}: features built in {time.time() - started_at:.0f} s")
        write_cells(level, per_folder)
    print("Wrote cache/cell_<window>_<level>.npz")


if __name__ == "__main__":
    main()
