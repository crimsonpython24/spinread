import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from spinread.paths import CACHE_DIR, cache_path, load_arrays
from spinread.physics import spin_label

SHOT_TYPES = [
    "intermediate",
    "first_good",
    "first_short",
    "first_long",
    "final_win",
    "final_lose",
]
DIRECTIONS_OF_PLAY = ["left_to_right", "right_to_left"]
FOLDERS = [
    (shot_type, direction)
    for shot_type in SHOT_TYPES
    for direction in DIRECTIONS_OF_PLAY
]
TRAIN, DEV, TEST, DROPPED = 0, 1, 2, -1
SPLIT_NAMES = {TRAIN: "train", DEV: "dev", TEST: "test"}


def packed_path(shot_type, direction):
    return cache_path(f"synthetic_{shot_type}_{direction}.npz")


def load_packed_folder(shot_type, direction):
    return load_arrays(packed_path(shot_type, direction))


def packed_folder_names():
    names = [name for name in FOLDERS if os.path.exists(packed_path(*name))]
    names.sort(key=lambda name: packed_path(*name))
    if not names:
        raise SystemExit(
            f"No {CACHE_DIR}/synthetic_*.npz: run scripts/data/prepare_data.py first."
        )
    return names


def get_one_trajectory(folder, trajectory_number):
    first_sample, one_past_last_sample = (
        folder["trajectory_boundaries"][trajectory_number],
        folder["trajectory_boundaries"][trajectory_number + 1],
    )
    how_many_bounces = folder["how_many_bounces"][trajectory_number]
    return dict(
        sample_times=folder["sample_times"][first_sample:one_past_last_sample],
        positions=folder["positions"][first_sample:one_past_last_sample],
        launch_velocity=folder["launch_velocity"][trajectory_number],
        launch_spin=folder["launch_spin"][trajectory_number],
        bounce_times=folder["bounce_times"][trajectory_number][:how_many_bounces],
        trajectory_id=int(folder["trajectory_id"][trajectory_number]),
    )


def usable_trajectories(shot_type, direction):
    folder = load_packed_folder(shot_type, direction)
    usable_numbers = np.flatnonzero(folder["split_code"] != DROPPED)
    per_trajectory = dict(
        spin_label=np.array(
            [
                spin_label(spin, velocity)
                for spin, velocity in zip(
                    folder["launch_spin"][usable_numbers],
                    folder["launch_velocity"][usable_numbers],
                )
            ]
        ),
        split_code=folder["split_code"][usable_numbers],
        shot_type=np.full(len(usable_numbers), shot_type),
        direction_of_play=np.full(len(usable_numbers), direction),
        trajectory_id=folder["trajectory_id"][usable_numbers],
    )
    return folder, usable_numbers, per_trajectory


def in_every_folder(build_one_folder, level):
    with ProcessPoolExecutor() as workers:
        return list(
            workers.map(
                partial(build_one_folder, level=level), *zip(*packed_folder_names())
            )
        )


def merge_folders(per_folder, skip=()):
    return {
        name: np.concatenate([result[name] for result in per_folder])
        for name in per_folder[0]
        if name not in skip
    }
