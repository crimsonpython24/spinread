import numpy as np

from spinread.inputs.cells import WINDOWS
from spinread.paths import cache_path, load_arrays
from spinread.physics import CONTACT_HEIGHT

INPUT_NAMES = [
    "time_step",
    "x",
    "y",
    "z",
    "velocity_x",
    "velocity_y",
    "velocity_z",
    "after_bounce",
]
VELOCITY_UNIT = 10.0
TIME_STEP_UNIT = 0.01
MOST_FRAMES = 150


def sequence_path(level):
    return cache_path(f"sequences_{level}.npz")


def load_sequences(level):
    return load_arrays(sequence_path(level))


def frame_counts(sequences, window, rows):
    return sequences["frame_counts"][rows, WINDOWS.index(window)]


def frames_of_one_trajectory(sequences, window, row):
    first_frame = sequences["first_frame"][row]
    return sequences["frames"][
        first_frame : first_frame + frame_counts(sequences, window, row)
    ]


def check_same_trajectories(cell, sequences):
    if not np.array_equal(cell["trajectory_id"], sequences["trajectory_id"]):
        raise SystemExit(
            "cells and sequences differ: rerun scripts/data/build_sequences.py"
        )


def padded_batch(sequences, window, rows):
    all_lengths = frame_counts(sequences, window, rows)
    flight_lengths = np.minimum(all_lengths, frame_counts(sequences, "W2", rows))
    stride = np.maximum(-(-all_lengths // MOST_FRAMES), 1)
    lengths = -(-all_lengths // stride)
    longest = max(int(lengths.max()), 1)
    step = np.arange(longest)[None, :] * stride[:, None]
    is_frame = step < all_lengths[:, None]
    first_frame = sequences["first_frame"][rows]
    last_stored = len(sequences["frames"]) - 1
    frames = sequences["frames"][np.minimum(first_frame[:, None] + step, last_stored)]
    times, positions = frames[:, :, 0], frames[:, :, 1:]

    first = positions[:, 0]
    last_of_flight = sequences["frames"][
        np.minimum(first_frame + np.maximum(flight_lengths - 1, 0), last_stored), 1:
    ]
    heading = last_of_flight[:, :2] - first[:, :2]
    distance = np.linalg.norm(heading, axis=1, keepdims=True)
    heading = np.where(
        distance > 1e-6, heading / np.maximum(distance, 1e-6), [1.0, 0.0]
    )
    horizontal = positions[:, :, :2] - first[:, None, :2]

    batch = np.zeros((len(rows), longest, len(INPUT_NAMES)), dtype=np.float32)
    time_steps = np.diff(times, axis=1)
    batch[:, 1:, 0] = time_steps / TIME_STEP_UNIT
    batch[:, :, 1] = (
        horizontal[:, :, 0] * heading[:, None, 0]
        + horizontal[:, :, 1] * heading[:, None, 1]
    )
    batch[:, :, 2] = (
        horizontal[:, :, 1] * heading[:, None, 0]
        - horizontal[:, :, 0] * heading[:, None, 1]
    )
    batch[:, :, 3] = positions[:, :, 2] - CONTACT_HEIGHT
    batch[:, 1:, 4:7] = (
        np.diff(batch[:, :, 1:4], axis=1)
        / np.maximum(time_steps, 1e-4)[:, :, None]
        / VELOCITY_UNIT
    )
    batch[:, :, 7] = step >= flight_lengths[:, None]
    batch *= is_frame[:, :, None]
    return batch, np.maximum(lengths, 1)
