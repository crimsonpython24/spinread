import os

import numpy as np

from spinread.cells import CONTACT_HEIGHT, WINDOWS

# what the GRU reads per frame: the time since the previous frame, the position, the
# displacement since the previous frame divided by that time (a two-frame velocity, so
# the network does not have to subtract nearly equal positions itself), and a flag that
# is 1 for the frames after the table contact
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
VELOCITY_UNIT = 10.0  # m/s: velocities are given in units of 10 m/s
TIME_STEP_UNIT = 0.01  # s: time steps are given in units of 10 ms
# a window with more frames than this is thinned to every 2nd, 3rd, ... frame before the
# GRU reads it (only long flights at 500 and 145 Hz); the time step says how far apart
# the kept frames are
MOST_FRAMES = 150


def sequence_path(level, cache_dir="cache"):
    return os.path.join(cache_dir, f"sequences_{level}.npz")


def load_sequences(level, cache_dir="cache"):
    sequence_file = np.load(sequence_path(level, cache_dir))
    return {name: sequence_file[name] for name in sequence_file.files}


def padded_batch(sequences, window, rows):
    # the frames of one window for the given trajectories, as one array of
    # rows x longest sequence x len(INPUT_NAMES), zero-padded, plus the true lengths.
    # x is along the horizontal direction of flight (from the first to the last flight
    # frame of the window), y is horizontal across it, both counted from the first frame;
    # z is the height above the height at which the ball touches the table
    column = WINDOWS.index(window)
    all_lengths = sequences["frame_counts"][rows, column]
    flight_lengths = sequences["frame_counts"][rows, min(column, 1)]
    stride = np.maximum(-(-all_lengths // MOST_FRAMES), 1)  # keep every stride-th frame
    lengths = -(-all_lengths // stride)
    longest = max(int(lengths.max()), 1)
    step = np.arange(longest)[None, :] * stride[:, None]  # frame number in the window
    is_frame = step < all_lengths[:, None]
    first_frame = sequences["first_frame"][rows]
    last_stored = len(sequences["frames"]) - 1
    frames = sequences["frames"][np.minimum(first_frame[:, None] + step, last_stored)]
    times, positions = frames[:, :, 0], frames[:, :, 1:]  # rows x longest (x 3)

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
