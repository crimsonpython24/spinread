import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from spinread.inputs.cells import LEVELS, frames_of_packed_trajectory
from spinread.inputs.data import (
    get_one_trajectory,
    in_every_folder,
    merge_folders,
    usable_trajectories,
)
from spinread.inputs.sequences import sequence_path


def frames_of_one_folder(shot_type, direction, level):
    folder, usable_numbers, per_trajectory = usable_trajectories(shot_type, direction)
    frames, counts = [], []
    for number in usable_numbers:
        seen = frames_of_packed_trajectory(
            shot_type, direction, get_one_trajectory(folder, number), level
        )
        in_w1, in_w2 = seen["in_w1"], seen["in_w2"]
        kept = in_w2 | seen["after_contact"]
        frames.append(
            np.column_stack(
                [seen["reported_times"][kept], seen["frame_positions"][kept]]
            )
        )
        counts.append([in_w1.sum(), in_w2.sum(), kept.sum()])
    per_trajectory["spin_label"] = per_trajectory["spin_label"].astype(np.float32)
    return dict(
        frames=np.concatenate(frames).astype(np.float32),
        frame_counts=np.array(counts, dtype=np.int64),
        **per_trajectory,
    )


def main():
    for level in LEVELS:
        started_at = time.time()
        merged = merge_folders(in_every_folder(frames_of_one_folder, level))
        merged["first_frame"] = np.concatenate(
            [[0], np.cumsum(merged["frame_counts"][:, 2])]
        )
        np.savez(sequence_path(level), **merged)
        print(
            f"{level}: {len(merged['spin_label'])} trajectories, {len(merged['frames'])} frames,"
            f" longest {merged['frame_counts'][:, 2].max()}, in {time.time() - started_at:.0f} s"
        )
    print("Wrote cache/sequences_<level>.npz")


if __name__ == "__main__":
    main()
