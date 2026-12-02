import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spinread.cells import LEVELS, features_of_one_trajectory, seed_for
from spinread.data import DROPPED, get_one_trajectory, load_packed_folders, packed_path
from spinread.physics import spin_label
from spinread.sequences import sequence_path

# The raw frames the GRU reads: for every trajectory and sensing level, the frames the
# sensor records (time and 3D position), the same frames build_cells.py fits its arcs to
# (same seed, same draws). Per trajectory they are stored as the flight frames (W2)
# followed by the frames in the 50 ms after the contact, so each window is a prefix:
# W1 = the first frames_in_w1, W2 = the first frames_in_w2, W3 = all of them


def frames_of_one_folder(shot_type, direction, level):
    packed_file = np.load(packed_path(shot_type, direction))
    folder = {name: packed_file[name] for name in packed_file.files}
    usable_numbers = np.flatnonzero(folder["split_code"] != DROPPED)
    frames, counts, labels = [], [], []
    for number in usable_numbers:
        trajectory = get_one_trajectory(folder, number)
        _, details = features_of_one_trajectory(
            trajectory["sample_times"],
            trajectory["positions"],
            trajectory["bounce_times"],
            level,
            np.random.default_rng(
                seed_for(level, shot_type, direction, trajectory["trajectory_id"])
            ),
            want_details=True,
        )
        in_w1, in_w2, after_contact = (
            details["in_w1"],
            details["in_w2"],
            details["after_contact"],
        )
        kept = in_w2 | after_contact
        frames.append(
            np.column_stack(
                [details["reported_times"][kept], details["frame_positions"][kept]]
            )
        )
        counts.append([in_w1.sum(), in_w2.sum(), kept.sum()])
        labels.append(
            spin_label(trajectory["launch_spin"], trajectory["launch_velocity"])
        )
    return dict(
        frames=np.concatenate(frames).astype(np.float32),
        frame_counts=np.array(counts, dtype=np.int64),
        spin_label=np.array(labels, dtype=np.float32),
        split_code=folder["split_code"][usable_numbers],
        shot_type=np.full(len(usable_numbers), shot_type),
        direction_of_play=np.full(len(usable_numbers), direction),
        trajectory_id=folder["trajectory_id"][usable_numbers],
    )


def main():
    folders = list(load_packed_folders())
    for level in LEVELS:
        started_at = time.time()
        with ProcessPoolExecutor() as workers:
            per_folder = list(
                workers.map(
                    frames_of_one_folder,
                    *zip(*[(shot, direction, level) for shot, direction in folders]),
                )
            )
        merged = {
            name: np.concatenate([result[name] for result in per_folder])
            for name in per_folder[0]
        }
        # frames_in_w1, frames_in_w2 and frames_in_w3 per trajectory; first_frame says
        # where each trajectory's frames start in the flat frames array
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
