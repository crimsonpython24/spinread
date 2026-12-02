import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from spinread import plotstyle as st
from spinread.inputs.cells import LEVELS, fit_arc, frames_of_packed_trajectory
from spinread.inputs.data import get_one_trajectory, usable_trajectories
from spinread.paths import results_path
from spinread.physics import CONTACT_HEIGHT, ball_frame, spin_label

SHOT_TYPE, DIRECTION = "intermediate", "left_to_right"
LEVEL_DESCRIPTIONS = {
    "L1": "500 Hz, no noise",
    "L2": "145 Hz, 1 mm noise",
    "L3": "50 Hz, 5 mm noise",
}


def draw_windows_figure(shot_type, direction, trajectory, path):
    st.apply()
    positions = trajectory["positions"]
    true_frame = ball_frame(trajectory["launch_velocity"])
    along_launch = (positions - positions[0]) @ true_frame[0]
    figure, panels = plt.subplots(1, len(LEVELS), figsize=(5.6, 2.0), sharey=True)
    for panel, level in zip(panels, LEVELS):
        seen = frames_of_packed_trajectory(shot_type, direction, trajectory, level)
        frames = seen["frame_positions"]
        frames_along_launch = (frames - positions[0]) @ true_frame[0]
        in_w1, in_w2, after = seen["in_w1"], seen["in_w2"], seen["after_contact"]
        panel.plot(
            along_launch,
            positions[:, 2],
            color=st.GRAY,
            lw=2.5,
            alpha=0.6,
            label="true path (every 2 ms)",
        )
        panel.axhline(
            CONTACT_HEIGHT, color=st.GRAY, lw=0.8, ls=":", label="table height"
        )
        w1_style = (
            dict(ls="-", lw=8, alpha=0.3, solid_capstyle="round")
            if in_w1.sum() > 20
            else dict(ls="", marker="o", ms=7, mfc="none", mew=1.3)
        )
        panel.plot(
            frames_along_launch[in_w1],
            frames[in_w1, 2],
            color=st.ORANGE,
            label="W1 frames (first 100 ms)",
            **w1_style,
        )
        panel.plot(
            frames_along_launch[in_w2],
            frames[in_w2, 2],
            "o",
            ms=3,
            color=st.BLUE,
            label="W2 frames (before the bounce)",
        )
        panel.plot(
            frames_along_launch[after],
            frames[after, 2],
            "s",
            ms=3.5,
            mfc="none",
            mew=1.2,
            color=st.BLUE,
            label="frames up to 50 ms after the bounce (W3)",
        )
        arc = fit_arc(seen["reported_times"][in_w2], frames[in_w2])
        if arc is not None:
            since_centre = (
                np.linspace(arc["first_time"], arc["last_time"], 50)
                - arc["centre_time"]
            )
            fitted = (
                arc["position_at_centre"]
                + np.outer(since_centre, arc["velocity_at_centre"])
                + 0.5 * np.outer(since_centre**2, arc["acceleration"])
            )
            panel.plot(
                (fitted - positions[0]) @ true_frame[0],
                fitted[:, 2],
                "-",
                color=st.ORANGE,
                lw=1.3,
                label="quadratic fitted to W2",
            )
        panel.set_title(
            f"{level}: {LEVEL_DESCRIPTIONS[level]}\n"
            f"frames: W1 {int(in_w1.sum())}, "
            f"W2 {int(in_w2.sum())}, W3 +{int(after.sum())}",
        )
        panel.grid(True)
    panels[0].set_ylabel("height above the floor (m)")
    figure.supxlabel("distance along the launch direction (m)", y=0.2)
    handles, labels = panels[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=3,
    )
    gyro, top, side = spin_label(
        trajectory["launch_spin"], trajectory["launch_velocity"]
    )
    figure.suptitle(
        f"Rally shot {shot_type}/{direction}/{trajectory['trajectory_id']:04d} "
        f"(gyro {gyro:.0f}, top {top:.0f}, side {side:.0f} rev/s) at each sensing level",
        fontsize=st.TITLE,
    )
    st.finish(figure, path, left=0.08, right=0.99, top=0.78, bottom=0.37, wspace=0.08)
    plt.close(figure)


def main():
    folder, usable_numbers, _ = usable_trajectories(SHOT_TYPE, DIRECTION)
    for number in usable_numbers:
        trajectory = get_one_trajectory(folder, number)
        seen = frames_of_packed_trajectory(SHOT_TYPE, DIRECTION, trajectory, "L1")
        w1_times = seen["reported_times"][seen["in_w1"]]
        if len(w1_times) and w1_times[-1] - w1_times[0] >= 0.09:
            break
    draw_windows_figure(
        SHOT_TYPE, DIRECTION, trajectory, results_path("figures", "fig_windows.png")
    )
    print(
        f"Wrote results/figures/fig_windows.png (trajectory {trajectory['trajectory_id']})"
    )


if __name__ == "__main__":
    main()
