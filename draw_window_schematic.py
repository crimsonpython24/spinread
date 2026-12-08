import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from spinread import plotstyle as st
from spinread.paths import results_path

# Figure 1 of the report: a schematic of the three observation windows. It is drawn from a
# made-up drag-free shot, not from the data, so it needs no cache; times are to scale.
GRAVITY = 9.81  # m/s^2
LAUNCH_HEIGHT = 0.30  # m above the table
LAUNCH_VELOCITY = (6.0, 1.5)  # m/s, along the flight and upward
RESTITUTION = 0.9
W1_DURATION = 0.100  # s, the first 100 ms of flight
AFTER_CONTACT = 0.050  # s, what W3 adds after the first table contact
SHOWN_AFTER_CONTACT = 0.20  # s, how much of the unused rest of the path is drawn


def path_of_the_ball(times, contact_time):
    # distance along the flight and height above the table, with one bounce at contact_time
    forward, upward = LAUNCH_VELOCITY
    before = LAUNCH_HEIGHT + upward * times - 0.5 * GRAVITY * times**2
    upward_after = RESTITUTION * (GRAVITY * contact_time - upward)
    since = times - contact_time
    after = upward_after * since - 0.5 * GRAVITY * since**2
    return forward * times, np.where(times <= contact_time, before, after)


def main():
    st.apply()
    forward, upward = LAUNCH_VELOCITY
    contact_time = (upward + np.sqrt(upward**2 + 2 * GRAVITY * LAUNCH_HEIGHT)) / GRAVITY
    window_ends = {
        "W1": W1_DURATION,
        "W2": contact_time,
        "W3": contact_time + AFTER_CONTACT,
    }
    descriptions = {
        "W1": "first 100 ms",
        "W2": "launch to first table contact",
        "W3": "W2 + 50 ms after contact",
    }
    colors = {"W1": st.ORANGE, "W2": st.BLUE, "W3": st.DARK}
    last_time = contact_time + SHOWN_AFTER_CONTACT

    figure, panel = plt.subplots(figsize=(st.COLUMN_WIDTH, 1.4))
    panel.axis("off")
    # the table, then the whole path in grey with the part W3 sees drawn solid
    panel.plot([-0.1, forward * last_time], [0, 0], color=st.GRAY, lw=2.0)
    panel.text(-0.12, 0, "table", ha="right", va="center", color=st.GRAY)
    times = np.linspace(0, last_time, 400)
    distance, height = path_of_the_ball(times, contact_time)
    seen = times <= window_ends["W3"]
    panel.plot(distance[~seen], height[~seen], color=st.GRAY, lw=1.0, ls=":")
    panel.plot(distance[seen], height[seen], color=st.DARK, lw=1.3)
    panel.plot(0, LAUNCH_HEIGHT, "o", ms=4, color=st.DARK)
    panel.text(-0.12, LAUNCH_HEIGHT, "launch", ha="right", va="center")
    panel.text(
        forward * contact_time,
        -0.03,
        "first table contact",
        ha="center",
        va="top",
        color=st.DARK,
    )
    panel.text(
        forward * last_time,
        height[-1] + 0.06,
        "not used",
        ha="right",
        va="bottom",
        color=st.GRAY,
    )
    # one bar per window under the table, from the launch to where the window ends
    for row, window in enumerate(window_ends):
        level = -0.26 - 0.15 * row
        end = forward * window_ends[window]
        panel.plot(
            [0, end],
            [level, level],
            color=colors[window],
            lw=3.0,
            solid_capstyle="butt",
        )
        panel.plot(
            [end, end],
            [level, np.interp(end, distance, height)],
            color=colors[window],
            lw=0.6,
            ls=":",
        )
        panel.text(
            -0.12,
            level,
            window,
            ha="right",
            va="center",
            color=colors[window],
            fontweight="bold",
        )
        panel.text(end + 0.08, level, descriptions[window], ha="left", va="center")
    panel.set_xlim(-0.95, forward * last_time + 2.35)
    panel.set_ylim(-0.64, LAUNCH_HEIGHT + 0.19)
    st.finish(
        figure,
        results_path("figures", "fig_window_schematic.png"),
        left=0.0,
        right=1.0,
        top=1.0,
        bottom=0.0,
    )
    print("Wrote results/figures/fig_window_schematic.png")


if __name__ == "__main__":
    main()
