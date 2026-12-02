import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from spinread import plotstyle as st
from spinread.metrics import READABLE_R2
from spinread.paths import error_bins_path, results_path
from spinread.readers.outputs import ERROR_ANALYSIS_CELLS

READERS = [
    ("baseline", "baseline", st.GRAY, ":"),
    ("ridge", "ridge", st.GRAY, "-"),
    ("trees", "trees", st.ORANGE, "-"),
    ("gru", "GRU", st.BLUE, "-"),
]
BIN_LABELS = ["<0.1", "0.1-0.2", "0.2-0.4", "0.4-0.6", ">0.6"]


def main():
    st.apply()
    figure, panels = plt.subplots(1, 2, figsize=(st.COLUMN_WIDTH, 2.1), sharey=True)
    for panel, (window, level, component) in zip(panels, ERROR_ANALYSIS_CELLS):
        bins = pd.read_csv(error_bins_path(window, level, component))
        bins = bins[bins.binned_by == "window_duration"]
        bins = bins.assign(
            lower_edge=bins.bin.str.extract(r"\(([-\d.]+),")[0].astype(float)
        ).sort_values("lower_edge")
        for column, label, color, line_style in READERS:
            if f"r2_{column}" not in bins:
                continue
            panel.plot(
                range(len(bins)),
                bins[f"r2_{column}"],
                line_style,
                color=color,
                marker="o",
                markersize=2.5,
                lw=1.0,
                label=label,
            )
        panel.axhline(READABLE_R2, color=st.DARK, lw=0.5, ls="--")
        panel.set_xticks(range(len(bins)), BIN_LABELS[: len(bins)], rotation=30)
        panel.set_ylim(-0.12, 1.02)
        panel.set_title(f"{component}spin, {window}-{level}", fontsize=st.FONT)
        panel.set_xlabel("flight duration (s)")
        for side in ["top", "right"]:
            panel.spines[side].set_visible(False)
    panels[0].set_ylabel("dev $R^2$")
    figure.legend(
        *panels[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=len(READERS),
        handlelength=1.6,
        columnspacing=1.2,
    )
    st.finish(
        figure,
        results_path("figures", "fig_error_bins.png"),
        left=0.16,
        right=0.96,
        top=0.91,
        bottom=0.4,
        wspace=0.1,
    )
    print("Wrote results/figures/fig_error_bins.png")


if __name__ == "__main__":
    main()
