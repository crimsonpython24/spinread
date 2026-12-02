import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from spinread.inputs.cells import FEATURE_NAMES_PER_WINDOW, load_cell
from spinread.metrics import r_squared, root_mean_squared_error
from spinread.paths import (
    dev_predictions_path,
    error_bins_path,
    load_arrays,
    results_path,
)
from spinread.physics import SPIN_COMPONENT_NAMES
from spinread.readers.outputs import ERROR_ANALYSIS_CELLS, READERS

SHOWN_FEATURES = {
    "W2": ["how_many_frames", "too_few_frames", "fit_residual_rms"],
    "W3": ["how_many_frames", "how_many_frames_after", "too_few_frames_after_bounce"],
}
SAMPLE_SIZE, HOW_MANY_WORST, SAMPLE_SEED = 100, 10, 0
SORTED_BY = [("ridge", "errors"), ("gru", "errors_final")]
BIN_EDGES = {
    "spin_magnitude": [0, 20, 40, 60, 80],
    "launch_speed": [0, 8, 14, 20, 31],
    "window_duration": [0, 0.1, 0.2, 0.4, 0.6, 2.0],
}
pd.set_option("display.width", 250)


def analyse_one_cell(window, level, component):
    cell = load_cell(window, level)
    predictions = {
        method: load_arrays(dev_predictions_path(method, window, level))
        for method in READERS
        if os.path.exists(dev_predictions_path(method, window, level))
    }
    ridge, methods = predictions["ridge"], list(predictions)
    dev_rows = ridge["row_in_cell"]
    flight = cell["features"][dev_rows]
    rows = pd.DataFrame(
        {
            name: cell[name][dev_rows]
            for name in [
                "shot_type",
                "trajectory_id",
                "launch_speed",
                "window_duration",
                "spin_magnitude",
            ]
        }
        | {
            name: flight[:, FEATURE_NAMES_PER_WINDOW[window].index(name)]
            for name in SHOWN_FEATURES[window]
        }
    )
    for c, name in enumerate(SPIN_COMPONENT_NAMES):
        rows[f"true_{name}"] = ridge["spin_label"][:, c]
        for method in methods:
            rows[f"{method}_{name}"] = predictions[method]["prediction"][:, c]
    for method in methods:
        rows[f"{method}_error"] = (
            rows[f"{method}_{component}"] - rows[f"true_{component}"]
        )

    tag = f"{window}_{level}_{component}"
    drawn = rows.sample(n=min(SAMPLE_SIZE, len(rows)), random_state=SAMPLE_SEED)
    samples = {}
    for method, file_name in SORTED_BY:
        if method not in methods:
            continue
        samples[method] = drawn.loc[
            drawn[f"{method}_error"].abs().sort_values(ascending=False).index
        ].assign(cause="")
        samples[method].to_csv(
            results_path("errors", f"{file_name}_{tag}.csv"), index=False
        )

    groupings = [("shot_type", rows.shot_type)] + [
        (column, pd.cut(rows[column], edges, include_lowest=True).astype(str))
        for column, edges in BIN_EDGES.items()
    ]
    bins = pd.DataFrame(
        dict(
            binned_by=binned_by,
            bin=bin_value,
            how_many=len(group),
            **{
                f"{stat}_{method}": function(
                    group[f"true_{component}"], group[f"{method}_{component}"]
                )
                for method in methods
                for stat, function in [
                    ("r2", r_squared),
                    ("rmse", root_mean_squared_error),
                ]
            },
        )
        for binned_by, key in groupings
        for bin_value, group in rows.groupby(key, observed=True)
        if len(group) >= 20
    )
    bins.to_csv(error_bins_path(window, level, component), index=False)

    print(
        f"{window}-{level} {component}: {len(rows)} dev rows, R^2 "
        + ", ".join(
            f"{method} {r_squared(rows[f'true_{component}'], rows[f'{method}_{component}']):.3f}"
            for method in methods
        )
    )
    shown = [
        "shot_type",
        "trajectory_id",
        "launch_speed",
        "window_duration",
        *SHOWN_FEATURES[window],
        f"true_{component}",
        *[f"{method}_{component}" for method in methods],
    ]
    for method, sample in samples.items():
        print(
            f"\nThe {HOW_MANY_WORST} largest {method} errors among {SAMPLE_SIZE} random dev trajectories (rev/s):"
        )
        print(sample.head(HOW_MANY_WORST)[shown].round(3).to_string(index=False))
    print("\nAll dev rows of the cell, binned:\n", bins.round(3).to_string(index=False))
    print(
        f"\nWrote results/errors/errors_{tag}.csv, errors_final_{tag}.csv"
        f" and error_bins_{tag}.csv\n"
    )


def main():
    for window, level, component in ERROR_ANALYSIS_CELLS:
        analyse_one_cell(window, level, component)


if __name__ == "__main__":
    main()
