import os
import subprocess
import sys

STEPS = [
    "data/prepare_data",
    "data/build_cells",
    "data/build_sequences",
    "readers/run_models",
    "readers/run_trees",
    "readers/run_gru",
    "controls/run_launch_control",
    "controls/check_gyro_in_flight",
    "analysis/error_analysis",
    "analysis/draw_error_bins",
    "analysis/draw_windows",
    "analysis/draw_spin_axes",
    "readers/score_test",
]

for name in STEPS:
    print(f"\n===== {name} =====", flush=True)
    subprocess.run(
        [sys.executable, os.path.join("scripts", f"{name}.py")],
        cwd=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."),
        check=True,
    )
