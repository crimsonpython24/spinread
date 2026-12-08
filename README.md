# CSCI 467 Final Project: Spin-Reading Horizon

Yu-Jen Warren Wang

This code measures which parts of a table tennis trajectory reveal which spin component. Run every command from this folder.

## Data

Download the synthetic dataset of Kienzle et al., about 4 GB, which is linked from https://github.com/KieDani/UpliftingTableTennis. Unpack it so that its twelve shot folders sit under `data/syntheticdata/`. The exact data used are [here](https://drive.google.com/file/d/1vdLXF-xJKcnfnsbyZ77x9_AyqHQZAJ3E/view?usp=sharing).

## Setup

```
conda create -n cs467 python
conda activate cs467
pip install -r requirements.txt
```

## Reproducing the report

```
python scripts/run_all.py
```

This command produces every number, table and figure in the report and writes them to `results/`. The GRU step takes a few hours and uses MPS or CUDA when one is available. The test split is scored once, at the end.

The steps can also be run one at a time, in this order:

```
python scripts/data/prepare_data.py
python scripts/data/build_cells.py
python scripts/data/build_sequences.py
python scripts/readers/run_models.py
python scripts/readers/run_trees.py
python scripts/readers/run_gru.py
python scripts/controls/run_launch_control.py
python scripts/controls/check_gyro_in_flight.py
python scripts/analysis/error_analysis.py
python scripts/analysis/draw_error_bins.py
python scripts/analysis/draw_windows.py
python scripts/analysis/draw_window_schematic.py
python scripts/analysis/draw_spin_axes.py
python scripts/readers/score_test.py
```

The first three scripts clean the data, split it into train, dev and test, and build the inputs for the nine cells (three windows by three sensing levels). The next three fit the baseline, ridge, the boosted trees and the GRU, with every setting chosen on dev. The two control scripts run the launch-only ridge and the cubic-arc gyrospin check. The analysis scripts produce the error analysis and the figures. `score_test.py` scores every model on test.

