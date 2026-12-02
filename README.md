CSCI467 Fa26 Final Project

Author: Yu-Jen Warren Wang

Dissects which parts of a table tennis trajectory reveal which spin component. Run every command from this folder.

## Layout

No folder holds more than six files.

```
spinread/            the library
  physics.py  metrics.py  plotstyle.py  paths.py
  inputs/            data.py (packed trajectories), cells.py (windows, sensing levels,
                     physics features), sequences.py (raw frames), spindoe.py (real tracks)
  readers/           features.py (baseline, ridge, trees), gru.py, outputs.py (what the
                     readers leave for the later steps: dev tables and predictions)
scripts/             one script per step; run_all.py runs them in order
  data/  readers/  controls/  analysis/  spindoe/
results/             what the scripts write
  data/  dev/  tuning/  test/  errors/  spindoe/  figures/
```

`data/` (the downloads) and `cache/` (arrays the scripts pass to each other) are not in the repository.

## Data

- Simulated trajectories (about 4 GB): the synthetic dataset of Kienzle et al., linked from https://github.com/KieDani/UpliftingTableTennis. Unpack it so that the twelve shot folders sit under `data/syntheticdata/`.
- Real trajectories (SpinDOE, 232 tracks): `data/trajectories` of https://github.com/cogsys-tuebingen/spindoe. Copy `index.csv` and the `NNN.csv` files into `data/spindoe/`.

## Setup

```
conda create -n cs467 python
conda activate cs467
pip install -r requirements.txt
```

## Commands that produce every number in the report

One command runs everything on the simulated data, in this order, with the test split last:

```
python scripts/run_all.py
```

It runs these steps, which can also be run one at a time:

```
python scripts/data/prepare_data.py              # cleaning and the train/dev/test split
python scripts/data/build_cells.py               # physics features for the 9 cells (3 windows x 3 sensing levels)
python scripts/data/build_sequences.py           # raw frames per sensing level, for the GRU
python scripts/readers/run_models.py             # physics baseline and ridge, lambda chosen on dev
python scripts/readers/run_trees.py              # boosted trees, depth / learning rate / trees chosen on dev
python scripts/readers/run_gru.py                # GRU on the raw frames (hours; uses MPS or CUDA if present)
python scripts/controls/run_launch_control.py    # control: ridge on launch features only
python scripts/controls/check_gyro_in_flight.py  # control: gyrospin from a cubic arc, no learning
python scripts/analysis/error_analysis.py        # the Discussion's error tables
python scripts/analysis/draw_error_bins.py       # Figure 3, from those tables
python scripts/analysis/draw_windows.py          # Figure 2
python scripts/analysis/draw_spin_axes.py        # Figure 1
python scripts/readers/score_test.py             # every method on test, once; the report's tables
```

The real-data test needs the SpinDOE download and is run separately:

```
python scripts/spindoe/run_spindoe.py            # L2 baseline and ridge on SpinDOE
python scripts/spindoe/spindoe_saturation.py     # Magnus constant by spin, label/curvature agreement by block
```
