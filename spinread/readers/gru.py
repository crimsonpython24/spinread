import numpy as np
import pandas as pd
import torch

from spinread.inputs.sequences import INPUT_NAMES, frame_counts, padded_batch
from spinread.paths import cache_path, results_path
from spinread.physics import SPIN_COMPONENT_NAMES

BATCH_SIZE = 256
DROPOUT = 0.1
LABEL_UNIT = 30.0
DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available() else "cpu"
)


def checkpoint_path(hidden_units, layers):
    return cache_path(f"gru_{hidden_units}_{layers}.pt")


def tuning_table_path():
    return results_path("tuning", "gru_tuning_table.csv")


class SpinReader(torch.nn.Module):
    def __init__(self, hidden_units, layers):
        super().__init__()
        self.gru = torch.nn.GRU(
            len(INPUT_NAMES),
            hidden_units,
            num_layers=layers,
            batch_first=True,
            dropout=DROPOUT if layers > 1 else 0.0,
        )
        self.to_spin = torch.nn.Linear(hidden_units, len(SPIN_COMPONENT_NAMES))

    def forward(self, frames, lengths):
        states, _ = self.gru(frames)
        last = states[torch.arange(len(lengths), device=frames.device), lengths - 1]
        return self.to_spin(last)


def as_tensors(sequences, window, rows):
    frames, lengths = padded_batch(sequences, window, rows)
    return (
        torch.from_numpy(frames).to(DEVICE),
        torch.from_numpy(lengths).to(DEVICE),
    )


def predict(model, sequences, window, rows):
    model.eval()
    order = np.argsort(frame_counts(sequences, window, rows), kind="stable")
    predictions = np.empty((len(rows), len(SPIN_COMPONENT_NAMES)), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(rows), BATCH_SIZE * 4):
            part = order[start : start + BATCH_SIZE * 4]
            predictions[part] = (
                model(*as_tensors(sequences, window, rows[part])).cpu().numpy()
                * LABEL_UNIT
            )
    return predictions


def load_best_model():
    tuning = pd.read_csv(tuning_table_path())
    best = tuning.loc[tuning.mean_r2.idxmax()]
    hidden_units, layers = int(best.hidden_units), int(best.layers)
    model = SpinReader(hidden_units, layers).to(DEVICE)
    model.load_state_dict(
        torch.load(checkpoint_path(hidden_units, layers), map_location=DEVICE)
    )
    return model
