import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spinread.cells import LEVELS, WINDOWS, load_cell, save_dev_predictions
from spinread.data import DEV, TRAIN
from spinread.metrics import score
from spinread.physics import SPIN_COMPONENT_NAMES
from spinread.sequences import INPUT_NAMES, load_sequences, padded_batch

# A GRU that reads the raw frames instead of the fitted arc. One network is trained on all
# nine cells at once: every epoch each train trajectory is shown in one randomly drawn
# cell (window and sensing level), so the same weights must read dense clean frames and
# sparse noisy ones. Per frame it sees INPUT_NAMES; the state after the last frame goes
# through one linear layer to the three spin components.
# Tuned on dev: the settings in SETTINGS_TO_TRY, and the epoch (early stopping).
SETTINGS_TO_TRY = [  # (hidden units, GRU layers)
    (64, 1),
    (64, 2),
    (128, 2),
]
EPOCHS = 40
STOP_AFTER_EPOCHS_WITHOUT_GAIN = 6
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
DROPOUT = 0.1  # between the GRU layers, when there are two
LABEL_UNIT = 30.0  # rev/s: the network predicts spin / 30, about one label std
RANDOM_SEED = 0
CELLS = [(window, level) for window in WINDOWS for level in LEVELS]
DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available() else "cpu"
)
pd.set_option("display.width", 200)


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
        states, _ = self.gru(frames)  # rows x frames x hidden units
        # the state after each row's last real frame; the zero padding after it is ignored
        last = states[torch.arange(len(lengths), device=frames.device), lengths - 1]
        return self.to_spin(last)


def batches_of_similar_length(lengths, random_draws):
    # rows are shuffled, then sorted by length inside large chunks, so that a batch pads
    # little and the order still changes every epoch
    order = random_draws.permutation(len(lengths))
    batches = []
    for start in range(0, len(order), BATCH_SIZE * 32):
        chunk = order[start : start + BATCH_SIZE * 32]
        chunk = chunk[np.argsort(lengths[chunk], kind="stable")]
        batches += [chunk[i : i + BATCH_SIZE] for i in range(0, len(chunk), BATCH_SIZE)]
    return [batches[i] for i in random_draws.permutation(len(batches))]


def as_tensors(sequences, window, rows):
    frames, lengths = padded_batch(sequences, window, rows)
    return (
        torch.from_numpy(frames).to(DEVICE),
        torch.from_numpy(lengths).to(DEVICE),
    )


def predict(model, sequences, window, rows):
    # spin in rev/s for the given trajectories of one cell
    model.eval()
    lengths = sequences["frame_counts"][rows, WINDOWS.index(window)]
    order = np.argsort(lengths, kind="stable")
    predictions = np.empty((len(rows), len(SPIN_COMPONENT_NAMES)), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(rows), BATCH_SIZE * 4):
            part = order[start : start + BATCH_SIZE * 4]
            predictions[part] = (
                model(*as_tensors(sequences, window, rows[part])).cpu().numpy()
                * LABEL_UNIT
            )
    return predictions


def dev_scores(model, sequences_per_level, dev_rows):
    rows = []
    for window, level in CELLS:
        sequences = sequences_per_level[level]
        predictions = predict(model, sequences, window, dev_rows)
        rows.append(
            dict(window=window, level=level)
            | score(sequences["spin_label"][dev_rows], predictions)
        )
    return pd.DataFrame(rows)


def mean_r2(scores):
    return float(scores[[f"r2_{name}" for name in SPIN_COMPONENT_NAMES]].mean().mean())


def train_one_setting(hidden_units, layers, sequences_per_level, train_rows, dev_rows):
    torch.manual_seed(RANDOM_SEED)
    random_draws = np.random.default_rng(RANDOM_SEED)
    model = SpinReader(hidden_units, layers).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    labels = sequences_per_level["L1"]["spin_label"]  # the same in every level
    best = dict(mean_r2=-np.inf, epoch=0)
    checkpoint = os.path.join("cache", f"gru_{hidden_units}_{layers}.pt")
    for epoch in range(1, EPOCHS + 1):
        started_at = time.time()
        model.train()
        # this epoch's cell of every train trajectory
        cell_of_row = random_draws.integers(0, len(CELLS), len(train_rows))
        loss_sum, how_many = 0.0, 0
        for cell_number, (window, level) in enumerate(CELLS):
            sequences = sequences_per_level[level]
            rows = train_rows[cell_of_row == cell_number]
            lengths = sequences["frame_counts"][rows, WINDOWS.index(window)]
            for batch in batches_of_similar_length(lengths, random_draws):
                frames, batch_lengths = as_tensors(sequences, window, rows[batch])
                target = torch.from_numpy(labels[rows[batch]] / LABEL_UNIT).to(DEVICE)
                loss = torch.mean((model(frames, batch_lengths) - target) ** 2)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                loss_sum, how_many = loss_sum + loss.item() * len(
                    batch
                ), how_many + len(batch)
        scores = dev_scores(model, sequences_per_level, dev_rows)
        print(
            f"  ({hidden_units}, {layers}) epoch {epoch:2d}: train loss {loss_sum / how_many:.4f},"
            f" dev mean R^2 {mean_r2(scores):.4f}, {time.time() - started_at:.0f} s",
            flush=True,
        )
        if mean_r2(scores) > best["mean_r2"]:
            best = dict(mean_r2=mean_r2(scores), epoch=epoch, scores=scores)
            torch.save(model.state_dict(), checkpoint)
        elif epoch - best["epoch"] >= STOP_AFTER_EPOCHS_WITHOUT_GAIN:
            break
    model.load_state_dict(torch.load(checkpoint))
    return model, best


def main():
    os.makedirs("results", exist_ok=True)
    sequences_per_level = {level: load_sequences(level) for level in LEVELS}
    split_code = sequences_per_level["L1"]["split_code"]
    train_rows, dev_rows = np.flatnonzero(split_code == TRAIN), np.flatnonzero(
        split_code == DEV
    )
    print(f"Training on {DEVICE}: {len(train_rows)} train, {len(dev_rows)} dev")

    tuning_rows, best_of_all = [], None
    for hidden_units, layers in SETTINGS_TO_TRY:
        model, best = train_one_setting(
            hidden_units, layers, sequences_per_level, train_rows, dev_rows
        )
        by_cell = (
            best["scores"]
            .assign(cell=best["scores"].window + "-" + best["scores"].level)
            .set_index("cell")
        )
        tuning_rows.append(
            dict(
                hidden_units=hidden_units,
                layers=layers,
                best_epoch=best["epoch"],
                mean_r2=best["mean_r2"],
                r2_top_W1_L3=by_cell.loc["W1-L3", "r2_top"],
                r2_top_W2_L3=by_cell.loc["W2-L3", "r2_top"],
                r2_gyro_W3_L1=by_cell.loc["W3-L1", "r2_gyro"],
                r2_gyro_W3_L3=by_cell.loc["W3-L3", "r2_gyro"],
            )
        )
        if best_of_all is None or best["mean_r2"] > best_of_all["mean_r2"]:
            best_of_all = dict(best, model=model, setting=(hidden_units, layers))
    tuning = pd.DataFrame(tuning_rows)
    tuning.to_csv("results/gru_tuning_table.csv", index=False)

    # the best setting's dev predictions, saved per cell like the other methods'
    model, gru = best_of_all["model"], best_of_all["scores"]
    for window, level in CELLS:
        cell = load_cell(window, level)
        sequences = sequences_per_level[level]
        if not np.array_equal(cell["trajectory_id"], sequences["trajectory_id"]):
            raise SystemExit("cells and sequences differ: rerun build_sequences.py")
        save_dev_predictions(
            "gru", window, level, cell, predict(model, sequences, window, dev_rows)
        )
    gru.to_csv("results/gru_dev.csv", index=False)
    print("\nTuning:\n", tuning.round(3).to_string(index=False))
    print(
        f"\nGRU {best_of_all['setting']}, dev:\n", gru.round(3).to_string(index=False)
    )

    others = {
        name: pd.read_csv(f"results/{name}_dev.csv")
        for name in ["ridge", "trees"]
        if os.path.exists(f"results/{name}_dev.csv")
    }
    if others:
        side_by_side = gru[["window", "level"]].copy()
        for component in SPIN_COMPONENT_NAMES:
            for name, rows in others.items():
                side_by_side[f"r2_{component}_{name}"] = rows[f"r2_{component}"]
            side_by_side[f"r2_{component}_gru"] = gru[f"r2_{component}"]
        side_by_side.to_csv("results/gru_against_others.csv", index=False)
        print(
            "\nGRU against the feature models, dev R^2:\n",
            side_by_side.round(3).to_string(index=False),
        )
    print(
        "\nWrote results/gru_dev.csv, gru_tuning_table.csv, gru_against_others.csv,"
        " cache/gru_<hidden>_<layers>.pt and cache/prediction_gru_<cell>.npz"
    )


if __name__ == "__main__":
    main()
