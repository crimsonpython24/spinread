import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from spinread.inputs.cells import CELLS, LEVELS, load_cell
from spinread.inputs.data import DEV, TRAIN
from spinread.inputs.sequences import (
    check_same_trajectories,
    frame_counts,
    load_sequences,
)
from spinread.metrics import R2_COLUMNS, score
from spinread.paths import dev_scores_path
from spinread.readers.gru import (
    BATCH_SIZE,
    DEVICE,
    LABEL_UNIT,
    SpinReader,
    as_tensors,
    checkpoint_path,
    predict,
    tuning_table_path,
)
from spinread.readers.outputs import save_dev_predictions

SETTINGS_TO_TRY = [
    (64, 2),
    (128, 2),
    (256, 2),
]
EPOCHS = 150
STOP_AFTER_EPOCHS_WITHOUT_GAIN = 15
HALVE_LEARNING_RATE_AFTER = 4
LEARNING_RATE = 1e-3
RANDOM_SEED = 0
TUNING_TABLE_SCORES = [
    ("top", "W1", "L3"),
    ("top", "W2", "L3"),
    ("gyro", "W3", "L1"),
    ("gyro", "W3", "L3"),
]
pd.set_option("display.width", 200)


def batches_of_similar_length(lengths, random_draws):
    order = random_draws.permutation(len(lengths))
    batches = []
    for start in range(0, len(order), BATCH_SIZE * 32):
        chunk = order[start : start + BATCH_SIZE * 32]
        chunk = chunk[np.argsort(lengths[chunk], kind="stable")]
        batches += [chunk[i : i + BATCH_SIZE] for i in range(0, len(chunk), BATCH_SIZE)]
    return [batches[i] for i in random_draws.permutation(len(batches))]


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
    return float(scores[R2_COLUMNS].mean().mean())


def train_one_setting(hidden_units, layers, sequences_per_level, train_rows, dev_rows):
    torch.manual_seed(RANDOM_SEED)
    random_draws = np.random.default_rng(RANDOM_SEED)
    model = SpinReader(hidden_units, layers).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=HALVE_LEARNING_RATE_AFTER
    )
    labels = sequences_per_level["L1"]["spin_label"]
    best = dict(mean_r2=-np.inf, epoch=0)
    checkpoint = checkpoint_path(hidden_units, layers)
    for epoch in range(1, EPOCHS + 1):
        started_at = time.time()
        model.train()
        cell_of_row = random_draws.integers(0, len(CELLS), len(train_rows))
        loss_sum, how_many = 0.0, 0
        for cell_number, (window, level) in enumerate(CELLS):
            sequences = sequences_per_level[level]
            rows = train_rows[cell_of_row == cell_number]
            lengths = frame_counts(sequences, window, rows)
            for batch in batches_of_similar_length(lengths, random_draws):
                frames, batch_lengths = as_tensors(sequences, window, rows[batch])
                target = torch.from_numpy(labels[rows[batch]] / LABEL_UNIT).to(DEVICE)
                loss = torch.mean((model(frames, batch_lengths) - target) ** 2)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                loss_sum += loss.item() * len(batch)
                how_many += len(batch)
        scores = dev_scores(model, sequences_per_level, dev_rows)
        dev_mean_r2 = mean_r2(scores)
        print(
            f"  ({hidden_units}, {layers}) epoch {epoch:2d}: train loss {loss_sum / how_many:.4f},"
            f" dev mean R^2 {dev_mean_r2:.4f}, {time.time() - started_at:.0f} s",
            flush=True,
        )
        schedule.step(dev_mean_r2)
        if dev_mean_r2 > best["mean_r2"]:
            best = dict(mean_r2=dev_mean_r2, epoch=epoch, scores=scores)
            torch.save(model.state_dict(), checkpoint)
        elif epoch - best["epoch"] >= STOP_AFTER_EPOCHS_WITHOUT_GAIN:
            break
    model.load_state_dict(torch.load(checkpoint))
    return model, best


def main():
    sequences_per_level = {level: load_sequences(level) for level in LEVELS}
    split_code = sequences_per_level["L1"]["split_code"]
    train_rows = np.flatnonzero(split_code == TRAIN)
    dev_rows = np.flatnonzero(split_code == DEV)
    print(f"Training on {DEVICE}: {len(train_rows)} train, {len(dev_rows)} dev")
    tuning_rows, best_of_all = [], None
    for hidden_units, layers in SETTINGS_TO_TRY:
        model, best = train_one_setting(
            hidden_units, layers, sequences_per_level, train_rows, dev_rows
        )
        by_cell = best["scores"].set_index(["window", "level"])
        tuning_rows.append(
            dict(
                hidden_units=hidden_units,
                layers=layers,
                best_epoch=best["epoch"],
                mean_r2=best["mean_r2"],
                **{
                    f"r2_{component}_{window}_{level}": by_cell.loc[
                        (window, level), f"r2_{component}"
                    ]
                    for component, window, level in TUNING_TABLE_SCORES
                },
            )
        )
        if best_of_all is None or best["mean_r2"] > best_of_all["mean_r2"]:
            best_of_all = dict(best, model=model, setting=(hidden_units, layers))
    tuning = pd.DataFrame(tuning_rows)
    tuning.to_csv(tuning_table_path(), index=False)

    model, gru = best_of_all["model"], best_of_all["scores"]
    for window, level in CELLS:
        cell, sequences = load_cell(window, level), sequences_per_level[level]
        check_same_trajectories(cell, sequences)
        save_dev_predictions(
            "gru", window, level, cell, predict(model, sequences, window, dev_rows)
        )
    gru.to_csv(dev_scores_path("gru"), index=False)
    print("\nTuning:\n", tuning.round(3).to_string(index=False))
    print(
        f"\nGRU {best_of_all['setting']}, dev:\n", gru.round(3).to_string(index=False)
    )
    print(
        "\nWrote results/dev/gru_dev.csv, results/tuning/gru_tuning_table.csv,"
        " cache/gru_<hidden>_<layers>.pt and cache/prediction_gru_<cell>.npz"
    )


if __name__ == "__main__":
    main()
