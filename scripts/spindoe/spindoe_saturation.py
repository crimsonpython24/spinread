import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from spinread.inputs.cells import fit_arc
from spinread.inputs.spindoe import (
    free_flight_end,
    is_scored,
    load_spindoe,
    table_contacts,
)
from spinread.paths import results_path
from spinread.physics import (
    BALL_RADIUS,
    GRAVITY_VECTOR,
    MAGNUS_COEFFICIENT,
    magnus_reading,
)

BLOCK_LENGTH = 20
AGREEING_CORRELATION = 0.75
SPIN_BINS = [0, 60, 120, 200, 300, 500]
FEWEST_FRAMES = 8
pd.set_option("display.width", 200)


def curvature_and_spin_of_one_track(track, spin):
    flight_end = free_flight_end(track, table_contacts(track))
    times, positions = track[:flight_end, 0], track[:flight_end, 1:4]
    if len(times) < FEWEST_FRAMES:
        return None
    arc = fit_arc(times, positions)
    if not is_scored(arc, spin):
        return None
    velocity = arc["velocity_at_centre"]
    _, spin_times_k = magnus_reading(velocity, arc["acceleration"] - GRAVITY_VECTOR)
    direction = velocity / np.linalg.norm(velocity)
    spin_across_flight = spin - (spin @ direction) * direction
    return dict(
        speed=np.linalg.norm(velocity),
        u_x=spin_times_k[0],
        u_z=spin_times_k[2],
        spin_x=spin_across_flight[0],
        spin_z=spin_across_flight[2],
    )


def main():
    tracks, spins = load_spindoe()
    rows = []
    for track_id in sorted(tracks):
        row = curvature_and_spin_of_one_track(tracks[track_id], spins[track_id])
        if row is not None:
            rows.append(
                dict(track=track_id, block=track_id // BLOCK_LENGTH * BLOCK_LENGTH)
                | row
            )
    table = pd.DataFrame(rows)

    def k_and_r2(part):
        part_u = np.concatenate([part.u_x, part.u_z])
        part_spin = np.concatenate([part.spin_x, part.spin_z])
        k = float(part_u @ part_spin / (part_spin @ part_spin))
        r2 = float(1 - np.sum((part_u - k * part_spin) ** 2) / np.sum(part_u**2))
        return k, r2, float(np.corrcoef(part_u, part_spin)[0, 1])

    blocks = pd.DataFrame(
        dict(block=block, how_many=len(part))
        | dict(zip(["k", "r2", "correlation"], k_and_r2(part)))
        for block, part in table.groupby("block")
    )
    blocks["agrees"] = blocks.correlation > AGREEING_CORRELATION
    agreeing = table[table.block.isin(blocks.block[blocks.agrees])].copy()
    agreeing["spin_across_flight"] = np.hypot(agreeing.spin_x, agreeing.spin_z)
    agreeing["u_size"] = np.hypot(agreeing.u_x, agreeing.u_z)
    agreeing["spin_ratio"] = BALL_RADIUS * agreeing.spin_across_flight / agreeing.speed
    bins = pd.DataFrame(
        dict(
            spin_bin=str(spin_bin),
            how_many=len(part),
            mean_spin=part.spin_across_flight.mean(),
            mean_spin_ratio=part.spin_ratio.mean(),
            mean_u=part.u_size.mean(),
            k=part.u_size.mean() / part.spin_across_flight.mean(),
        )
        for spin_bin, part in agreeing.groupby(
            pd.cut(agreeing.spin_across_flight, SPIN_BINS), observed=True
        )
    )
    blocks.to_csv(results_path("spindoe", "spindoe_curvature_blocks.csv"), index=False)
    bins.to_csv(results_path("spindoe", "spindoe_saturation.csv"), index=False)
    k_all, r2_all, correlation_all = k_and_r2(table)
    k_agreeing, r2_agreeing, correlation_agreeing = k_and_r2(agreeing)
    print(blocks.round(4).to_string(index=False))
    print(
        f"\nAll {len(table)} tracks: one k = {k_all:.4f} explains {r2_all:.2f} of the curvature"
        f" (correlation {correlation_all:.2f}); simulator k = {MAGNUS_COEFFICIENT}"
    )
    print(
        f"The {len(agreeing)} tracks of the {int(blocks.agrees.sum())} agreeing blocks: k = {k_agreeing:.4f}"
        f" explains {r2_agreeing:.2f} (correlation {correlation_agreeing:.2f}); median speed"
        f" {agreeing.speed.median():.1f} m/s"
    )
    print(
        "\nk per bin of spin, agreeing blocks:\n", bins.round(4).to_string(index=False)
    )
    print(
        "\nWrote results/spindoe/spindoe_curvature_blocks.csv and spindoe_saturation.csv"
    )


if __name__ == "__main__":
    main()
