import glob
import os

import numpy as np

from spinread.inputs.cells import estimated_ball_frame, fit_arc, flight_features
from spinread.physics import (
    CONTACT_HEIGHT,
    HIGHEST_SPIN_THE_SIMULATOR_DRAWS,
    spin_in_frame,
)

SPINDOE_DIR = "data/spindoe"
BOUNCE_HALF_WINDOW = 3
BOUNCE_HEIGHT_LIMIT = 0.06
BOUNCE_RISE = 0.03
TABLE_HALF_X, TABLE_HALF_Y = 0.7625 + 0.05, 1.37 + 0.05
OFF_THE_TABLE_HEIGHT = 0.03
KINK_THRESHOLD = 0.01


def load_spindoe(data_dir=SPINDOE_DIR):
    index = np.loadtxt(
        os.path.join(data_dir, "index.csv"), delimiter=",", skiprows=1, ndmin=2
    )
    spins = {int(row[0]): row[1:4] for row in index}
    tracks = {}
    for path in sorted(glob.glob(os.path.join(data_dir, "*.csv"))):
        name = os.path.basename(path)
        if name == "index.csv":
            continue
        tracks[int(name.split(".")[0])] = np.loadtxt(path, delimiter=";", ndmin=2)
    return tracks, spins


def table_contacts(track):
    heights, across, along = track[:, 3], track[:, 1], track[:, 2]
    how_many, contacts = len(heights), []
    for sample in range(2, how_many - 2):
        first, one_past_last = (
            max(0, sample - BOUNCE_HALF_WINDOW),
            min(how_many, sample + BOUNCE_HALF_WINDOW + 1),
        )
        if (
            heights[sample] != heights[first:one_past_last].min()
            or heights[sample] >= BOUNCE_HEIGHT_LIMIT
            or heights[:sample].max() - heights[sample] < BOUNCE_RISE
            or heights[sample + 1 :].max() - heights[sample] < BOUNCE_RISE
            or abs(across[sample]) > TABLE_HALF_X
            or abs(along[sample]) > TABLE_HALF_Y
            or (contacts and sample - contacts[-1] <= BOUNCE_HALF_WINDOW)
        ):
            continue
        contacts.append(sample)
    return contacts


def free_flight_end(track, contacts):
    if contacts:
        return contacts[0] - 1
    below = np.flatnonzero(track[:, 3] < OFF_THE_TABLE_HEIGHT)
    return int(below[0]) - 1 if len(below) else len(track)


def is_scored(arc, spin_world):
    return (
        arc is not None
        and arc["residual_rms"] <= KINK_THRESHOLD
        and np.linalg.norm(spin_world) <= HIGHEST_SPIN_THE_SIMULATOR_DRAWS
    )


def flight_of_one_track(track, spin_world):
    flight_end = free_flight_end(track, table_contacts(track))
    times = track[:flight_end, 0] - track[0, 0]
    positions = track[:flight_end, 1:4] + np.array([0.0, 0.0, CONTACT_HEIGHT])
    arc = fit_arc(times, positions)
    label_frame = estimated_ball_frame(arc)
    return (
        flight_features(arc, label_frame, len(times), 0.0),
        spin_in_frame(label_frame, spin_world),
        is_scored(arc, spin_world),
    )
