import numpy as np
from scipy.interpolate import CubicSpline

from spinread.inputs.data import DIRECTIONS_OF_PLAY, SHOT_TYPES
from spinread.paths import cache_path, load_arrays
from spinread.physics import (
    CONTACT_HEIGHT,
    GRAVITY,
    GRAVITY_VECTOR,
    ball_frame,
    first_contact_sample,
    fit_polynomial_per_axis,
    free_flight_end,
    magnus_reading,
)

WINDOWS = ["W1", "W2", "W3"]
LEVELS = {
    "L1": dict(every_nth_sample=1, noise=0.0),
    "L2": dict(frames_per_second=145.0, noise=0.001, timestamp_jitter=0.00045),
    "L3": dict(every_nth_sample=10, noise=0.005),
}
CELLS = [(window, level) for window in WINDOWS for level in LEVELS]
W1_LENGTH = 0.1
AFTER_CONTACT_LENGTH = 0.05
BEFORE_CONTACT_FIT_LENGTH = 0.1
TINY = 1e-9

AXES = [
    "x",
    "y",
    "z",
]
FLIGHT_FEATURE_NAMES = (
    [f"velocity_start_{axis}" for axis in AXES]
    + [f"velocity_centre_{axis}" for axis in AXES]
    + [f"acceleration_{axis}" for axis in AXES]
    + [f"magnus_acceleration_{axis}" for axis in AXES]
    + [f"spin_times_k_{axis}" for axis in AXES]
    + [
        "speed",
        "fit_residual_rms",
        "how_many_frames",
        "window_duration",
        "first_frame_time",
        "too_few_frames",
    ]
)
BOUNCE_FEATURE_NAMES = (
    [f"velocity_before_{axis}" for axis in AXES]
    + [f"velocity_after_{axis}" for axis in AXES]
    + [f"velocity_change_{axis}" for axis in AXES]
    + [
        "restitution",
        "how_many_frames_after",
        "impact_gap",
        "has_bounce",
        "too_few_frames_after_bounce",
    ]
)
LAUNCH_FEATURE_NAMES = (
    [f"first_position_world_{axis}" for axis in AXES]
    + [f"first_position_{axis}" for axis in AXES]
    + [f"velocity_start_{axis}" for axis in AXES]
)
FEATURE_NAMES_PER_WINDOW = {
    "W1": FLIGHT_FEATURE_NAMES,
    "W2": FLIGHT_FEATURE_NAMES,
    "W3": FLIGHT_FEATURE_NAMES + BOUNCE_FEATURE_NAMES,
}


def columns_by_name(feature_names):
    columns = {name: number for number, name in enumerate(feature_names)}
    for name, number in list(columns.items()):
        if name.endswith("_x"):
            columns[name.removesuffix("_x")] = slice(number, number + len(AXES))
    return columns


FLIGHT_COLUMNS = columns_by_name(FLIGHT_FEATURE_NAMES)
BOUNCE_COLUMNS = columns_by_name(BOUNCE_FEATURE_NAMES)
LAUNCH_COLUMNS = columns_by_name(LAUNCH_FEATURE_NAMES)
SPIN_TIMES_K_COLUMNS = FLIGHT_COLUMNS["spin_times_k"]
TOO_FEW_FRAMES_COLUMN = FLIGHT_COLUMNS["too_few_frames"]


def seed_for(level, shot_type, direction, trajectory_id):
    return [
        list(LEVELS).index(level),
        SHOT_TYPES.index(shot_type),
        DIRECTIONS_OF_PLAY.index(direction),
        int(trajectory_id),
    ]


def first_sample_off_the_table(positions, contact_sample):
    sample = contact_sample
    while sample < len(positions) and positions[sample, 2] < CONTACT_HEIGHT + 0.001:
        sample += 1
    return sample


def interpolate_linearly(sample_times, positions, wanted_times):
    return np.stack(
        [
            np.interp(wanted_times, sample_times, positions[:, axis])
            for axis in range(3)
        ],
        axis=1,
    )


def interpolate_positions(sample_times, positions, wanted_times):
    if len(sample_times) >= 4:
        return CubicSpline(sample_times, positions)(wanted_times)
    return interpolate_linearly(sample_times, positions, wanted_times)


def resample_around_the_bounce(
    sample_times, positions, contact_sample, off_table_sample, wanted_times
):
    if contact_sample >= len(sample_times):
        return interpolate_positions(sample_times, positions, wanted_times)
    resampled = np.empty((len(wanted_times), 3))
    before_contact = wanted_times <= sample_times[contact_sample]
    after_contact = wanted_times >= sample_times[off_table_sample - 1]
    during_contact = ~before_contact & ~after_contact
    resampled[before_contact] = interpolate_positions(
        sample_times[: contact_sample + 1],
        positions[: contact_sample + 1],
        wanted_times[before_contact],
    )
    if after_contact.any():
        resampled[after_contact] = interpolate_positions(
            sample_times[off_table_sample - 1 :],
            positions[off_table_sample - 1 :],
            wanted_times[after_contact],
        )
    if during_contact.any():
        resampled[during_contact] = interpolate_linearly(
            sample_times, positions, wanted_times[during_contact]
        )
    return resampled


def what_the_sensor_sees(
    sample_times, positions, contact_sample, off_table_sample, level, random_draws
):
    level_spec = LEVELS[level]
    if "frames_per_second" in level_spec:
        frames_per_second = level_spec["frames_per_second"]
        true_frame_times = (
            sample_times[0]
            + random_draws.uniform(0, 1 / frames_per_second)
            + np.arange(len(sample_times)) / frames_per_second
        )
        true_frame_times = true_frame_times[true_frame_times <= sample_times[-1]]
        frame_positions = resample_around_the_bounce(
            sample_times, positions, contact_sample, off_table_sample, true_frame_times
        )
        reported_frame_times = (
            np.round(
                (
                    true_frame_times
                    + random_draws.normal(
                        0, level_spec["timestamp_jitter"], len(true_frame_times)
                    )
                )
                * 1000
            )
            / 1000
        )
    else:
        kept_samples = np.arange(
            random_draws.integers(0, level_spec["every_nth_sample"]),
            len(sample_times),
            level_spec["every_nth_sample"],
        )
        true_frame_times, frame_positions = (
            sample_times[kept_samples],
            positions[kept_samples],
        )
        reported_frame_times = true_frame_times
    if level_spec["noise"]:
        frame_positions = frame_positions + random_draws.normal(
            0, level_spec["noise"], frame_positions.shape
        )
    return reported_frame_times, true_frame_times, frame_positions


def fit_arc(frame_times, frame_positions):
    how_many_frames = len(frame_times)
    if how_many_frames < 2:
        return None
    centre_time = frame_times.mean()
    degree = 2 if how_many_frames >= 3 else 1
    coefficients, design_matrix = fit_polynomial_per_axis(
        frame_times, frame_positions, degree, centre_time
    )
    residuals = frame_positions - design_matrix @ coefficients
    acceleration = 2 * coefficients[2] if degree == 2 else np.zeros(3)
    return dict(
        centre_time=centre_time,
        position_at_centre=coefficients[0],
        velocity_at_centre=coefficients[1],
        velocity_at_start=coefficients[1]
        + acceleration * (frame_times[0] - centre_time),
        acceleration=acceleration,
        degree=degree,
        first_time=frame_times[0],
        last_time=frame_times[-1],
        residual_rms=float(np.sqrt(np.mean(residuals**2))),
    )


def velocity_of_arc_at(arc, time):
    return arc["velocity_at_centre"] + arc["acceleration"] * (time - arc["centre_time"])


def estimated_ball_frame(arc):
    if arc is None or np.hypot(*arc["velocity_at_start"][:2]) < 1e-6:
        return np.eye(3)
    return ball_frame(arc["velocity_at_start"])


def flight_features(arc, frame, how_many_frames, first_frame_time):
    features, column = np.zeros(len(FLIGHT_FEATURE_NAMES)), FLIGHT_COLUMNS
    features[column["how_many_frames"]] = how_many_frames
    features[column["first_frame_time"]] = first_frame_time
    features[column["too_few_frames"]] = float(how_many_frames < 3)
    if arc is None:
        return features
    velocity_at_centre = arc["velocity_at_centre"]
    features[column["velocity_start"]] = frame @ arc["velocity_at_start"]
    features[column["velocity_centre"]] = frame @ velocity_at_centre
    features[column["speed"]] = np.linalg.norm(velocity_at_centre)
    features[column["fit_residual_rms"]] = arc["residual_rms"]
    features[column["window_duration"]] = arc["last_time"] - arc["first_time"]
    if arc["degree"] == 2:
        acceleration_without_gravity = arc["acceleration"] - GRAVITY_VECTOR
        magnus_acceleration, spin_times_k = magnus_reading(
            velocity_at_centre, acceleration_without_gravity
        )
        features[column["acceleration"]] = frame @ acceleration_without_gravity
        features[column["magnus_acceleration"]] = frame @ magnus_acceleration
        features[column["spin_times_k"]] = frame @ spin_times_k
    return features


def launch_features(arc, frame, first_frame_position):
    features, column = np.zeros(len(LAUNCH_FEATURE_NAMES)), LAUNCH_COLUMNS
    if first_frame_position is None:
        return features
    features[column["first_position_world"]] = first_frame_position
    features[column["first_position"]] = frame @ first_frame_position
    if arc is not None:
        features[column["velocity_start"]] = frame @ arc["velocity_at_start"]
    return features


def impact_time(arc_before_contact, first_time_after_contact):
    centre_time, last_time = (
        arc_before_contact["centre_time"],
        arc_before_contact["last_time"],
    )
    height_above_contact = arc_before_contact["position_at_centre"][2] - CONTACT_HEIGHT
    vertical_velocity = arc_before_contact["velocity_at_centre"][2]
    half_vertical_acceleration = arc_before_contact["acceleration"][2] / 2
    roots = []
    if abs(half_vertical_acceleration) > 1e-9:
        discriminant = (
            vertical_velocity**2 - 4 * half_vertical_acceleration * height_above_contact
        )
        if discriminant >= 0:
            roots = [
                (-vertical_velocity + sign * np.sqrt(discriminant))
                / (2 * half_vertical_acceleration)
                for sign in (-1, 1)
            ]
    elif abs(vertical_velocity) > 1e-9:
        roots = [-height_above_contact / vertical_velocity]
    when = min(
        (
            centre_time + root
            for root in roots
            if centre_time + root >= last_time - TINY
        ),
        default=last_time,
    )
    return float(np.clip(when, last_time, max(first_time_after_contact, last_time)))


def bounce_features(
    arc_before_contact, frame, times_after_contact, positions_after_contact
):
    features, column = np.zeros(len(BOUNCE_FEATURE_NAMES)), BOUNCE_COLUMNS
    features[column["how_many_frames_after"]] = len(times_after_contact)
    features[column["has_bounce"]] = 1.0
    if arc_before_contact is None or len(times_after_contact) < 2:
        features[column["too_few_frames_after_bounce"]] = 1.0
        return features
    when_the_ball_hit = impact_time(arc_before_contact, times_after_contact[0])
    velocity_before = velocity_of_arc_at(arc_before_contact, when_the_ball_hit)
    time_since_impact = times_after_contact - when_the_ball_hit
    positions_without_gravity = positions_after_contact.copy()
    positions_without_gravity[:, 2] += GRAVITY / 2 * time_since_impact**2
    coefficients, _ = fit_polynomial_per_axis(
        time_since_impact, positions_without_gravity, 1, 0.0
    )
    velocity_after = coefficients[1]
    features[column["velocity_before"]] = frame @ velocity_before
    features[column["velocity_after"]] = frame @ velocity_after
    features[column["velocity_change"]] = frame @ (velocity_after - velocity_before)
    features[column["restitution"]] = (
        abs(velocity_after[2] / velocity_before[2])
        if abs(velocity_before[2]) > 1e-6
        else 0.0
    )
    features[column["impact_gap"]] = when_the_ball_hit - arc_before_contact["last_time"]
    return features


def frames_of_packed_trajectory(shot_type, direction, trajectory, level):
    sample_times, positions, bounce_times = (
        trajectory["sample_times"],
        trajectory["positions"],
        trajectory["bounce_times"],
    )
    contact_sample = first_contact_sample(sample_times, positions, bounce_times)
    off_table_sample = first_sample_off_the_table(positions, contact_sample)
    flight_end = free_flight_end(sample_times, positions, bounce_times)
    last_free_flight_time = sample_times[flight_end - 1] if flight_end > 0 else -np.inf
    reported_times, true_times, frame_positions = what_the_sensor_sees(
        sample_times,
        positions,
        contact_sample,
        off_table_sample,
        level,
        np.random.default_rng(
            seed_for(level, shot_type, direction, trajectory["trajectory_id"])
        ),
    )

    in_w2 = true_times <= last_free_flight_time + TINY
    in_w1 = in_w2 & (true_times - sample_times[0] < W1_LENGTH - TINY)
    if off_table_sample < len(sample_times):
        after_contact = (true_times >= sample_times[off_table_sample] - TINY) & (
            true_times <= sample_times[contact_sample] + AFTER_CONTACT_LENGTH + TINY
        )
    else:
        after_contact = np.zeros(len(true_times), bool)
    return dict(
        reported_times=reported_times - sample_times[0],
        frame_positions=frame_positions,
        in_w1=in_w1,
        in_w2=in_w2,
        after_contact=after_contact,
        in_last_of_flight=in_w2
        & (true_times >= last_free_flight_time - BEFORE_CONTACT_FIT_LENGTH - TINY),
        has_bounce=len(bounce_times) > 0,
    )


def features_of_frames(frames):
    times, positions = frames["reported_times"], frames["frame_positions"]
    features_per_window, fits = {}, {}
    for window, in_window in [("W1", frames["in_w1"]), ("W2", frames["in_w2"])]:
        arc = fit_arc(times[in_window], positions[in_window])
        frame = estimated_ball_frame(arc)
        first_frame_time = times[in_window][0] if in_window.any() else 0.0
        features_per_window[window] = flight_features(
            arc, frame, int(in_window.sum()), first_frame_time
        )
        fits[window] = (arc, frame)
    in_w1 = frames["in_w1"]
    launch = launch_features(*fits["W1"], positions[in_w1][0] if in_w1.any() else None)
    w2_arc, w2_frame = fits["W2"]
    if frames["has_bounce"]:
        near_the_contact, after_contact = (
            frames["in_last_of_flight"],
            frames["after_contact"],
        )
        arc_before_contact = (
            fit_arc(times[near_the_contact], positions[near_the_contact])
            if near_the_contact.sum() >= 3
            else w2_arc
        )
        w3_bounce_features = bounce_features(
            arc_before_contact, w2_frame, times[after_contact], positions[after_contact]
        )
    else:
        w3_bounce_features = np.zeros(len(BOUNCE_FEATURE_NAMES))
    features_per_window["W3"] = np.concatenate(
        [features_per_window["W2"], w3_bounce_features]
    )
    return features_per_window, launch


def cell_path(window, level):
    return cache_path(f"cell_{window}_{level}.npz")


def load_cell(window, level):
    return load_arrays(cell_path(window, level))
