import numpy as np
from scipy.signal import butter, filtfilt

from leg_dynamics import GRAVITY


def build_single_regressor(angles, velocities, accelerations):
    hip_angle, knee_angle = angles
    hip_velocity, knee_velocity = velocities
    hip_acceleration, knee_acceleration = accelerations

    cosine_knee = np.cos(knee_angle)
    sine_knee = np.sin(knee_angle)
    gravity_hip = GRAVITY * np.sin(hip_angle)
    gravity_knee = GRAVITY * np.sin(hip_angle + knee_angle)

    row_1 = [
        hip_acceleration,
        hip_acceleration + knee_acceleration,
        (2.0 * hip_acceleration + knee_acceleration) * cosine_knee
        - (2.0 * hip_velocity * knee_velocity + knee_velocity**2) * sine_knee,
        gravity_hip,
        gravity_knee,
        hip_velocity,
        0.0,
        np.sign(hip_velocity),
        0.0,
    ]
    row_2 = [
        0.0,
        hip_acceleration + knee_acceleration,
        hip_acceleration * cosine_knee + (hip_velocity**2) * sine_knee,
        0.0,
        gravity_knee,
        0.0,
        knee_velocity,
        0.0,
        np.sign(knee_velocity),
    ]
    return np.array([row_1, row_2], dtype=float)


def lowpass_filter_columns(signal_array, timestep, cutoff_hz):
    sampling_frequency = 1.0 / timestep
    nyquist_frequency = 0.5 * sampling_frequency
    normalized_cutoff = cutoff_hz / nyquist_frequency
    filter_b, filter_a = butter(4, normalized_cutoff, btype="low")

    filtered = np.zeros_like(signal_array, dtype=float)
    for column_index in range(signal_array.shape[1]):
        filtered[:, column_index] = filtfilt(filter_b, filter_a, signal_array[:, column_index])
    return filtered


def identify_base_parameters(angles_history, torques_history, timestep, cutoff_hz=12.0, trim_samples=25):
    smoothed_angles = lowpass_filter_columns(angles_history, timestep, cutoff_hz)
    velocities_history = np.gradient(smoothed_angles, timestep, axis=0)
    accelerations_history = np.gradient(velocities_history, timestep, axis=0)

    hip_regressor_rows = []
    knee_regressor_rows = []

    sample_count = len(smoothed_angles)
    for index in range(sample_count):
        regressor_block = build_single_regressor(
            smoothed_angles[index],
            velocities_history[index],
            accelerations_history[index],
        )
        hip_regressor_rows.append(regressor_block[0])
        knee_regressor_rows.append(regressor_block[1])

    hip_regressor = lowpass_filter_columns(np.array(hip_regressor_rows, dtype=float), timestep, cutoff_hz)
    knee_regressor = lowpass_filter_columns(np.array(knee_regressor_rows, dtype=float), timestep, cutoff_hz)
    filtered_torques = lowpass_filter_columns(torques_history, timestep, cutoff_hz)

    start = trim_samples
    end = sample_count - trim_samples
    stacked_regressor = np.vstack([hip_regressor[start:end], knee_regressor[start:end]])
    stacked_torques = np.concatenate([filtered_torques[start:end, 0], filtered_torques[start:end, 1]])

    estimated_parameters, _, _, _ = np.linalg.lstsq(stacked_regressor, stacked_torques, rcond=None)
    condition_number = float(np.linalg.cond(stacked_regressor))

    raw_regressor_rows = []
    for index in range(sample_count):
        raw_block = build_single_regressor(
            smoothed_angles[index],
            velocities_history[index],
            accelerations_history[index],
        )
        raw_regressor_rows.append(raw_block[0])
        raw_regressor_rows.append(raw_block[1])
    predicted_torques = (np.array(raw_regressor_rows, dtype=float) @ estimated_parameters).reshape(-1, 2)

    return estimated_parameters, condition_number, predicted_torques
