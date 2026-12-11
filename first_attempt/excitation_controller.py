import numpy as np


def compute_reference_trajectory(time_seconds):
    hip_frequencies = [0.7, 1.3, 2.1]
    hip_amplitudes = [0.45, 0.25, 0.15]
    hip_phases = [0.0, 0.8, 1.7]

    knee_frequencies = [0.9, 1.6, 2.5]
    knee_amplitudes = [0.55, 0.30, 0.15]
    knee_phases = [0.4, 1.2, 2.3]

    hip_angle_reference = 0.0
    hip_velocity_reference = 0.0
    for index in range(len(hip_frequencies)):
        omega = 2.0 * np.pi * hip_frequencies[index]
        amplitude = hip_amplitudes[index]
        phase = hip_phases[index]
        hip_angle_reference += amplitude * np.sin(omega * time_seconds + phase)
        hip_velocity_reference += amplitude * omega * np.cos(omega * time_seconds + phase)

    knee_angle_reference = 0.5
    knee_velocity_reference = 0.0
    for index in range(len(knee_frequencies)):
        omega = 2.0 * np.pi * knee_frequencies[index]
        amplitude = knee_amplitudes[index]
        phase = knee_phases[index]
        knee_angle_reference += amplitude * np.sin(omega * time_seconds + phase)
        knee_velocity_reference += amplitude * omega * np.cos(omega * time_seconds + phase)

    reference_angles = np.array([hip_angle_reference, knee_angle_reference], dtype=float)
    reference_velocities = np.array([hip_velocity_reference, knee_velocity_reference], dtype=float)
    return reference_angles, reference_velocities


def compute_pd_torques(state, reference_angles, reference_velocities):
    proportional_gains = np.array([40.0, 25.0], dtype=float)
    derivative_gains = np.array([4.0, 2.5], dtype=float)

    current_angles = state[0:2]
    current_velocities = state[2:4]

    angle_error = reference_angles - current_angles
    velocity_error = reference_velocities - current_velocities
    return proportional_gains * angle_error + derivative_gains * velocity_error
