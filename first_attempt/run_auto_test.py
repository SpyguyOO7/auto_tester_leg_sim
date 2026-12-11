import os
import numpy as np

from excitation_controller import compute_pd_torques, compute_reference_trajectory
from leg_dynamics import (
    compute_base_parameters,
    compute_total_energy,
    step_rk4,
)
from system_identification import identify_base_parameters
from visualize_leg import save_diagnostic_plots, save_leg_animation


def verify_energy_conservation(base_parameters):
    state = np.array([0.8, 0.5, 0.0, 0.0], dtype=float)
    zero_damping_parameters = base_parameters.copy()
    zero_damping_parameters[5] = 0.0
    zero_damping_parameters[6] = 0.0
    zero_damping_parameters[7] = 0.0
    zero_damping_parameters[8] = 0.0

    zero_torques = np.array([0.0, 0.0], dtype=float)
    initial_energy = compute_total_energy(state, zero_damping_parameters)
    max_energy_drift = 0.0

    for _ in range(2000):
        state = step_rk4(state, zero_torques, 0.002, zero_damping_parameters)
        current_energy = compute_total_energy(state, zero_damping_parameters)
        drift = abs(current_energy - initial_energy)
        if drift > max_energy_drift:
            max_energy_drift = drift

    print(f"Energy conservation check max drift: {max_energy_drift:.2e} J")


def add_sensor_noise(angles_history, torques_history, seed=42):
    rng = np.random.default_rng(seed)

    encoder_step = (2.0 * np.pi) / 4096.0
    angle_noise = rng.normal(0.0, 0.001, size=angles_history.shape)
    measured_angles = np.round((angles_history + angle_noise) / encoder_step) * encoder_step

    torque_noise = rng.normal(0.0, 0.15, size=torques_history.shape)
    measured_torques = torques_history + torque_noise
    return measured_angles, measured_torques


def main():
    length_1 = 0.40
    length_2 = 0.35
    true_parameters = compute_base_parameters(
        mass_1=2.5,
        mass_2=1.5,
        length_1=length_1,
        center_of_mass_1=0.20,
        center_of_mass_2=0.175,
        inertia_1=0.04,
        inertia_2=0.02,
        damping_1=0.15,
        damping_2=0.08,
        coulomb_1=0.25,
        coulomb_2=0.15,
    )

    verify_energy_conservation(true_parameters)

    timestep = 0.002
    duration = 6.0
    step_count = int(duration / timestep)

    state = np.array([0.0, 0.5, 0.0, 0.0], dtype=float)
    time_history = np.zeros(step_count, dtype=float)
    angles_history = np.zeros((step_count, 2), dtype=float)
    torques_history = np.zeros((step_count, 2), dtype=float)
    reference_angles_history = np.zeros((step_count, 2), dtype=float)

    for step_index in range(step_count):
        time_seconds = step_index * timestep
        reference_angles, reference_velocities = compute_reference_trajectory(time_seconds)
        torques = compute_pd_torques(state, reference_angles, reference_velocities)
        torques = np.clip(torques, -25.0, 25.0)

        time_history[step_index] = time_seconds
        angles_history[step_index] = state[0:2]
        torques_history[step_index] = torques
        reference_angles_history[step_index] = reference_angles

        state = step_rk4(state, torques, timestep, true_parameters)

    measured_angles, measured_torques = add_sensor_noise(angles_history, torques_history)

    estimated_parameters, condition_number, predicted_torques = identify_base_parameters(
        measured_angles,
        measured_torques,
        timestep,
    )

    print(f"Regressor condition number: {condition_number:.2f}")
    parameter_names = ["p1", "p2", "p3", "p4", "p5", "b1", "b2", "fc1", "fc2"]
    for index in range(len(parameter_names)):
        true_value = true_parameters[index]
        estimated_value = estimated_parameters[index]
        error_percent = 100.0 * abs(estimated_value - true_value) / abs(true_value)
        print(f"{parameter_names[index]}: true={true_value:.6f}, est={estimated_value:.6f}, err={error_percent:.2f}%")

    torque_rmse = float(np.sqrt(np.mean((torques_history - predicted_torques) ** 2)))
    print(f"Torque RMSE (vs true applied): {torque_rmse:.4f} N*m")

    output_directory = os.path.dirname(os.path.abspath(__file__))
    plot_path = os.path.join(output_directory, "diagnostic_plots.png")
    animation_path = os.path.join(output_directory, "leg_animation.gif")

    save_diagnostic_plots(
        time_history,
        measured_angles,
        reference_angles_history,
        measured_torques,
        predicted_torques,
        true_parameters,
        estimated_parameters,
        condition_number,
        plot_path,
    )
    save_leg_animation(time_history, angles_history, length_1, length_2, animation_path)
    print(f"Saved {plot_path} and {animation_path}")


if __name__ == "__main__":
    main()
