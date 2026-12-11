import numpy as np

GRAVITY = 9.81


def compute_base_parameters(
    mass_1,
    mass_2,
    length_1,
    center_of_mass_1,
    center_of_mass_2,
    inertia_1,
    inertia_2,
    damping_1,
    damping_2,
    coulomb_1=0.0,
    coulomb_2=0.0,
):
    parameter_1 = inertia_1 + mass_1 * center_of_mass_1**2 + mass_2 * length_1**2
    parameter_2 = inertia_2 + mass_2 * center_of_mass_2**2
    parameter_3 = mass_2 * length_1 * center_of_mass_2
    parameter_4 = mass_1 * center_of_mass_1 + mass_2 * length_1
    parameter_5 = mass_2 * center_of_mass_2
    return np.array(
        [
            parameter_1,
            parameter_2,
            parameter_3,
            parameter_4,
            parameter_5,
            damping_1,
            damping_2,
            coulomb_1,
            coulomb_2,
        ],
        dtype=float,
    )


def compute_mass_matrix(knee_angle, base_parameters):
    parameter_1, parameter_2, parameter_3 = base_parameters[0], base_parameters[1], base_parameters[2]
    cosine_knee = np.cos(knee_angle)
    hip_inertia = parameter_1 + parameter_2 + 2.0 * parameter_3 * cosine_knee
    coupling_inertia = parameter_2 + parameter_3 * cosine_knee
    knee_inertia = parameter_2
    return np.array(
        [
            [hip_inertia, coupling_inertia],
            [coupling_inertia, knee_inertia],
        ],
        dtype=float,
    )


def compute_joint_accelerations(state, torques, base_parameters):
    hip_angle, knee_angle, hip_velocity, knee_velocity = state
    parameter_3 = base_parameters[2]
    parameter_4 = base_parameters[3]
    parameter_5 = base_parameters[4]
    damping_1 = base_parameters[5]
    damping_2 = base_parameters[6]
    coulomb_1 = base_parameters[7]
    coulomb_2 = base_parameters[8]

    mass_matrix = compute_mass_matrix(knee_angle, base_parameters)

    sine_knee = np.sin(knee_angle)
    coriolis_hip = -parameter_3 * sine_knee * (2.0 * hip_velocity * knee_velocity + knee_velocity**2)
    coriolis_knee = parameter_3 * sine_knee * (hip_velocity**2)
    coriolis_vector = np.array([coriolis_hip, coriolis_knee], dtype=float)

    gravity_hip = parameter_4 * GRAVITY * np.sin(hip_angle) + parameter_5 * GRAVITY * np.sin(hip_angle + knee_angle)
    gravity_knee = parameter_5 * GRAVITY * np.sin(hip_angle + knee_angle)
    gravity_vector = np.array([gravity_hip, gravity_knee], dtype=float)

    damping_vector = np.array([damping_1 * hip_velocity, damping_2 * knee_velocity], dtype=float)
    coulomb_vector = np.array(
        [coulomb_1 * np.sign(hip_velocity), coulomb_2 * np.sign(knee_velocity)],
        dtype=float,
    )

    net_torque = torques - coriolis_vector - gravity_vector - damping_vector - coulomb_vector
    return np.linalg.solve(mass_matrix, net_torque)


def compute_state_derivative(state, torques, base_parameters):
    accelerations = compute_joint_accelerations(state, torques, base_parameters)
    return np.array([state[2], state[3], accelerations[0], accelerations[1]], dtype=float)


def step_rk4(state, torques, timestep, base_parameters):
    slope_1 = compute_state_derivative(state, torques, base_parameters)
    slope_2 = compute_state_derivative(state + 0.5 * timestep * slope_1, torques, base_parameters)
    slope_3 = compute_state_derivative(state + 0.5 * timestep * slope_2, torques, base_parameters)
    slope_4 = compute_state_derivative(state + timestep * slope_3, torques, base_parameters)
    return state + (timestep / 6.0) * (slope_1 + 2.0 * slope_2 + 2.0 * slope_3 + slope_4)


def compute_total_energy(state, base_parameters):
    hip_angle, knee_angle, hip_velocity, knee_velocity = state
    parameter_4, parameter_5 = base_parameters[3], base_parameters[4]
    mass_matrix = compute_mass_matrix(knee_angle, base_parameters)
    velocities = np.array([hip_velocity, knee_velocity], dtype=float)
    kinetic_energy = 0.5 * float(velocities @ mass_matrix @ velocities)
    potential_energy = -GRAVITY * (parameter_4 * np.cos(hip_angle) + parameter_5 * np.cos(hip_angle + knee_angle))
    return kinetic_energy + potential_energy
