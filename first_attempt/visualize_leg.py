import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter


def save_diagnostic_plots(
    time_history,
    angles_history,
    reference_angles_history,
    torques_history,
    predicted_torques,
    true_parameters,
    estimated_parameters,
    condition_number,
    output_path,
):
    figure, axes = plt.subplots(3, 1, figsize=(10, 10))

    axes[0].plot(time_history, angles_history[:, 0], label="Hip actual")
    axes[0].plot(time_history, reference_angles_history[:, 0], "--", label="Hip reference")
    axes[0].plot(time_history, angles_history[:, 1], label="Knee actual")
    axes[0].plot(time_history, reference_angles_history[:, 1], "--", label="Knee reference")
    axes[0].set_ylabel("Angle (rad)")
    axes[0].set_title("Joint Trajectories")
    axes[0].legend(loc="upper right")
    axes[0].grid(True)

    axes[1].plot(time_history, torques_history[:, 0], alpha=0.5, label="Hip measured")
    axes[1].plot(time_history, predicted_torques[:, 0], "--", label="Hip predicted")
    axes[1].plot(time_history, torques_history[:, 1], alpha=0.5, label="Knee measured")
    axes[1].plot(time_history, predicted_torques[:, 1], "--", label="Knee predicted")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Torque (N*m)")
    axes[1].set_title("Measured vs. Predicted Torques")
    axes[1].legend(loc="upper right")
    axes[1].grid(True)

    parameter_names = ["p1", "p2", "p3", "p4", "p5", "b1", "b2", "fc1", "fc2"]
    positions = np.arange(len(parameter_names))
    bar_width = 0.35
    axes[2].bar(positions - bar_width / 2.0, true_parameters, bar_width, label="True")
    axes[2].bar(positions + bar_width / 2.0, estimated_parameters, bar_width, label="Estimated")
    axes[2].set_xticks(positions)
    axes[2].set_xticklabels(parameter_names)
    axes[2].set_ylabel("Value")
    axes[2].set_title(f"Base Parameter Recovery (cond(W) = {condition_number:.2f})")
    axes[2].legend(loc="upper right")
    axes[2].grid(True, axis="y")

    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def save_leg_animation(time_history, angles_history, length_1, length_2, output_path):
    stride = 10
    sampled_times = time_history[::stride]
    sampled_angles = angles_history[::stride]

    figure, axis = plt.subplots(figsize=(5, 5))
    total_reach = length_1 + length_2 + 0.1
    axis.set_xlim(-total_reach, total_reach)
    axis.set_ylim(-total_reach, total_reach)
    axis.set_aspect("equal")
    axis.grid(True)
    axis.set_title("2-Link Leg Motion")

    leg_line, = axis.plot([], [], "o-", linewidth=3, markersize=8)
    time_text = axis.text(0.05, 0.92, "", transform=axis.transAxes)

    def update_frame(frame_index):
        hip_angle, knee_angle = sampled_angles[frame_index]
        knee_x = length_1 * np.sin(hip_angle)
        knee_y = -length_1 * np.cos(hip_angle)
        foot_x = knee_x + length_2 * np.sin(hip_angle + knee_angle)
        foot_y = knee_y - length_2 * np.cos(hip_angle + knee_angle)

        leg_line.set_data([0.0, knee_x, foot_x], [0.0, knee_y, foot_y])
        time_text.set_text(f"t = {sampled_times[frame_index]:.2f} s")
        return leg_line, time_text

    animation = FuncAnimation(
        figure,
        update_frame,
        frames=len(sampled_times),
        interval=20,
        blit=True,
    )
    animation.save(output_path, writer=PillowWriter(fps=30))
    plt.close(figure)
