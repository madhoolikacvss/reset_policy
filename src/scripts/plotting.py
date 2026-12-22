from pathlib import Path
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Run this script from the repository root, or change DATA_DIR.
DATA_DIR = Path("C:\\Users\\madho\\OneDrive - UC San Diego\\Desktop\\ys_lab\\sac_sim\\reset_policy\\src\\logs\\sac")
SUMMARY_CSV = DATA_DIR / "sac_episodes.csv"
MOTOR_DIR = DATA_DIR / "motor_logs_sac"
OUTPUT_DIR = DATA_DIR / "reward_analysis_plots"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Select a relative episode for the detailed trajectory plots.
# Relative episode 1 is the first row in sac_episodes.csv.
DETAIL_EPISODE = 1

episodes = pd.read_csv(SUMMARY_CSV).reset_index(drop=True)
episodes["relative_episode"] = np.arange(1, len(episodes) + 1)

# Match summary episode ID N to motor log episode_(N+1).
# This accounts for the one-count offset in these files.
motor_files = []
for episode_id in episodes["episode"]:
    motor_path = MOTOR_DIR / f"episode_{int(episode_id) + 1:04d}_motors.csv"
    if not motor_path.exists():
        raise FileNotFoundError(f"Missing motor log: {motor_path}")
    motor_files.append(motor_path)

# Check that each matched motor log agrees with its episode summary.
for row, motor_path in zip(episodes.itertuples(index=False), motor_files):
    motor = pd.read_csv(motor_path)
    if len(motor) != int(row.steps):
        raise ValueError(
            f"{motor_path.name}: found {len(motor)} rows, expected {row.steps}"
        )
    if not np.isclose(
        motor["dist_to_goal"].iloc[-1],
        row.final_distance_to_goal,
        atol=1e-6,
    ):
        raise ValueError(f"Final distance mismatch in {motor_path.name}")

# Success is the environment's 3 cm threshold.
episodes["success_3cm"] = episodes["final_distance_to_goal"] < 0.03
episodes["within_5cm"] = episodes["final_distance_to_goal"] <= 0.05
episodes["within_10cm"] = episodes["final_distance_to_goal"] <= 0.10

n_episodes = len(episodes)
last_10_percent_count = math.ceil(0.10 * n_episodes)
last_10_percent = episodes.tail(last_10_percent_count)

print(f"Episodes analyzed: {n_episodes}")
print(
    f"3 cm successes: {episodes['success_3cm'].sum()} "
    f"({100 * episodes['success_3cm'].mean():.1f}%)"
)
print(
    f"Final position within 5 cm: {episodes['within_5cm'].sum()} "
    f"({100 * episodes['within_5cm'].mean():.1f}%)"
)
print(
    f"Final position within 10 cm: {episodes['within_10cm'].sum()} "
    f"({100 * episodes['within_10cm'].mean():.1f}%)"
)
print(
    f"Last 10% ({last_10_percent_count} episodes, relative episodes "
    f"{last_10_percent.relative_episode.iloc[0]}–{last_10_percent.relative_episode.iloc[-1]}):"
)
print(
    f"  3 cm successes: {last_10_percent['success_3cm'].sum()} "
    f"({100 * last_10_percent['success_3cm'].mean():.1f}%)"
)
print(
    f"  Within 5 cm: {last_10_percent['within_5cm'].sum()} "
    f"({100 * last_10_percent['within_5cm'].mean():.1f}%)"
)
print(
    f"  Within 10 cm: {last_10_percent['within_10cm'].sum()} "
    f"({100 * last_10_percent['within_10cm'].mean():.1f}%)"
)

# Plot final distance and success/proximity over relative episode order.
fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True, constrained_layout=True)

x = episodes["relative_episode"]
distance_cm = 100 * episodes["final_distance_to_goal"]

axes[0].plot(x, distance_cm, color="tab:blue", linewidth=1.5, label="Final distance")
axes[0].axhline(3.0, color="tab:red", linestyle="--", label="3 cm success boundary")
axes[0].axhline(5, color="tab:orange", linestyle=":", label="5 cm")
axes[0].axhline(10, color="tab:green", linestyle=":", label="10 cm")
axes[0].set_ylabel("Final distance to goal (cm)")
axes[0].set_title("Real SAC training performance by relative episode")
axes[0].grid(alpha=0.25)
axes[0].legend()

window = max(1, round(n_episodes * 0.05))
for column, label, color in [
    ("success_3cm", "Within 3 cm", "tab:red"),
    ("within_5cm", "Within 5 cm", "tab:orange"),
    ("within_10cm", "Within 10 cm", "tab:green"),
]:
    rolling_rate = 100 * episodes[column].rolling(window, min_periods=1).mean()
    axes[1].plot(x, rolling_rate, color=color, label=label)

axes[1].set_xlabel("Relative episode (CSV row order)")
axes[1].set_ylabel(f"Rolling rate (%) — {window} episodes")
axes[1].set_ylim(0, 100)
axes[1].grid(alpha=0.25)
axes[1].legend()

fig.savefig(OUTPUT_DIR / "overall_performance.png", dpi=160)
plt.close(fig)

# Plot the cube trajectory and goal distance for one selected episode.
if not 1 <= DETAIL_EPISODE <= n_episodes:
    raise ValueError(f"DETAIL_EPISODE must be between 1 and {n_episodes}")

detail_index = DETAIL_EPISODE - 1
detail_row = episodes.iloc[detail_index]
detail_path = motor_files[detail_index]
detail = pd.read_csv(detail_path)

goal_x = float(detail_row["goal_x"])
goal_y = float(detail_row["goal_y"])

fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)

axes[0].plot(detail["cube_y"], detail["cube_x"], color="tab:blue", linewidth=1.5)
axes[0].scatter(detail["cube_y"].iloc[0], detail["cube_x"].iloc[0],
                color="tab:green", label="Start", zorder=3)
axes[0].scatter(detail["cube_y"].iloc[-1], detail["cube_x"].iloc[-1],
                color="tab:red", label="Final position", zorder=3)
axes[0].scatter(goal_y, goal_x, color="black", marker="*", s=120, label="Goal", zorder=4)
axes[0].set_xlabel("Y (m)")
axes[0].set_ylabel("X (m)")
axes[0].set_title(f"Relative episode {DETAIL_EPISODE}: cube path")
axes[0].set_aspect("equal")
axes[0].set_xlim(-0.905, 0)
axes[0].set_ylim(-0.605, 0)
axes[0].grid(alpha=0.25)
axes[0].legend()

axes[1].plot(detail["step"], 100 * detail["dist_to_goal"], color="tab:blue")
axes[1].axhline(3.0, color="tab:red", linestyle="--", label="3 cm success boundary")
axes[1].axhline(5, color="tab:orange", linestyle=":", label="5 cm")
axes[1].axhline(10, color="tab:green", linestyle=":", label="10 cm")
axes[1].set_xlabel("Step")
axes[1].set_ylabel("Distance to goal (cm)")
axes[1].set_title(
    f"Final distance: {100 * detail_row['final_distance_to_goal']:.2f} cm"
)
axes[1].grid(alpha=0.25)
axes[1].legend()

fig.savefig(OUTPUT_DIR / f"episode_{DETAIL_EPISODE:04d}_trajectory.png", dpi=160)
plt.close(fig)

print(f"Plots saved in: {OUTPUT_DIR}")