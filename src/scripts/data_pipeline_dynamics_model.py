# scripts/check_dynamics_data.py
from pathlib import Path
import pandas as pd
import numpy as np

MOTOR_LOG_DIR = Path(__file__).resolve().parents[1] / "logs" / "sac" / "motor_logs_sac"

def read_motor_log(path):
    return pd.read_csv(path).rename(columns={
        f"action_m{old}": f"action_m{new}"
        for old, new in ((16, 4), (17, 3), (18, 1), (19, 2))
    })


files = sorted(MOTOR_LOG_DIR.glob("episode_*_motors.csv"))
print(f"Found {len(files)} episodes")

# Inspect first file
df = read_motor_log(files[0])
print(f"\nColumns: {list(df.columns)}")
print(f"Rows: {len(df)}")

# Verify transition construction
n_transitions = 0
n_skipped = 0
for t in range(len(df) - 1):
    s_t = df.iloc[t][["cube_x", "cube_y",
                       "action_m1", "action_m2", "action_m3", "action_m4"]].to_numpy(dtype=np.float32)
    cube_next = df.iloc[t + 1][["cube_x", "cube_y"]].to_numpy(dtype=np.float32)
    cube_t = df.iloc[t][["cube_x", "cube_y"]].to_numpy(dtype=np.float32)
    delta = cube_next - cube_t

    if not (np.isfinite(s_t).all() and np.isfinite(delta).all()):
        n_skipped += 1
        continue
    n_transitions += 1

    if t < 5:
        print(f"  t={t}: cube_t={cube_t}, action={s_t[2:]}, delta={delta * 1000} mm")

print(f"\nTransitions: {n_transitions}  (skipped {n_skipped} for NaN)")

# Aggregate across all files
total_trans = 0
total_skip = 0
for f in files:
    df = read_motor_log(f)
    for t in range(len(df) - 1):
        s_t = df.iloc[t][["cube_x", "cube_y",
                           "action_m1", "action_m2", "action_m3", "action_m4"]].to_numpy(dtype=np.float32)
        cube_next = df.iloc[t + 1][["cube_x", "cube_y"]].to_numpy(dtype=np.float32)
        cube_t = df.iloc[t][["cube_x", "cube_y"]].to_numpy(dtype=np.float32)
        delta = cube_next - cube_t
        if not (np.isfinite(s_t).all() and np.isfinite(delta).all()):
            total_skip += 1
        else:
            total_trans += 1

print(f"\nTotal across all episodes:")
print(f"  Transitions: {total_trans}")
print(f"  Skipped for NaN: {total_skip}")
print(f"  Expected (152 episodes × ~399 transitions ≈ 60648): {152 * 399}")