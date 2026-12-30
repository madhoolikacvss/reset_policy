"""Simulation-only configuration; importing this creates no directories."""
from dataclasses import dataclass, field
from pathlib import Path
from motor_dynamics import BOARD_LOW, BOARD_HIGH, MotorDynamicsConfig

ROOT = Path(__file__).resolve().parent
SIMULATOR = ROOT / 'v4_noelastic_unchanged'
# Physical board normalization, with the current 0.10 m movement clearance.
GOAL_LOW = tuple(BOARD_LOW + 0.10)
GOAL_HIGH = tuple(BOARD_HIGH - 0.10)

@dataclass
class TrainingConfig:
    # User-confirmed wiring: 18→1, 19→2, 17→3, 16→4.
    legacy_anchor_order: tuple = (18, 19, 17, 16)
    dynamics: MotorDynamicsConfig = field(default_factory=MotorDynamicsConfig)
    episodes: int = 50
    max_steps: int = 400
    seed: int = 42
    batch_size: int = 256
    warmup_steps: int = 5000
    her_k: int = 4
    device: str = 'cpu'
    torch_threads: int = 1
    success_threshold: float = 0.040
    distance_scale: float = 50.0  # Inverse of the 0.02 m scale in the log reward.
