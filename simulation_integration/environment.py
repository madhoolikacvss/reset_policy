"""XL330 training environment plus a historical V4 comparison adapter; no hardware I/O."""
import numpy as np
import mujoco
from motor_dynamics import XL330Adapter, normalize, BOARD_LOW, BOARD_HIGH
from config import SIMULATOR, GOAL_LOW, GOAL_HIGH, TrainingConfig

from v4_noelastic_unchanged import sim_core as core
from v4_noelastic_unchanged.params import load_params

def normalize_goal(raw):
    return normalize(raw)

def distance_reward(achieved, desired, cfg):
    distance = float(np.linalg.norm(np.asarray(achieved) - np.asarray(desired)))
    success = distance <= cfg.success_threshold
    # A successful transition ends the episode with zero reward.
    return (0.0 if success else -float(np.log1p(cfg.distance_scale * distance))), success

class SimulatorAdapter:
    """Historical V4 playback only; ResetPolicyEnv uses XL330Adapter instead.

    Preserves V4's freely paying-out idle cables for old comparisons. Do not use
    this adapter to represent torque-enabled mode-4 holding during training.
    """
    def __init__(self, params_path=None):
        self.p = load_params(params_path or SIMULATOR / 'params.yaml')
        if self.p.force_mode == 'current':
            raise ValueError('Current-driven physics needs hardware observations; use the calibrated saturating model.')
        self.model = mujoco.MjModel.from_xml_string(core._make_xml(self.p))
        self.model.dof_damping[:2] = self.p.damping
        self.data = mujoco.MjData(self.model)
        self.bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'cube')
        self.scales = np.array([getattr(self.p, 'force_scale_' + m) for m in core.MOTORS])
        self.substeps = max(1, int(round(self.p.row_dt / core.PHYSICS_DT)))
        self.pull_steps = max(1, int(round(self.p.pull_fraction * self.substeps)))

    def reset(self, start_norm):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:3] = [*core.norm_to_board(start_norm), 0.0]
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.lengths = core._string_lengths(self.data.qpos[:2], self.p) + self.p.slack_initial
        self.history = []
        self.off_board_rows = 0

    @property
    def position_norm(self):
        return core.board_to_norm(self.data.qpos[:2]).copy()

    def step(self, action):
        self.history.append(np.asarray(action, dtype=float).copy())
        # Only lag+1 past/current actions are needed; never read recorded future states.
        actions = np.asarray(self.history[-(self.p.motor_lag_rows + 1):])
        dummy = np.zeros((len(actions), 2))
        ep = core.Episode('online', dummy, dummy, actions, np.zeros_like(actions))
        activation = core.compute_activation(ep, self.p)[-1]
        hit = False
        for s in range(self.substeps):
            if self.p.string_model == 'slack':
                f4 = core._slack_forces(action, activation, self.data.qpos[:2],
                                       self.lengths, self.scales, self.p, s < self.pull_steps)
            elif s < self.pull_steps:
                f4 = core._motor_forces(activation, self.data.qpos[:2], self.scales, self.p)
            else:
                f4 = np.zeros((4, 2))
            self.data.xfrc_applied[self.bid, :] = 0.0
            self.data.xfrc_applied[self.bid, :2] = f4.sum(axis=0)
            mujoco.mj_step(self.model, self.data)
            for ax, half in ((0, core.HALF_X), (1, core.HALF_Y)):
                if abs(self.data.qpos[ax]) > half:
                    self.data.qpos[ax] = np.sign(self.data.qpos[ax]) * half
                    self.data.qvel[ax] = 0.0
                    hit = True
        self.off_board_rows += int(hit)
        return self.position_norm, hit

class ResetPolicyEnv:
    def __init__(self, cfg=None, params_path=None):
        self.cfg = cfg or TrainingConfig()
        self.sim = XL330Adapter(params_path or SIMULATOR / "params.yaml",
                                self.cfg.legacy_anchor_order, self.cfg.dynamics)
        self.rng = np.random.default_rng(self.cfg.seed)

    def observation(self):
        return np.concatenate((self.sim.position_norm, normalize_goal(self.goal_position))).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        options = options or {}
        # Sample x and y independently, uniformly over the full board each episode.
        self.goal_position = (np.asarray(options['goal'], dtype=float) if 'goal' in options
                              else self.rng.uniform(BOARD_LOW+self.cfg.dynamics.clearance_m,
                                                    BOARD_HIGH-self.cfg.dynamics.clearance_m))
        # Independent interior starts; no logged trajectories or future observations.
        if self.goal_position.shape != (2,) or not np.isfinite(self.goal_position).all() or np.any(
                (self.goal_position < BOARD_LOW+self.cfg.dynamics.clearance_m) |
                (self.goal_position > BOARD_HIGH-self.cfg.dynamics.clearance_m)):
            raise ValueError('Goal must lie inside the control area')
        start = options.get('start_norm')
        if start is None:
            start = normalize_goal(self.rng.uniform(BOARD_LOW+self.cfg.dynamics.clearance_m,
                                                   BOARD_HIGH-self.cfg.dynamics.clearance_m))
        self.sim.reset(start, self.rng)
        self.step_count = 0
        return self.observation(), {'goal_position': self.goal_position.copy(), 'physics': self.sim.episode_physics}

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (4,) or not np.isfinite(action).all() or np.any(np.abs(action) > 1):
            raise ValueError('Expected four finite actions in [-1, 1].')
        position, hit = self.sim.step(action)
        self.step_count += 1
        raw = self.sim.position_raw
        reward, success = distance_reward(raw, self.goal_position, self.cfg)
        success = success and not hit
        truncated = (self.step_count >= self.cfg.max_steps or hit) and not success
        info = dict(cube_position=raw, goal_position=self.goal_position.copy(),
                    distance_to_goal=float(np.linalg.norm(raw-self.goal_position)),
                    goal_reached=success, total_reward=reward,
                    distance_reward=reward, executed_actions=self.sim.encoder_delta / self.cfg.dynamics.max_step_ticks,
                    current_change_penalty=0., hardware_error_penalty=0., tension_penalty=0.,
                    safety_filtering_penalty=0., action_modified=False, hardware_error=False,
                    encoder_delta=self.sim.encoder_delta.copy(),
                    motor_position_ticks=self.sim.spools.position.copy(),
                    motor_target_ticks=self.sim.spools.target.copy(),
                    cable_length_m=self.sim.spools.lengths.copy(),
                    cable_slack_m=self.sim.spools.slack(self.sim.geometry()[0]),
                    cable_tension_n=self.sim.spools.tension.copy(),
                    cable_axial_stress_pa=self.sim.spools.axial_stress_pa.copy(),
                    off_board=hit, termination_reason='goal_reached' if success else 'control_boundary' if hit else 'max_steps' if truncated else '')
        return self.observation(), reward, success, truncated, info
