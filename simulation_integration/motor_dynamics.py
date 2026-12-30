"""Reduced XL330/spool model. No hardware access; calibration remains provisional."""
from dataclasses import dataclass
from itertools import product
import numpy as np
import mujoco
from v4_noelastic_unchanged import sim_core as core
from v4_noelastic_unchanged.params import load_params

BOARD_LOW = np.array([-0.605, -0.905])
BOARD_HIGH = np.zeros(2)
BOARD_CENTER = (BOARD_LOW + BOARD_HIGH) / 2
BOARD_SIZE = BOARD_HIGH - BOARD_LOW
MOTOR_IDS = (1, 2, 3, 4)


def normalize(raw):
    return ((np.asarray(raw) - BOARD_LOW) / BOARD_SIZE).astype(np.float32)


@dataclass
class MotorDynamicsConfig:
    # XL330-M288-T datasheet ratings at the user-selected supply voltage.
    # Profile limits and servo gain remain configurable approximations.
    ticks_per_rev: int = 4096
    max_step_ticks: int = 150
    max_travel_ticks: int = 10000
    target_gap_reset_ticks: int = 500
    spool_radius_m: float = 0.020
    string_diameter_m: float = 0.00045
    supply_voltage_v: float = 5.0
    speed_ticks_s: float = 700.0
    acceleration_ticks_s2: float = 2800.0
    servo_gain_s: float = 12.0
    action_duration_s: float = 0.8
    physics_dt_s: float = 0.005
    clearance_m: float = 0.10
    randomize: bool = True
    friction_range: tuple = (0.10, 0.30)

    def validate(self):
        for name in ('ticks_per_rev', 'max_step_ticks', 'max_travel_ticks',
                     'target_gap_reset_ticks', 'spool_radius_m', 'speed_ticks_s',
                     'acceleration_ticks_s2', 'servo_gain_s', 'string_diameter_m',
                     'action_duration_s', 'physics_dt_s'):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be finite and positive')
        if not np.isfinite(self.clearance_m) or not 0 <= self.clearance_m < min(BOARD_SIZE)/2:
            raise ValueError('Invalid board clearance')
        if not np.isfinite(self.supply_voltage_v) or not 3.7 <= self.supply_voltage_v <= 6.0:
            raise ValueError('Supply voltage must be within the documented 3.7–6.0 V range')
        for name in ('friction_range',):
            lo, hi = getattr(self, name)
            if not np.isfinite([lo, hi]).all() or not 0 <= lo <= hi:
                raise ValueError(f'Invalid {name}')
        return self

    @property
    def rated_stall_torque_nm(self):
        # Interpolate only inside the published voltage range.
        return float(np.interp(self.supply_voltage_v, [3.7, 5.0, 6.0], [.42, .52, .60]))

    @property
    def no_load_speed_ticks_s(self):
        rpm = np.interp(self.supply_voltage_v, [3.7, 5.0, 6.0], [76., 103., 123.])
        return float(rpm*self.ticks_per_rev/60.)

    @property
    def string_area_m2(self):
        return float(np.pi*(self.string_diameter_m/2)**2)


class SpoolBank:
    """Torque-enabled mode-4 spools with unilateral, inextensible strings.

    Free cable length is persistent state, not reset to the geometric distance.
    Initial position/goal are both zero relative to the measured reset position.
    Torque stays enabled throughout steps, including zero actions.
    A release increases it even with a stationary object. A held motor does not
    take up slack. Only winding or increasing anchor-to-object distance does so.
    """
    def __init__(self, cfg, lengths):
        self.cfg = cfg.validate()
        self.m_per_tick = 2*np.pi*cfg.spool_radius_m/cfg.ticks_per_rev
        self.lengths = np.array(lengths, dtype=float).copy()
        self.position = np.zeros(4)
        self.target = np.zeros(4)
        self.velocity = np.zeros(4)
        self.tension = np.zeros(4)

    def command(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (4,) or not np.isfinite(action).all() or np.any(abs(action) > 1):
            raise ValueError('Expected four finite actions in [-1, 1]')
        delta = np.trunc(action * self.cfg.max_step_ticks).astype(int)
        stale = abs(self.target-self.position) > self.cfg.target_gap_reset_ticks
        self.target[stale] = np.trunc(self.position[stale])
        self.target = np.clip(self.target + delta, -self.cfg.max_travel_ticks, self.cfg.max_travel_ticks)
        return delta

    def prepare(self, dt):
        """Propose cable payout/take-up from the finite servo motion budget."""
        error = self.target-self.position
        limit = min(self.cfg.speed_ticks_s, self.cfg.no_load_speed_ticks_s)
        wanted = np.clip(self.cfg.servo_gain_s*error, -limit, limit)
        dv = self.cfg.acceleration_ticks_s2*dt
        velocity = self.velocity + np.clip(wanted-self.velocity, -dv, dv)
        velocity = np.where(velocity*error > 0, velocity, 0.)
        delta = np.sign(velocity)*np.minimum(abs(velocity)*dt, abs(error))
        self.proposed_lengths = np.maximum(self.lengths-delta*self.m_per_tick, 0.)
        # The profile speed limit is distinct from the motor's rated no-load
        # speed. Static holding has the full stall-torque ceiling available.
        speed_fraction = np.clip(np.maximum(delta/dt, 0.)/self.cfg.no_load_speed_ticks_s, 0., 1.)
        self.force_limit = self.cfg.rated_stall_torque_nm/self.cfg.spool_radius_m*(1-speed_fraction)
        return self.proposed_lengths.copy()

    def finish(self, distances, tension, dt):
        """Commit solved motion; only unresolved overload can backdrive a spool."""
        previous = self.lengths.copy()
        self.lengths = np.maximum(self.proposed_lengths, distances)
        actual_ticks = (previous-self.lengths)/self.m_per_tick
        self.position += actual_ticks
        self.velocity = actual_ticks/dt
        self.tension = np.asarray(tension).copy()

    def slack(self, distances):
        return np.maximum(self.lengths-distances, 0.)

    @property
    def axial_stress_pa(self):
        # Diagnostic only: no material/strength has been supplied, so diameter
        # does not imply elasticity, a breaking threshold, or bending stiffness.
        return self.tension/self.cfg.string_area_m2


class XL330Adapter:
    def __init__(self, params_path, legacy_anchor_order, cfg=None):
        # order[i] identifies the measured V4 anchor occupied by MOTOR_IDS[i].
        if legacy_anchor_order is None or sorted(legacy_anchor_order) != [16, 17, 18, 19]:
            raise ValueError('Provide legacy_anchor_order: V4 anchor IDs for current motors [1,2,3,4]')
        self.cfg = (cfg or MotorDynamicsConfig()).validate()
        self.p = load_params(params_path)
        self.order = np.asarray(legacy_anchor_order)-16
        old_center = np.array([(core.B.x_min+core.B.x_max)/2, (core.B.y_min+core.B.y_max)/2])
        self.anchors = core.anchors_for(self.p)[self.order] + old_center - BOARD_CENTER
        self.offsets = core.FACE_OFFSETS_XY[self.order]
        # Reuse V4's cube/contact definition but enlarge the physical board.
        xml = core._make_xml(self.p).replace(
            f'size="{core.HALF_X} {core.HALF_Y} {core.B.thickness / 2}"',
            f'size="{BOARD_SIZE[0]/2} {BOARD_SIZE[1]/2} {core.B.thickness / 2}"')
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.substeps = int(np.ceil(self.cfg.action_duration_s/self.cfg.physics_dt_s))
        self.dt = self.cfg.action_duration_s/self.substeps
        self.model.opt.timestep = self.dt
        self.model.dof_damping[:2] = self.p.damping
        self.data = mujoco.MjData(self.model)
        self.bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'cube')

    def geometry(self):
        d = self.anchors - (self.data.qpos[:2]+self.offsets)
        lengths = np.linalg.norm(d, axis=1)
        return lengths, d/np.maximum(lengths[:, None], 1e-9)

    @property
    def position_raw(self):
        return self.data.qpos[:2].copy()+BOARD_CENTER

    @property
    def position_norm(self):
        return normalize(self.position_raw)

    def reset(self, start_norm, rng=None):
        rng = rng if rng is not None else np.random.default_rng(0)
        start = np.asarray(start_norm, dtype=float)
        if start.shape != (2,) or not np.isfinite(start).all() or np.any((start < 0) | (start > 1)):
            raise ValueError('start_norm must be a finite point on the board')
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:2] = (start-.5)*BOARD_SIZE
        mujoco.mj_forward(self.model, self.data)
        cfg = self.cfg
        slack = np.zeros(4)  # Each episode starts just taut, without preload.
        friction = rng.uniform(*cfg.friction_range) if cfg.randomize else self.p.friction
        self.model.geom_friction[:, 0] = friction
        self.spools = SpoolBank(cfg, self.geometry()[0])
        self.episode_physics = dict(slack_m=slack.tolist(), friction=float(friction),
                                    operating_mode=4, torque_enabled=[True]*4,
                                    supply_voltage_v=cfg.supply_voltage_v,
                                    rated_stall_torque_nm=cfg.rated_stall_torque_nm,
                                    spool_radius_m=cfg.spool_radius_m,
                                    string_diameter_m=cfg.string_diameter_m)
        self.off_board_rows = 0

    @staticmethod
    def _bounded_impulses(directions, excess, cap, dt_over_mass):
        """Solve the four-variable linearized cable dual with box constraints.

        Enumerating 3^4 active sets handles incompatible simultaneous winding
        requests: some motors stall at their torque ceiling instead of silently
        paying out because an iterative constraint solver stopped early.
        """
        matrix = dt_over_mass*(directions @ directions.T)
        tolerance = 1e-10
        for state in product((0, 1, 2), repeat=4):  # lower bound, free, upper bound
            state = np.asarray(state)
            free = np.flatnonzero(state == 1)
            impulse = np.where(state == 2, cap, 0.)
            if free.size:
                rhs = (excess-matrix@impulse)[free]
                impulse[free] = np.linalg.lstsq(matrix[np.ix_(free, free)], rhs, rcond=None)[0]
            if np.any(impulse < -tolerance) or np.any(impulse > cap+tolerance):
                continue
            gradient = matrix@impulse-excess
            if (np.any(gradient[state == 0] < -tolerance) or
                    np.any(abs(gradient[free]) > tolerance) or
                    np.any(gradient[state == 2] > tolerance)):
                continue
            return np.clip(impulse, 0., cap)
        raise RuntimeError('Cable impulse solve did not satisfy complementarity')

    def _solve_cables(self):
        """Projected cable impulses, bounded by the motor torque envelope.

        Solve all four unilateral constraints together after free/contact motion.
        No force when distance < paid-out length; no compression or elastic
        energy. Passive held cables resist lengthening even at zero target error.
        """
        mass = float(self.model.body_mass[self.bid])
        cap = self.spools.force_limit*self.dt
        original_xy = self.data.qpos[:2].copy()
        distances, directions = self.geometry()
        impulse = self._bounded_impulses(directions,
                    distances-self.spools.proposed_lengths, cap, self.dt/mass)
        self.data.qpos[:2] += directions.T@impulse*(self.dt/mass)
        # Refine the small geometric nonlinearity after the linearized solve.
        for _ in range(80):
            largest_change = 0.
            for i in range(4):
                vector = self.anchors[i]-(self.data.qpos[:2]+self.offsets[i])
                distance = np.linalg.norm(vector)
                direction = vector/max(distance, 1e-12)
                excess = distance-self.spools.proposed_lengths[i]
                updated = np.clip(impulse[i]+excess*mass/self.dt, 0., cap[i])
                change = updated-impulse[i]
                self.data.qpos[:2] += direction*(change*self.dt/mass)
                impulse[i] = updated
                largest_change = max(largest_change, abs(change))
            if largest_change < 1e-10:
                break
        self.data.qvel[:2] += (self.data.qpos[:2]-original_xy)/self.dt
        return impulse/self.dt

    def step(self, action):
        self.encoder_delta = self.spools.command(action)
        hit = False
        for _ in range(self.substeps):
            self.spools.prepare(self.dt)
            self.data.xfrc_applied[self.bid, :] = 0
            mujoco.mj_step(self.model, self.data)
            tension = self._solve_cables()
            limit = BOARD_SIZE/2 - self.cfg.clearance_m
            outside = abs(self.data.qpos[:2]) > limit
            if outside.any():
                hit = True
                self.data.qpos[:2] = np.clip(self.data.qpos[:2], -limit, limit)
                self.data.qvel[:2][outside] = 0
            self.spools.finish(self.geometry()[0], tension, self.dt)
            mujoco.mj_forward(self.model, self.data)
        self.off_board_rows += int(hit)
        return self.position_norm, hit
