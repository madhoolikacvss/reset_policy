"""Strict hardware path around the SAC environment, filter, and executor."""
from dataclasses import asdict
import math
import time

import numpy as np

from main_sac import create_environment
from reset_policy.config import config
from reset_policy.environment.environment import ResetPolicyEnv
from reset_policy.logging.sac_logger import SACLogger
from reset_policy.logging.video_recorder import EpisodeVideoRecorder

from .run import write
from .tools import MOTORS, guarded_filter


class EvaluationEnv(ResetPolicyEnv):
    """Keep the shared reset geometry while routing recovery through filtered steps."""

    def _recovery_step(self, action):
        self.executor.before_write()
        self.require_safe_hold()
        self.in_bounds(self.cube_tracker.get_state())
        filtered = self._apply_safety_filter(np.asarray(action, dtype=np.float32))
        write(self.recovery_log, {
            'episode': self.episode_count, 'action_count': self.executor.action_count + 1,
            'requested_action': action, 'filtered_action': filtered['action'],
            'safety_reason': filtered['reason'], 'safety_detail': filtered['detail'],
        })
        result = self.executor.execute(filtered['action'])
        if not result.success or result.hardware_error:
            raise RuntimeError(result.error_message or 'Recovery execution failed')

    def _pull_motors_to_reposition(self, motors_to_pull, steps=20, step_delta=50):
        for _ in range(steps):
            if self.in_bounds(self.cube_tracker.get_state()):
                break
            self._recovery_step([step_delta / config.dynamixel.max_encoder_delta
                                 if motor in motors_to_pull else 0 for motor in self.executor.motor_ids])
            time.sleep(self.action_duration)

    def restore_tension_after_reposition(self, target_tension=10.0, max_steps=5):
        indices = config.get_motor_indices(self.executor.motor_ids)
        for _ in range(max_steps):
            telemetry = self.require_safe_hold()
            loaded = [abs(telemetry[m]['current']) for m in self.executor.motor_ids]
            needs_pull = [pair for pair in ('horizontal', 'vertical')
                          if sum(loaded[i] for i in indices[pair]) < 0.8 * target_tension]
            if not needs_pull:
                return True
            pull_indices = {i for pair in needs_pull for i in indices[pair]}
            self._recovery_step([30 / config.dynamixel.max_encoder_delta if i in pull_indices else 0
                                 for i in range(len(MOTORS))])
            time.sleep(self.action_duration)
        return False

    def _sync_targets_with_actual_positions(self):
        telemetry = self.require_safe_hold()
        self.executor.targets.update({motor: data['position'] for motor, data in telemetry.items()})

    def in_bounds(self, pose):
        if not pose.detected or not all(map(math.isfinite, (pose.x, pose.y, pose.yaw))):
            raise RuntimeError('Missing or invalid cube pose')
        return self.grid.x_min <= pose.x <= self.grid.x_max and self.grid.y_min <= pose.y <= self.grid.y_max

    def require_safe_hold(self):
        telemetry = self.executor.check_required_telemetry()
        for motor, data in telemetry.items():
            if data['torque'] != config.dynamixel.torque_enable:
                raise RuntimeError(f'Motor {motor} torque is disabled')
            if abs(data['current']) > self.high_current_threshold:
                raise RuntimeError(f'Motor {motor} exceeded the RL high-current threshold while holding')
            if data['temperature'] >= config.safety.temp_critical or data['voltage'] <= config.safety.critical_voltage:
                raise RuntimeError(f'Motor {motor} reached a critical temperature or voltage threshold')
        return telemetry


class HardwareRig:
    def __init__(self, stack, output, max_steps, before_write, *, video):
        if tuple(map(str, config.motor.motor_ids)) != MOTORS or len(config.environment.fixed_goals) != 5:
            raise RuntimeError('Unexpected motor order or goal schedule')
        config.environment.use_fixed_goals = True
        config.environment.max_steps = max_steps
        self.goals = config.environment.fixed_goals
        self.logger = SACLogger(output / 'rl_compatible')
        stack.callback(self.logger.close)
        self.video = None
        if video:
            self.video = EpisodeVideoRecorder(save_dir=output / 'videos', required=True)
            stack.callback(self.video.close)
            self.video.camera.read()
        recovery_log = stack.enter_context((output / 'recovery.jsonl').open('x'))
        self.env, cameras, self.executor, port = create_environment(
            env_class=EvaluationEnv, strict=True, before_write=before_write, output=output)
        stack.callback(lambda: port.closePort() if port.is_open else None)
        stack.callback(cameras.close)
        stack.callback(self.env.close)
        self.env.require_safe_hold()
        self.env.recovery_log = recovery_log
        self.env._apply_safety_filter = guarded_filter(self.env, self.env._apply_safety_filter)
        self.threshold = self.env.goal_success_threshold
        self.active = False
        self.manifest = {
            'video': video, 'video_cadence': 'per step', 'configured_success_threshold_m': (
                config.environment.goal_success_threshold),
            'config': {k: asdict(getattr(config, k)) for k in ('motor', 'dynamixel', 'safety', 'environment')},
        }

    def begin(self, episode):
        self.env.require_safe_hold()
        self.env.last_valid_observation = None
        obs, info = self.env.reset(options={'episode_num': episode})
        if not self.env.in_bounds(self.env.cube_tracker.get_state()):
            raise RuntimeError('Cube remains out of bounds after recovery')
        last = self.env.last_valid_observation
        info['cube_position'] = (last.cube_x, last.cube_y)
        info['distance_to_goal'] = math.dist(info['goal_position'], info['cube_position'])
        self.active = True
        self.logger.start_episode(episode)
        if self.video:
            self.video.start_episode(episode)
            self.video.capture_frame()
        return obs, info

    def monitor(self):
        self.env.require_safe_hold()
        pose = self.env.cube_tracker.get_state()
        if not self.env.in_bounds(pose) and self.active:
            self.env.needs_reposition = True
            return {'termination_reason': 'out_of_bounds',
                    'distance_to_goal': math.dist((pose.x, pose.y), self.env.goal_position)}
        return None

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(np.asarray(action, dtype=np.float32))
        info['executor_action_count'] = self.executor.action_count
        if info.get('execution_success') and not info.get('hardware_error'):
            for name in ('motor_voltages', 'motor_temperatures'):
                values = info.get(name)
                if values is None or len(values) != len(MOTORS) or not np.isfinite(values).all():
                    info.update(execution_success=False, execution_error_message=f'Missing required {name}')
                    break
        return obs, reward, terminated, truncated, info

    def record_step(self, count, row):
        self.logger.log_step(step_num=count, action_count=self.executor.action_count,
                             obs_before=np.asarray(row['observation_before']), action_raw=row['requested_action'],
                             step_info=row['info'])

    def capture_frame(self):
        if self.video:
            self.video.capture_frame()

    def quiesce(self):
        self.executor.shutdown_once()

    def end(self):
        if not self.active:
            return
        self.active = False
        try:
            if self.video:
                self.video.end_episode()
            last = self.env.last_valid_observation
            grid = self.env.grid
            renderer = self.env.renderer
            renderer.render(
                (last.cube_x - grid.x_min) * 100, (last.cube_y - grid.y_min) * 100,
                occupancy_grid=grid.as_numpy(), coverage=grid.coverage(),
                goals=[((x - grid.x_min) * 100, (y - grid.y_min) * 100) for x, y in self.goals],
                current_goal_idx=(self.env.episode_count - 1) % 5,
            )
        finally:
            self.logger.close_motor_log()
