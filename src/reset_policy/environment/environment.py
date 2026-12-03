"""
Reset Policy Environment for 4-motor cube control system.

Goal-Conditioned: Policy learns to move cube to a target position.

Coordinate System:
- Y-axis: horizontal (left/right)
- X-axis: vertical (up/down)

Motor Mapping:
- Motors 16, 17: horizontal pair (Y-axis)
- Motors 18, 19: vertical pair (X-axis)
- Action: +1 = pull (shorten string), -1 = release (lengthen string)
"""

from __future__ import annotations

import time
import gymnasium as gym
import numpy as np
from gymnasium import spaces

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from reset_policy.control.safety_filter import SafetyFilter
from reset_policy.environment.observation import ObservationBuilder
from reset_policy.environment.reward import RewardFunction
from reset_policy.environment.occupancy_grid import OccupancyGrid
from reset_policy.environment.renderer import BoardRenderer
from reset_policy.config import config


class ResetPolicyEnv(gym.Env):
    """Gymnasium environment for goal-conditioned cube control."""
    
    metadata = {"render_modes": ["human", "rgb_array"]}
    
    def __init__(
        self,
        executor,
        observation_builder: ObservationBuilder,
        cube_tracker,
        occupancy_grid: OccupancyGrid,
        reward_function: RewardFunction,
        safety_filter: SafetyFilter = None,
        render_mode: str = None,
        **kwargs,
    ):
        super().__init__()
        
        # Core components
        self.executor = executor
        self.obs_builder = observation_builder
        self.cube_tracker = cube_tracker
        self.grid = occupancy_grid
        self.reward_fn = reward_function
        self.safety_filter = safety_filter
        
        # Configuration
        self.strict_telemetry = kwargs.get('strict_telemetry', False)
        self.max_steps = kwargs.get('max_steps', config.environment.max_steps)
        self.action_duration = kwargs.get('action_duration', config.dynamixel.action_duration)
        self.safety_penalty_weight = kwargs.get('safety_penalty_weight', config.environment.safety_penalty_weight)
        self.high_current_threshold = kwargs.get('high_current_threshold', config.environment.high_current_threshold)
        
        # Goal-related config
        self.goal_success_threshold = kwargs.get('goal_success_threshold', 0.005) 
        self.goal_margin = kwargs.get('goal_margin', 0.05)  # 5 cm from edges
        
        # Spaces (20 dims: cube pos(3) + goal pos(2) + motor pos delta(4) + currents(4) + tensions(3) + target errors(4))
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(20,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(4,), dtype=np.float32
        )
        
        # Rendering
        self.render_mode = render_mode
        self.renderer = BoardRenderer(
            board_width_cm=(self.grid.y_max - self.grid.y_min) * 100,
            board_height_cm=(self.grid.x_max - self.grid.x_min) * 100,
            cell_size_cm=self.grid.cell_size * 100,
            save_dir=kwargs.get("render_dir"),
        )
        
        # State tracking
        self.step_count = 0
        self.episode_count = 0
        self.last_valid_observation = None
        self.needs_reposition = False
        self.safety_interventions_total = 0
        
        # Goal position (set in reset)
        self.goal_position = None  # (x_goal, y_goal)
        
        # Hardware error tracking
        self.hardware_error_occurred = False
        self.hardware_error_details = None
        
        # Out of bounds penalty
        self.out_of_bound_penalty = kwargs.get('out_of_bound_penalty', -1.0)
    
    
    def sample_goal(self):
        """
        Sample a goal position.
        
        Mode 1 (fixed): Cycle through config.environment.fixed_goals
            - Episode 1 -> goal[0], Episode 2 -> goal[1], ...
            - Episode N -> goal[(N-1) % len(fixed_goals)]
        
        Mode 2 (random): Sample uniformly within board bounds (with margin)
        """
        if config.environment.use_fixed_goals:
            # Cycle through fixed goals based on episode count
            goal_index = (self.episode_count - 1) % len(config.environment.fixed_goals)
            x_goal, y_goal = config.environment.fixed_goals[goal_index]
            print(f"Using fixed goal #{goal_index + 1}: ({x_goal:.3f}, {y_goal:.3f})")
            return x_goal, y_goal
        else:
            # Random sampling
            x_goal = np.random.uniform(
                self.grid.x_min + self.goal_margin,
                self.grid.x_max - self.goal_margin
            )
            y_goal = np.random.uniform(
                self.grid.y_min + self.goal_margin,
                self.grid.y_max - self.goal_margin
            )
            return x_goal, y_goal
    
    
    def reset(self, *, seed=None, options=None):
        """Reset environment for new episode with new goal."""
        super().reset(seed=seed)
        if options is not None and 'episode_num' in options:
            self.episode_count = options['episode_num']
        else:
            self.episode_count += 1
        time.sleep(0.5)
        
        print("\n================ ENV RESET ================")
        self.reward_fn.prev_currents = None
        if self.renderer is not None:
            self.renderer.update_episode(self.episode_count)
        
        # Check if hardware error occurred previously
        if self.hardware_error_occurred:
            raise RuntimeError(
                f"Hardware error occurred in previous episode. "
                f"Cannot continue training. Details: {self.hardware_error_details}"
            )
        
        # Read current cube position (always)
        result = None
        for obs_attempt in range(5):
            result = self.obs_builder.get_observation_result()
            if self.strict_telemetry and (result.hardware_error or result.observation is None):
                raise RuntimeError(f"Required reset observation unavailable: {result.error_message}")
            if result.observation is not None:
                break
            print(f"[RESET] Observation attempt {obs_attempt+1}/5 failed: "
                f"{result.error_message}. Retrying in 1s...")
            time.sleep(1.0)
        
        if result.observation is None:
            raise RuntimeError(f"Cannot get cube position during reset: {result.error_message}")
        
        x, y = result.observation.cube_x, result.observation.cube_y
        print(f"Current position: ({x:.3f}, {y:.3f})")
        print(f"Board bounds: x=[{self.grid.x_min:.3f}, {self.grid.x_max:.3f}], "
            f"y=[{self.grid.y_min:.3f}, {self.grid.y_max:.3f}]")
        
        # Reposition if cube is out of bounds (or flagged from last episode)
        currently_out = (
            x < self.grid.x_min or x > self.grid.x_max or
            y < self.grid.y_min or y > self.grid.y_max
        )
        
        if self.needs_reposition or currently_out:
            print("Repositioning cube to center...")
            success = self.reposition_cube_to_center()
            self.needs_reposition = False
            self._sync_targets_with_actual_positions()
            if not success:
                if self.strict_telemetry:
                    raise RuntimeError("Safety repositioning failed")
                print("WARNING: Repositioning failed - cube may still be out of bounds")
        
        # Sample new goal
        x_goal, y_goal = self.sample_goal()
        self.goal_position = (x_goal, y_goal)
        print(f"Goal position: ({x_goal:.3f}, {y_goal:.3f})")
        
        # Pass goal to observation builder
        self.obs_builder.set_goal(x_goal, y_goal)
        
        # Reset bookkeeping
        self.grid.reset()
        self.step_count = 0
        
        # Establish initial motor positions (post-reposition reference)
        self.obs_builder.reset()
        
        # Get first observation of the episode
        result = None
        for obs_attempt in range(5):
            result = self.obs_builder.get_observation_result()
            
            # Check for hardware error first
            if result.hardware_error:
                self.hardware_error_occurred = True
                self.hardware_error_details = {
                    'error_ids': result.hardware_error_ids,
                    'error_status': result.hardware_error_status,
                    'message': result.error_message,
                }
                raise RuntimeError(
                    f"Hardware error detected during reset: {result.error_message}. "
                    f"Motor IDs: {result.hardware_error_ids}"
                )
            
            if self.strict_telemetry and (result.hardware_error or result.observation is None):
                raise RuntimeError(f"Required reset observation unavailable: {result.error_message}")
            if result.observation is not None:
                break
            print(f"[RESET] Observation attempt {obs_attempt+1}/5 failed: "
                f"{result.error_message}. Retrying in 1s...")
            time.sleep(1.0)
        
        if result.observation is None:
            raise RuntimeError(f"Failed to get observation during reset: {result.error_message}")
        
        observation = result.observation
        
        # Mark starting position
        self.grid.visit(observation.cube_x, observation.cube_y)
        self.last_valid_observation = observation
        
        return observation.as_numpy(), {"goal_position": (x_goal, y_goal), "cube_position": (x, y)}
    
    
    def step(self, action):
        """Execute one action step."""
        action = np.clip(action, -1.0, 1.0)
        self.step_count += 1
        
        # Apply safety filter
        safety_info = self._apply_safety_filter(action)
        executed_action = safety_info['action'].copy()
        action = safety_info['action']
        
        # Execute action
        execution_result = self.executor.execute(action)
        
        if execution_result.hardware_error:
            return self._handle_hardware_error(
                execution_result, safety_info, "action_execution"
            )
        
        if not execution_result.success:
            # Non-hardware execution failure — treat as terminal, non-fatal
            return self._handle_execution_failure(
                execution_result, safety_info, executed_action
            )
        
        # Wait for movement
        time.sleep(self.action_duration)
        
        # Get observation
        observation_result = self.obs_builder.get_observation_result()
        
        if observation_result.hardware_error:
            return self._handle_hardware_error(
                observation_result, safety_info, "observation"
            )
        
        if observation_result.observation is None:
            return self._handle_observation_failure(safety_info, executed_action)
        
        observation = observation_result.observation
        self.last_valid_observation = observation
        
        # Update renderer
        if self.renderer is not None:
            cube_x_cm = (observation.cube_x - self.grid.x_min) * 100
            cube_y_cm = (observation.cube_y - self.grid.y_min) * 100
            self.renderer.update_step(self.step_count, cube_x_cm, cube_y_cm)
        
        # Check out of bounds
        x, y = observation.cube_x, observation.cube_y
        out_of_bounds = (
            x < self.grid.x_min or x > self.grid.x_max or
            y < self.grid.y_min or y > self.grid.y_max
        )
        
        # Update grid
        out_of_bound_penalty = 0.0
        if out_of_bounds:
            visits = 0
            print(f"Cube out of bounds at ({x:.3f}, {y:.3f})")
            self.needs_reposition = True
            out_of_bound_penalty = self.out_of_bound_penalty
        else:
            visits = self.grid.visit(x, y)
        
        # Calculate distance to goal
        x_goal, y_goal = self.goal_position
        distance_to_goal = np.sqrt((x - x_goal)**2 + (y - y_goal)**2)
        print("==========goal and obs reading from env============")
        print("x, y are: ",x, y)
        print("goal is: ", x_goal, y_goal)
        
        # Compute reward (goal-distance based from reward.py)
        reward_info = self.reward_fn.compute(
            cube_x=x,
            cube_y=y,
            goal_x=x_goal,
            goal_y=y_goal,
            motor_currents=observation.motor_currents,
            hardware_error=False,
        )
        reward = reward_info.total 
        # if distance_to_goal < self.goal_success_threshold:
        #     reward += 1.0  # Bonus for reaching goal
        
        # Apply safety penalty
        safety_penalty = self._compute_safety_penalty(safety_info) + out_of_bound_penalty
        safety_penalty = np.clip(safety_penalty, -1.0, 0.0)
        reward += safety_penalty
        
        max_current = max(abs(float(i)) for i in observation.motor_currents)
        
        # Termination conditions
        terminated = False
        truncated = False
        termination_reason = None
        
        if max_current > self.high_current_threshold:
            terminated = True
            termination_reason = "high_current"
        elif out_of_bounds:
            terminated = True
            termination_reason = "out_of_bounds"
        elif distance_to_goal < self.goal_success_threshold:
            terminated = True
            termination_reason = "goal_reached"
        elif self.step_count >= self.max_steps:
            truncated = True
            termination_reason = "max_steps"
        
        # Info dict (updated for goal-conditioned + HER-compatible)
        info = {
            "distance_to_goal": distance_to_goal,
            "goal_position": (x_goal, y_goal),
            "cube_position": (x, y),
            "goal_reached": distance_to_goal < self.goal_success_threshold,
            "steps": self.step_count,
            "visits": visits,
            "total_reward": reward, #fianl reward after clipping
            "distance_reward": reward_info.distance_reward,
            "current_change_penalty": reward_info.current_change_penalty,
            "hardware_error_penalty": reward_info.hardware_error_penalty,
            "tension_penalty": reward_info.tension_penalty,
            "max_current": max_current,
            "motor_currents": observation.motor_currents.copy(),
            "motor_voltages": self.executor.read_voltages() if hasattr(self.executor, 'read_voltages') else [None]*4,
            "motor_temperatures": self.executor.read_temperatures() if hasattr(self.executor, 'read_temperatures') else [None]*4,
            "hardware_error": False,
            "hardware_error_ids": [],
            "hardware_error_status": {},
            "execution_success": True,
            "termination_reason": termination_reason,
            "out_of_bounds_penalty": out_of_bound_penalty,
            "executed_actions": np.asarray(safety_info['action'], dtype=np.float32),
            "action_modified": safety_info['modified'], #boolean
            "safety_reason": safety_info['reason'],
            "safety_detail": safety_info['detail'],
            "safety_filtering_penalty": safety_penalty,
            "modification_magnitude": safety_info['magnitude'],
            # === NEW FOR SAC + HER ===
            "achieved_goal": np.array([x, y], dtype=np.float32),
            "desired_goal": np.array([x_goal, y_goal], dtype=np.float32),
            "executed_action": executed_action.astype(np.float32),
            "cube_detected": True,
        }
        
        return observation.as_numpy(), reward, terminated, truncated, info
    
    def _handle_execution_failure(self, result, safety_info, executed_action):
        """Handle non-hardware execution failures (e.g., communication failure).
        
        Treated as a terminal step with a penalty, not a fatal error.
        """
        print(f"\n{'!'*60}")
        print(f"EXECUTION FAILURE")
        print(f"Message: {result.error_message}")
        print(f"Treating as terminal step for training")
        print(f"{'!'*60}\n")
        
        observation = self.last_valid_observation
        if observation is None:
            observation = self._create_zero_observation()
        
        if self.goal_position is not None:
            x_goal, y_goal = self.goal_position
        else:
            x_goal, y_goal = observation.cube_x, observation.cube_y
        
        reward_info = self.reward_fn.compute(
            cube_x=observation.cube_x,
            cube_y=observation.cube_y,
            goal_x=x_goal,
            goal_y=y_goal,
            motor_currents=observation.motor_currents,
            hardware_error=False,
        )
        # Apply a penalty for the failure
        reward = reward_info.total - 0.5
        
        info = {
            "distance_to_goal": np.sqrt((observation.cube_x - x_goal)**2 + (observation.cube_y - y_goal)**2),
            "goal_position": (x_goal, y_goal),
            "cube_position": (observation.cube_x, observation.cube_y),
            "goal_reached": False,
            "distance_reward": reward_info.distance_reward,
            "current_change_penalty": reward_info.current_change_penalty,
            "hardware_error_penalty": reward_info.hardware_error_penalty,
            "tension_penalty": reward_info.tension_penalty,
            "max_current": max(abs(float(i)) for i in observation.motor_currents),
            "motor_currents": observation.motor_currents.copy(),
            "hardware_error": False,
            "hardware_error_ids": [],
            "hardware_error_status": {},
            "execution_success": False,
            "execution_error_message": result.error_message,
            "termination_reason": "execution_failed",
            "action_modified": safety_info['modified'],
            "safety_reason": safety_info['reason'],
            "safety_detail": safety_info['detail'],
            "safety_penalty": 0.0,
            "modification_magnitude": safety_info['magnitude'],
            # === NEW FOR SAC + HER ===
            "achieved_goal": np.array([observation.cube_x, observation.cube_y], dtype=np.float32),
            "desired_goal": np.array([x_goal, y_goal], dtype=np.float32),
            "executed_action": executed_action.astype(np.float32),
            "cube_detected": False,
        }
        
        return observation.as_numpy(), reward, True, False, info
    
    def _create_zero_observation(self):
        """Create a zero observation for error cases."""
        from reset_policy.environment.observation import Observation
        return Observation(
            cube_x=0.0,
            cube_y=0.0,
            cube_yaw=0.0,
            motor_positions=np.zeros(4, dtype=np.float32),
            motor_currents=np.zeros(4, dtype=np.float32),
            initial_motor_positions=np.zeros(4, dtype=np.float32),
            cube_x_norm=0.0,
            cube_y_norm=0.0,
            x_goal_norm=0.5,  # Center
            y_goal_norm=0.5,
            target_error=np.zeros(4, dtype=np.float32),
        )

     # Helper methods
    
    
    def _apply_safety_filter(self, action):
        """Apply safety filter and return safety info."""
        safety_info = {
            'action': action,
            'modified': False,
            'reason': 'no_filter',
            'detail': '',
            'magnitude': 0.0,
        }
        
        if self.safety_filter is None:
            return safety_info
        
        # Get current motor state
        positions = self.executor.read_positions()
        currents = self.executor.read_currents()
        voltages = self.executor.read_voltages()
        temperatures = self.executor.read_temperatures()
        initial_positions = self.obs_builder.initial_motor_positions

        if self.strict_telemetry:
            for name, values in (("position", positions), ("current", currents), ("voltage", voltages),
                                 ("temperature", temperatures), ("initial position", initial_positions)):
                if values is None or len(values) != 4 or not np.isfinite(np.asarray(values, dtype=float)).all():
                    raise RuntimeError(f"Missing or invalid {name} for safety filtering")
        
        if positions is None or currents is None or initial_positions is None:
            print("WARNING: Missing motor state, skipping safety filter")
            return safety_info
        
        safety_result = self.safety_filter.filter(
            action=action,
            currents=np.array(currents),
            positions=np.array(positions),
            initial_positions=initial_positions,
            voltages=np.array(voltages) if voltages is not None else None,
            temperatures=np.array(temperatures) if temperatures is not None else None,
            action_count=self.step_count,
        )
        
        safety_info['action'] = safety_result.safe_action
        safety_info['modified'] = safety_result.modified
        safety_info['reason'] = safety_result.reason.value if safety_result.reason else "safe"
        safety_info['detail'] = safety_result.detail
        
        if safety_result.modified:
            self.safety_interventions_total += 1
            safety_info['magnitude'] = np.mean(
                np.abs(safety_result.raw_action - safety_result.safe_action)
            )
        
        return safety_info
    
    def _compute_safety_penalty(self, safety_info):
        """Compute safety penalty based on intervention."""
        if not safety_info['modified'] or self.safety_penalty_weight <= 0:
            return 0.0
        
        penalty = -self.safety_penalty_weight * (safety_info['magnitude'])
        
        # Extra penalty for dangerous interventions
        dangerous_keywords = ["over_current", "tension", "opposing"]
        if any(kw in safety_info['reason'] for kw in dangerous_keywords):
            penalty *= 1.2

        penalty = max(-1.0, penalty)
        
        if penalty != 0:
            print(f"  [SAFETY PENALTY] {penalty:.2f} "
                  f"(reason: {safety_info['reason']}, "
                  f"magnitude: {safety_info['magnitude']:.3f})")
        
        return penalty
    
    def _handle_hardware_error(self, result, safety_info, source):
        """Handle hardware errors (FATAL - no recovery possible)."""
        self.hardware_error_occurred = True
        self.hardware_error_details = {
            'source': source,
            'error_ids': result.hardware_error_ids,
            'error_status': result.hardware_error_status,
            'message': result.error_message,
        }
        
        print(f"\n{'!'*60}")
        print(f"FATAL HARDWARE ERROR during {source}")
        print(f"Error IDs: {result.hardware_error_ids}")
        print(f"Error status: {result.hardware_error_status}")
        print(f"Message: {result.error_message}")
        print(f"Training cannot continue - no recovery possible")
        print(f"{'!'*60}\n")
        
        # Use last valid observation
        observation = self.last_valid_observation
        if observation is None:
            print("WARNING: No valid observation available, using zeros")
            observation = self._create_zero_observation()
        
        # Get goal position (or use current as fallback)
        if self.goal_position is not None:
            x_goal, y_goal = self.goal_position
        else:
            x_goal, y_goal = observation.cube_x, observation.cube_y
        
        # Compute reward with hardware error penalty
        reward_info = self.reward_fn.compute(
            cube_x=observation.cube_x,
            cube_y=observation.cube_y,
            goal_x=x_goal,
            goal_y=y_goal,
            motor_currents=observation.motor_currents,
            hardware_error=True,
        )
        reward = reward_info.total
        
        # Apply safety penalty
        safety_penalty = 0.0
        if safety_info['modified'] and self.safety_penalty_weight > 0:
            safety_penalty = self._compute_safety_penalty(safety_info)
            safety_penalty = max(-1.0, safety_penalty * 1.5) 
            reward += safety_penalty
            print(f"  [SAFETY PENALTY ON HARDWARE ERROR] {safety_penalty:.2f}")
        
        info = {
            "distance_to_goal": np.sqrt((observation.cube_x - x_goal)**2 + (observation.cube_y - y_goal)**2),
            "goal_position": (x_goal, y_goal),
            "cube_position": (observation.cube_x, observation.cube_y),
            "goal_reached": False,
            "total_reward": reward,
            "distance_reward": reward_info.distance_reward,
            "current_change_penalty": reward_info.current_change_penalty,
            "hardware_error_penalty": reward_info.hardware_error_penalty,
            "tension_penalty": reward_info.tension_penalty,
            "max_current": max(abs(float(i)) for i in observation.motor_currents),
            "motor_currents": observation.motor_currents.copy(),
            "hardware_error": True,
            "hardware_error_ids": result.hardware_error_ids,
            "hardware_error_status": result.hardware_error_status,
            "execution_success": False if source == "action_execution" else True,
            "execution_error_message": result.error_message,
            "termination_reason": "hardware_error",
            "action_modified": safety_info['modified'],
            "safety_reason": safety_info['reason'],
            "safety_detail": safety_info['detail'],
            "executed_actions": np.asarray(
                safety_info.get('action', np.zeros(4, dtype=np.float32)),
                dtype=np.float32,
            ),
            "safety_filtering_penalty": safety_penalty,
            "modification_magnitude": safety_info['magnitude'],
        }
        
        return observation.as_numpy(), reward, True, False, info
    
    def _handle_observation_failure(self, safety_info, executed_action):
        """Handle observation failures (non-hardware)."""
        print("WARNING: Observation result is None (non-hardware failure)")

        observation = self.last_valid_observation
        if observation is None:
            print("WARNING: No valid observation available, using zeros")
            observation = self._create_zero_observation()

        # Get goal position (or use current as fallback)
        if self.goal_position is not None:
            x_goal, y_goal = self.goal_position
        else:
            x_goal, y_goal = observation.cube_x, observation.cube_y

        reward_info = self.reward_fn.compute(
            cube_x=observation.cube_x,
            cube_y=observation.cube_y,
            goal_x=x_goal,
            goal_y=y_goal,
            motor_currents=observation.motor_currents,
            hardware_error=False,
        )

        reward = reward_info.total

        info = {
            "distance_to_goal": np.sqrt(
                (observation.cube_x - x_goal) ** 2 + (observation.cube_y - y_goal) ** 2
            ),
            "goal_position": (x_goal, y_goal),
            "cube_position": (observation.cube_x, observation.cube_y),
            "goal_reached": False,
            "total_reward": reward,                                  # ← ADDED
            "distance_reward": reward_info.distance_reward,
            "current_change_penalty": reward_info.current_change_penalty,
            "hardware_error_penalty": reward_info.hardware_error_penalty,
            "tension_penalty": reward_info.tension_penalty,
            "max_current": max(abs(float(i)) for i in observation.motor_currents),
            "motor_currents": observation.motor_currents.copy(),
            "hardware_error": False,
            "hardware_error_ids": [],
            "hardware_error_status": {},
            "execution_success": True,
            "termination_reason": "observation_failed",
            "action_modified": safety_info['modified'],
            "safety_reason": safety_info['reason'],
            "safety_detail": safety_info['detail'],
            "executed_actions": np.asarray(                          
                safety_info.get('action', np.zeros(4, dtype=np.float32)),
                dtype=np.float32,
            ),
            "safety_filtering_penalty": 0.0,                      
            "modification_magnitude": safety_info['magnitude'],
            # === NEW FOR SAC + HER ===
            "achieved_goal": np.array([observation.cube_x, observation.cube_y], dtype=np.float32),
            "desired_goal": np.array([x_goal, y_goal], dtype=np.float32),
            "executed_action": executed_action.astype(np.float32),
            "cube_detected": False,
        }

        return observation.as_numpy(), reward, True, False, info
    
    # Repositioning
    def reposition_cube_to_center(self, max_attempts=30, min_movement=0.003, max_stuck_retries=5):
        """
        Reposition cube by iteratively pulling motors on all violated axes.
        
        Retries up to `max_stuck_retries` times when no movement is detected,
        to account for slack strings that need to be taken up before the cube moves.
        
        Args:
            max_attempts: hard cap on total iterations (safety net)
            min_movement: minimum cube displacement (m) to count as "moved"
            max_stuck_retries: consecutive no-movement retries before giving up
        """
        print("\n========== REPOSITIONING CUBE ==========")
        
        stuck_retries = 0
        
        for attempt in range(max_attempts):
            result = self.obs_builder.get_observation_result()
            if result.observation is None:
                print("ERROR: Cannot get cube position")
                return False
            
            x_before, y_before = result.observation.cube_x, result.observation.cube_y
            print(f"[Attempt {attempt+1}] Position before: ({x_before:.3f}, {y_before:.3f})")
            # trajectory = []
            # trajectory.append((attempt+1, x_before, y_before, movement))
            
            # Determine which axes are violated
            x_out = x_before < self.grid.x_min or x_before > self.grid.x_max
            y_out = y_before < self.grid.y_min or y_before > self.grid.y_max
            
            # Exit condition: in bounds on both axes
            if not x_out and not y_out:
                print("Cube is in bounds, repositioning complete")
                self._sync_targets_with_actual_positions()
                return True

            
            # Determine motors to pull for each violated axis
            motors_to_pull = self._determine_motors_to_pull(x_before, y_before, x_out, y_out)
            print(f"  Out of bounds: {'X ' if x_out else ''}{'Y' if y_out else ''}".strip())
            print(f"  Pulling motors: {motors_to_pull}")
            
            # Execute the pull(s)
            self._pull_motors_to_reposition(motors_to_pull)
            self.restore_tension_after_reposition()
            self._sync_targets_with_actual_positions()
            
            # Measure movement
            result = self.obs_builder.get_observation_result()
            if result.observation is None:
                print("ERROR: Cannot get cube position after pull")
                return False
            
            x_after, y_after = result.observation.cube_x, result.observation.cube_y
            print("Repositioning trajectory:")
            movement = np.sqrt((x_after - x_before)**2 + (y_after - y_before)**2)
            print(f"[Attempt {attempt+1}] Position after:  ({x_after:.3f}, {y_after:.3f})")
            print(f"[Attempt {attempt+1}] Movement: {movement*1000:.1f} mm")
            
            # Stuck detection with retry tolerance
            if movement < min_movement:
                stuck_retries += 1
                print(f"  No movement detected (retry {stuck_retries}/{max_stuck_retries})")
                if stuck_retries >= max_stuck_retries:
                    print(f"  Cube stuck after {max_stuck_retries} retries - aborting repositioning")
                    self._sync_targets_with_actual_positions()
                    return False
            else:
                # Movement detected - reset the stuck counter
                stuck_retries = 0
        
        print("========== REPOSITIONING GAVE UP (max attempts) ==========")
        self._sync_targets_with_actual_positions()
        return False
    
    def _determine_motors_to_pull(self, x, y, x_out, y_out):
        """Return list of motors to pull to correct all violated axes."""
        motors = []
        
        if x_out:
            if x < self.grid.x_min:
                motors.append(18)  # +X (up)
                print(f"  X violation ({x:.3f} < {self.grid.x_min:.3f}): Motor 18 (+X)")
            else:
                motors.append(19)  # -X (down)
                print(f"  X violation ({x:.3f} > {self.grid.x_max:.3f}): Motor 19 (-X)")
        
        if y_out:
            if y < self.grid.y_min:
                motors.append(17)  # +Y (right)
                print(f"  Y violation ({y:.3f} < {self.grid.y_min:.3f}): Motor 17 (+Y)")
            else:
                motors.append(16)  # -Y (left)
                print(f"  Y violation ({y:.3f} > {self.grid.y_max:.3f}): Motor 16 (-Y)")
        
        return motors
    
    def _pull_motors_to_reposition(self, motors_to_pull, steps=20, step_delta=50):
        """Execute repositioning pulls for one or more motors."""
        if not motors_to_pull:
            return
        
        print(f"Releasing other motors (except {motors_to_pull})...")
        for motor in self.executor.motor_ids:
            if motor not in motors_to_pull:
                try:
                    self.executor.write1(motor, 64, 0)  # TORQUE_DISABLE
                except Exception as e:
                    print(f"  Failed to release motor {motor}: {e}")
        
        time.sleep(0.05)
        
        print(f"Moving motors {motors_to_pull}: {steps} steps of {step_delta} ticks")
        for step in range(steps):
            for motor in motors_to_pull:
                self.executor.move_motor_by_delta(motor, step_delta)
            time.sleep(0.05)
        
        print("Re-enabling all motors...")
        for motor in self.executor.motor_ids:
            try:
                self.executor.write1(motor, 64, 1)
            except Exception as e:
                print(f"  Failed to enable motor {motor}: {e}")
        
        time.sleep(0.5)
    
    
    # Tension Restoration
    def restore_tension_after_reposition(self, target_tension=10.0, max_steps=5):
        """Gradually restore tension after repositioning."""
        print("\n========== RESTORING TENSION ==========")
        print(f"Target tension: {target_tension} mA")
        
        currents = self.executor.read_currents()
        if currents is None:
            print("WARNING: Cannot read currents for tension restoration")
            return False
        
        # Calculate tensions using correct pairs
        h_idx = config.get_motor_indices(self.executor.motor_ids)['horizontal']
        v_idx = config.get_motor_indices(self.executor.motor_ids)['vertical']
        
        horizontal_tension = abs(currents[h_idx[0]]) + abs(currents[h_idx[1]])
        vertical_tension = abs(currents[v_idx[0]]) + abs(currents[v_idx[1]])
        
        print(f"Current horizontal tension: {horizontal_tension:.1f} mA")
        print(f"Current vertical tension: {vertical_tension:.1f} mA")
        
        if (horizontal_tension >= target_tension * 0.7 and 
            vertical_tension >= target_tension * 0.7):
            print("Tension already sufficient")
            return True
        
        step_delta = 30
        wait_time = 0.5
        
        for step in range(max_steps):
            currents = self.executor.read_currents()
            if currents is None:
                break
            
            horizontal_tension = abs(currents[h_idx[0]]) + abs(currents[h_idx[1]])
            vertical_tension = abs(currents[v_idx[0]]) + abs(currents[v_idx[1]])
            
            if (horizontal_tension >= target_tension * 0.8 and 
                vertical_tension >= target_tension * 0.8):
                print(f"  Target tension reached at step {step+1}")
                break
            
            # Tighten horizontal pair (16, 17)
            if horizontal_tension < target_tension * 0.8:
                # Pull both motors to create tension
                self.executor.move_motor_by_delta(16, step_delta)
                self.executor.move_motor_by_delta(17, step_delta)
                print(f"  Step {step+1}: Tightening horizontal")
            
            # Tighten vertical pair (18, 19)
            if vertical_tension < target_tension * 0.8:
                # Pull both motors to create tension
                self.executor.move_motor_by_delta(18, step_delta)
                self.executor.move_motor_by_delta(19, step_delta)
                print(f"  Step {step+1}: Tightening vertical")
            
            time.sleep(wait_time)
        
        print("========== TENSION RESTORATION COMPLETE ==========")
        return True
    
    
    # Utility
    
    
    def _sync_targets_with_actual_positions(self):
        """Sync executor targets with actual motor positions."""
        print("  Syncing targets with actual positions...")
        positions = self.executor.read_positions()
        if positions is not None:
            for motor_id, pos in zip(self.executor.motor_ids, positions):
                old_target = self.executor.targets.get(motor_id, pos)
                self.executor.targets[motor_id] = pos
                print(f"    Motor {motor_id}: target {old_target} → {pos}")
        else:
            print("  WARNING: Could not read positions for sync!")
    
    # Rendering
    def render(self):
        """Render current state."""
        if self.renderer is None:
            return None
        
        observation = self.obs_builder.get_observation()
        if observation is None:
            print("[RENDER] Warning: No observation available")
            return None
        
        cube_x_cm = (observation.cube_x - self.grid.x_min) * 100
        cube_y_cm = (observation.cube_y - self.grid.y_min) * 100
        
        return self.renderer.render(
            cube_x_cm=cube_x_cm,
            cube_y_cm=cube_y_cm,
            occupancy_grid=self.grid.as_numpy(),
            coverage=self.grid.coverage(),
            mode=self.render_mode,
        )
    
    def save_render(self):
        """Save current render to disk."""
        if self.renderer is None:
            return None
        
        observation = self.obs_builder.get_observation()
        if observation is None:
            return None
        
        cube_x_cm = (observation.cube_x - self.grid.x_min) * 100
        cube_y_cm = (observation.cube_y - self.grid.y_min) * 100
        
        return self.renderer.render(
            cube_x_cm=cube_x_cm,
            cube_y_cm=cube_y_cm,
            occupancy_grid=self.grid.as_numpy(),
            coverage=self.grid.coverage(),
            mode=self.render_mode,
        )
    
    def close(self):
        """Close environment and cleanup."""
        try:
            if self.executor is not None and not getattr(self.executor, '_shutdown_done', False):
                self.executor._shutdown_done = True
                self.executor.shutdown()
        except Exception as exc:
            if self.strict_telemetry:
                raise
            print(f"Executor shutdown error: {exc}")
        finally:
            if self.renderer is not None:
                self.renderer.close()
