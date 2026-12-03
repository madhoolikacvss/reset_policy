"""Exercise strict shared code with mocks. This module never opens a device."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from astra_evaluation.run import ROOT
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'src/scripts')]

import numpy as np

import main_sac
from reset_policy.control.dynamixel_executor import DynamixelExecutor, ExecutionResult
from reset_policy.environment.environment import ResetPolicyEnv
from astra_evaluation.hardware import EvaluationEnv
from astra_evaluation.tools import guarded_filter


class HardwareBoundaryTests(unittest.TestCase):
    def test_partial_initialization_releases_every_resource(self):
        camera = Mock()
        executor = Mock()
        executor.initialize.side_effect = RuntimeError('startup fault')
        environment = Mock()
        port = Mock()

        def create_bus(cleanup, **_):
            cleanup.callback(port.closePort)
            return port, Mock(), Mock(), {}

        with (
            patch.object(main_sac, 'CameraPair', return_value=camera),
            patch.object(main_sac, 'AprilTagTracker'),
            patch.object(main_sac, 'CubeTracker'),
            patch.object(main_sac, 'DynamixelExecutor', return_value=executor),
            patch.object(main_sac, 'create_dynamixel_bus', side_effect=create_bus),
        ):
            with self.assertRaisesRegex(RuntimeError, 'startup fault'):
                main_sac.create_environment(env_class=Mock(return_value=environment),
                                            strict=True, before_write=Mock())
        executor.shutdown_once.assert_called_once_with()
        environment.renderer.close.assert_called_once_with()
        camera.close.assert_called_once_with()
        port.closePort.assert_called_once_with()

    def test_missing_filter_telemetry_blocks_the_executor(self):
        env = object.__new__(ResetPolicyEnv)
        env.strict_telemetry = True
        env.step_count = 0
        env.safety_filter = Mock()
        env.executor = Mock()
        env.obs_builder = Mock(initial_motor_positions=np.zeros(4))
        env.executor.read_positions.return_value = [0] * 4
        env.executor.read_currents.return_value = [20] * 4
        env.executor.read_voltages.return_value = [5.0] * 4
        env.executor.read_temperatures.return_value = None
        with self.assertRaisesRegex(RuntimeError, 'temperature'):
            env.step(np.zeros(4))
        env.safety_filter.filter.assert_not_called()
        env.executor.execute.assert_not_called()

    def test_executor_checks_required_state_before_any_write(self):
        with tempfile.TemporaryDirectory() as directory:
            executor = DynamixelExecutor(Mock(is_open=True), Mock(), [16, 17, 18, 19],
                                         Mock(), strict=True, before_write=Mock(),
                                         log_dir=Path(directory))
            executor.targets = dict.fromkeys(executor.motor_ids, 0)
            telemetry = dict(position=0, current=20, voltage=5.0, temperature=30,
                             hardware_status=0, torque=1)
            executor._get_all_telemetry = Mock(return_value={motor: telemetry.copy()
                                                            for motor in executor.motor_ids})
            executor._get_all_telemetry.return_value[17]['hardware_status'] = None
            with self.assertRaisesRegex(RuntimeError, 'hardware_status'):
                executor.execute(np.zeros(4))
            executor.group_sync_write.txPacket.assert_not_called()
            executor._get_all_telemetry.return_value[17]['hardware_status'] = 4
            with self.assertRaisesRegex(RuntimeError, 'Dynamixel hardware error'):
                executor.execute(np.zeros(4))
            executor.group_sync_write.txPacket.assert_not_called()

    def test_recovery_uses_only_the_filtered_action(self):
        env = object.__new__(EvaluationEnv)
        env.executor = Mock(action_count=0)
        env.executor.execute.return_value = ExecutionResult(success=True)
        env.episode_count = 1
        env.recovery_log = Mock()
        env.require_safe_hold = Mock()
        env.in_bounds = Mock()
        env.cube_tracker = Mock()
        env.safety_filter = Mock()
        filtered = np.array([0.0, 0.2, 0.0, 0.0])
        env._apply_safety_filter = guarded_filter(
            env, Mock(return_value={'action': filtered, 'reason': 'tension', 'detail': ''}))
        env._recovery_step([0.4, 0, 0, 0])
        env.executor.execute.assert_called_once()
        np.testing.assert_array_equal(env.executor.execute.call_args.args[0], filtered)
        env.executor.write1.assert_not_called()
        env.executor.move_motor_by_delta.assert_not_called()


if __name__ == '__main__':
    unittest.main()
