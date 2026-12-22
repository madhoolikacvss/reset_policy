"""Offline checks for Desktop SAC motor gating and target protections."""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

from reset_policy.control.dynamixel_executor import DynamixelExecutor, MAX_TARGET_GAP
from reset_policy.environment.environment import ResetPolicyEnv
from reset_policy.control.safety_filter import SafetyFilter
from reset_policy.logging.sac_logger import SACLogger


class MotionSafetyTests(unittest.TestCase):
    def setUp(self):
        with patch.object(DynamixelExecutor, "_initialize_logs"):
            self.executor = DynamixelExecutor(Mock(is_open=True), Mock(), [1, 2, 3, 4], Mock())
        self.executor.initial_positions = dict.fromkeys(self.executor.motor_ids, 0)
        self.executor.targets = self.executor.initial_positions.copy()
        self.executor._log_action = Mock()
        self.bus = self.executor.group_sync_write
        self.bus.addParam.return_value = True
        self.bus.txPacket.return_value = 0
        self.telemetry = {i: dict(position=0, current=50, voltage=5., temperature=25,
                                  hardware_status=0, torque=1) for i in self.executor.motor_ids}
        self.executor._get_all_telemetry = Mock(return_value=self.telemetry)
        with patch.object(SafetyFilter, "_print_config"):
            self.safety = SafetyFilter(motor_ids=[1, 2, 3, 4], log_interventions=False)

    def execute(self, action):
        with patch("reset_policy.control.dynamixel_executor.time.sleep"):
            return self.executor.execute(action, safety_filter=self.safety)

    def test_all_required_fields_block_policy_and_recovery_before_write(self):
        for field in ("position", "current", "voltage", "temperature", "hardware_status", "torque"):
            for missing in (None, float("nan")):
                with self.subTest(field=field, value=missing):
                    previous = self.telemetry[2][field]
                    self.telemetry[2][field] = missing
                    result = self.execute([1, 0, 0, 0])
                    self.assertFalse(result.success)
                    self.assertIn(field.split()[0], result.error_message)
                    with self.assertRaises(RuntimeError):
                        self.executor.move_motor_by_delta(1, 20, safety_filter=self.safety)
                    self.telemetry[2][field] = previous
        self.bus.txPacket.assert_not_called()
        self.assertEqual(self.executor.targets, dict.fromkeys(range(1, 5), 0))

    def test_missing_episode_reference_blocks_motion(self):
        result = self.executor.execute([1, 0, 0, 0], safety_filter=self.safety, require_reference=True)
        self.assertFalse(result.success)
        self.assertIn("travel reference", result.error_message)
        self.bus.txPacket.assert_not_called()

    def test_reported_fault_blocks_write_even_with_disabled_torque(self):
        self.telemetry[2].update(hardware_status=4, torque=0)
        result = self.execute([1, 0, 0, 0])
        self.assertTrue(result.hardware_error)
        self.assertEqual(result.hardware_error_ids, [2])
        self.bus.txPacket.assert_not_called()

    def test_slack_pull_is_derated_and_pending_target_is_rebased(self):
        self.telemetry[1].update(current=0, temperature=60)
        self.executor.targets[1] = 300
        result = self.execute([-1, 0, 0, 0])
        self.assertTrue(result.success)
        self.assertEqual([event.reason for event in result.safety_result.interventions],
                         ["slack_restore", "temperature_critical"])
        self.assertLess(result.safety_result.safe_action[0], .2)
        self.assertLess(result.targets_after[1], 30)
        self.assertIn("protective_rebase", result.target_corrections[1]["reasons"])

    def test_both_pairs_and_individual_overcurrent_never_scale_twice(self):
        filt = SafetyFilter(motor_ids=[1, 2, 3, 4], log_interventions=False,
                            enable_current_aware_safety=False, enable_tension_safety=False)
        result = filt.filter(np.ones(4), np.array([700, 400, 650, 450]),
                             np.zeros(4), np.zeros(4))
        np.testing.assert_allclose(result.safe_action, [.15] * 4)
        self.assertEqual([event.reason for event in result.interventions],
                         ["high_horizontal_current", "high_vertical_current",
                          "single_motor_over_current", "single_motor_over_current"])

    def test_zero_command_clears_pending_pull_on_overcurrent(self):
        self.telemetry[1].update(position=100, current=800)
        self.executor.targets[1] = 400
        result = self.execute([0, 0, 0, 0])
        self.assertTrue(result.success)
        self.assertEqual(result.targets_after[1], 100)

    def test_final_target_cannot_continue_outward_at_position_limit(self):
        self.telemetry[1]["position"] = self.safety.max_position
        self.executor.targets[1] = self.safety.max_position + 100
        result = self.execute([1, 0, 0, 0])
        self.assertTrue(result.success)
        self.assertEqual(result.targets_after[1], self.safety.max_position)

    def test_final_target_caps_accumulated_gap(self):
        self.executor.targets[1] = MAX_TARGET_GAP - 1
        result = self.execute([1, 0, 0, 0])
        self.assertEqual(result.targets_after[1], MAX_TARGET_GAP)
        self.assertIn("target_limit", result.target_corrections[1]["reasons"])

    def test_failed_send_does_not_commit_targets(self):
        self.bus.txPacket.return_value = -1
        result = self.execute([1, 0, 0, 0])
        self.assertFalse(result.command_sent)
        self.assertIsNone(result.targets_after)
        self.assertEqual(self.executor.targets, dict.fromkeys(range(1, 5), 0))

    def test_recovery_enables_only_after_sending_measured_hold(self):
        self.telemetry[2].update(torque=0, position=70)
        self.executor.targets[2] = 350
        ordered = Mock()
        ordered.attach_mock(self.bus, "bus")
        ordered.attach_mock(self.executor.packet, "packet")
        self.executor.packet.write1ByteTxRx.return_value = (0, 0)
        self.executor.packet.write4ByteTxRx.return_value = (0, 0)
        self.executor.reenable_recovery_motors([2])
        self.assertEqual(self.executor.targets[2], 70)
        writes = [call[0] for call in ordered.mock_calls]
        self.assertLess(writes.index("packet.write4ByteTxRx"), writes.index("packet.write1ByteTxRx"))

    def test_startup_hold_failure_prevents_all_torque_enables(self):
        for telemetry in self.telemetry.values():
            telemetry["torque"] = 0
        self.executor.packet.write1ByteTxRx.return_value = (0, 0)
        self.executor.packet.write4ByteTxRx.side_effect = [(0, 0), (-1, 0)]
        with self.assertRaisesRegex(RuntimeError, "hold target write failed"):
            self.executor.initialize()
        for call in self.executor.packet.write1ByteTxRx.call_args_list:
            self.assertNotEqual(call.args[2:], (64, 1))
        self.assertEqual(self.executor.action_count, 0)

    def test_recovery_reenable_is_blocked_by_invalid_telemetry(self):
        self.telemetry[2].update(torque=0, voltage=None)
        with self.assertRaisesRegex(ValueError, "voltage"):
            self.executor.reenable_recovery_motors([2])
        self.bus.txPacket.assert_not_called()
        self.executor.packet.write1ByteTxRx.assert_not_called()

    def test_packet_read_failure_does_not_automatically_write_or_reboot(self):
        reader = Mock(start_address=132)
        reader.txRxPacket.return_value = 0
        reader.isAvailable.return_value = False
        self.executor.group_sync_reads["positions"] = reader
        self.assertIsNone(self.executor.read_positions())
        self.executor.packet.reboot.assert_not_called()
        self.executor.packet.write4ByteTxRx.assert_not_called()

    def test_policy_step_reports_blocked_telemetry_without_motor_write(self):
        env = object.__new__(ResetPolicyEnv)
        env.executor = self.executor
        env.safety_filter = self.safety
        env.cube_tracker = Mock()
        env.cube_tracker.get_state.return_value = Mock(detected=True, x=-0.2, y=-0.3)
        env.obs_builder = Mock(initial_motor_positions=np.zeros(4))
        env.step_count = 0
        env._handle_execution_failure = Mock()
        self.telemetry[4]["current"] = None
        env.step(np.ones(4))
        failure, info, action = env._handle_execution_failure.call_args.args
        self.assertIn("current", failure.error_message)
        self.assertFalse(info["command_sent"])
        self.assertIsNone(info["targets_after"])
        np.testing.assert_array_equal(action, np.zeros(4))
        self.bus.txPacket.assert_not_called()

    def test_motor_csv_preserves_all_rule_events(self):
        with TemporaryDirectory() as directory:
            logger = SACLogger(Path(directory))
            logger.start_episode(1)
            events = [{"reason": "slack_restore"}, {"reason": "temperature_critical"}]
            logger.log_step(1, 1, np.zeros(20), np.zeros(4), {
                "command_sent": True, "safety_interventions": events, "targets_after": {1: 5},
            })
            logger.close_motor_log()
            path = next((Path(directory) / "motor_logs_sac").glob("*.csv"))
            with path.open() as handle:
                row = next(csv.DictReader(handle))
            self.assertEqual(json.loads(row["safety_interventions"]), events)
            self.assertEqual(json.loads(row["targets_after"]), {"1": 5})


if __name__ == "__main__":
    unittest.main()
