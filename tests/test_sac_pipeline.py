"""Offline checks for the hardware SAC entry point and run artifacts."""

import csv
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

import main_sac
import train_sac
from reset_policy.config import config
from reset_policy.control.dynamixel_executor import ExecutionResult
from reset_policy.environment.environment import ResetPolicyEnv
from reset_policy.environment.observation import ObservationBuilder
from reset_policy.environment.occupancy_grid import OccupancyGrid
from reset_policy.environment.reward import RewardFunction
from reset_policy.perception.object_tracker import ObjectObservation
from reset_policy.rl.replay_buffer import ReplayBuffer
from reset_policy.rl.her import HERBuffer


class SACPipelineTests(unittest.TestCase):
    def setUp(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.cfg = deepcopy(config)
        self.cfg.training.device = "cpu"
        self.cfg.training.episodes = 1
        self.cfg.training.save_every = 5
        self.cfg.training.render_every = 5
        self.cfg.training.warmup_steps = 0
        self.cfg.training.batch_size = 2
        self.cfg.training.her_k = 1
        self.enterContext(patch.object(train_sac, "RECORD_VIDEO", False))
        self.enterContext(patch.object(config.environment, "use_fixed_goals", True))
        self.enterContext(patch.object(config.environment, "fixed_goals", [(-.119, -.528), (-.296, -.366)]))
        self.enterContext(patch("reset_policy.environment.environment.time.sleep"))
        self.enterContext(patch("reset_policy.environment.environment.BoardRenderer"))

    def environment(self, blocked=False):
        executor = Mock(motor_ids=[1, 2, 3, 4], targets=dict.fromkeys(range(1, 5), 100), action_count=0)
        executor.read_positions.return_value = [100] * 4
        executor.read_currents.return_value = [50] * 4
        tracker = Mock()
        timestamp = 0

        def frame():
            nonlocal timestamp
            timestamp += 1
            x = [-.35, -.25, -.15, -.12][min(executor.action_count, 3)]
            return ObjectObservation(timestamp, detected=True, x=x, y=-.528, yaw=0.)

        tracker.get_state.side_effect = frame

        def execute(*args, **kwargs):
            if blocked:
                return ExecutionResult(False, error_message="missing current sample")
            executor.action_count += 1
            return ExecutionResult(True, command_sent=True)

        executor.execute.side_effect = execute
        bounds = (-.605, 0., -.905, 0.)
        return ResetPolicyEnv(
            executor, ObservationBuilder(tracker, executor, *bounds),
            tracker, OccupancyGrid(*bounds, .01), RewardFunction(), action_duration=0, max_steps=3,
        )

    def test_random_goals_stay_inside_the_13_cm_margin(self):
        with patch.object(config.environment, "use_fixed_goals", False):
            env = self.environment()
            env.np_random = np.random.default_rng(12)
            goals = np.array([env.sample_goal() for _ in range(1000)])
        self.assertTrue(np.all(goals >= [-.475, -.775]))
        self.assertTrue(np.all(goals <= [-.13, -.13]))
        self.assertEqual(len(np.unique(goals, axis=0)), len(goals))

    def test_training_updates_logs_and_resumes_with_paired_buffer(self):
        run = self.directory / "first"
        agent = train_sac.train(self.environment(), self.cfg, run_dir=run)
        agent_path = run / "checkpoints" / "sac_latest.pt"
        checkpoint = torch.load(agent_path, weights_only=True)
        self.assertGreater(agent._update_step, 0)
        self.assertEqual(checkpoint["global_step"], 3)
        replay_path = agent_path.parent / checkpoint["buffer_file"]
        replay = ReplayBuffer.load(replay_path, pipeline_signature=checkpoint["pipeline_signature"])
        self.assertEqual(len(replay), 5)
        with (run / "sac_episodes.csv").open() as handle:
            summary = next(csv.DictReader(handle))
        self.assertEqual(summary["termination_reason"], "goal_reached")
        log = run / "motor_logs_sac" / "episode_0001_motors.csv"
        with log.open() as handle:
            steps = list(csv.DictReader(handle))
        self.assertTrue(all(step["command_sent"] == "True" for step in steps))
        self.assertAlmostEqual(sum(float(step["total_reward"]) for step in steps),
                               float(summary["total_reward"]))
        self.cfg.training.resume_from = str(agent_path)
        second = self.directory / "second"
        train_sac.train(self.environment(), self.cfg, run_dir=second)
        resumed = torch.load(second / "checkpoints" / "sac_latest.pt", weights_only=True)
        self.assertEqual(resumed["episode"], 1)
        self.assertGreater(resumed["global_step"], checkpoint["global_step"])
        self.assertGreater(resumed["agent"]["update_step"], agent._update_step)
        self.assertTrue(log.is_file())

    def test_blocked_first_command_leaves_empty_replay_and_logs_reward(self):
        run = self.directory / "blocked"
        train_sac.train(self.environment(blocked=True), self.cfg, run_dir=run)
        checkpoint = torch.load(run / "checkpoints" / "sac_latest.pt", weights_only=True)
        self.assertEqual(checkpoint["global_step"], 0)
        self.assertEqual(len(ReplayBuffer.load(run / "checkpoints" / checkpoint["buffer_file"])), 0)
        with (run / "motor_logs_sac" / "episode_0001_motors.csv").open() as handle:
            step = next(csv.DictReader(handle))
        self.assertEqual(step["command_sent"], "False")
        self.assertEqual(float(step["execution_penalty"]), -.5)
        self.assertAlmostEqual(float(step["total_reward"]), float(step["distance_reward"]) - .5)

    def test_her_preserves_other_costs_and_does_not_use_a_fault_as_a_goal(self):
        replay = ReplayBuffer()
        her = HERBuffer(replay, k=1)
        obs = np.zeros(20)
        action = np.zeros(4)
        for x, reward, distance, valid, done in (
            (-.3, -1.1, -.9, True, 0.),
            (-.2, -.8, -.6, True, 0.),
            (-.1, -1.3, -.3, False, 1.),
        ):
            her.add(obs, action, action, reward, obs, done, np.array([x, 0]), np.zeros(2),
                    distance_reward=distance, relabel=valid)
        self.assertEqual(her.finalize_episode(), 1)
        self.assertEqual(len(replay), 4)
        batch = replay._get_cache()
        np.testing.assert_allclose(batch["desired_goals"][-1], [-.2, 0])
        self.assertAlmostEqual(float(batch["rewards"][-1]), -.2 - np.log1p(1.), places=6)
        self.assertEqual(float(batch["dones"][2]), 1.)

    def test_partial_startup_closes_camera_executor_and_port(self):
        camera, port, executor = Mock(), Mock(), Mock()
        executor.initialize.side_effect = RuntimeError("startup failure")
        tracker = Mock()
        tracker.get_state.return_value.detected = True
        with (patch.object(main_sac, "CameraPair", return_value=camera),
              patch.object(main_sac, "CubeTracker", return_value=tracker),
              patch.object(main_sac, "create_dynamixel_bus", return_value=(port, Mock(), Mock(), {})),
              patch.object(main_sac, "DynamixelExecutor", return_value=executor)):
            with self.assertRaisesRegex(RuntimeError, "startup failure"):
                main_sac.create_environment(self.directory)
        executor.shutdown.assert_called_once()
        camera.close.assert_called_once()
        port.closePort.assert_called_once()


if __name__ == "__main__":
    unittest.main()
