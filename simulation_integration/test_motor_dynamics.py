import unittest
import numpy as np
from config import TrainingConfig, SIMULATOR
from environment import ResetPolicyEnv
from motor_dynamics import (MotorDynamicsConfig, SpoolBank, XL330Adapter,
                            BOARD_CENTER, BOARD_LOW, BOARD_HIGH, normalize)
from v4_noelastic_unchanged import sim_core as core

# User-confirmed mapping of current IDs 1,2,3,4 to measured V4 anchors.
ORDER = (18, 19, 17, 16)

class MotorDynamicsTests(unittest.TestCase):
    def test_encoder_quantization_release_and_finite_target(self):
        cfg = MotorDynamicsConfig()
        bank = SpoolBank(cfg, np.ones(4))
        delta = bank.command([1, -.5, .001, 0])
        np.testing.assert_array_equal(delta, [150, -75, 0, 0])
        for _ in range(300):
            bank.prepare(.005)
            bank.finish(np.full(4, .5), np.zeros(4), .005)
        np.testing.assert_allclose(bank.position, [150, -75, 0, 0], atol=1e-5)
        np.testing.assert_allclose(bank.lengths, 1-bank.position*bank.m_per_tick)
        self.assertTrue(np.all(bank.tension == 0))

    def test_training_uses_powered_adapter_not_legacy_force_model(self):
        env = ResetPolicyEnv()
        self.assertIsInstance(env.sim, XL330Adapter)
        _, info = env.reset(seed=1)
        self.assertEqual(info['physics']['operating_mode'], 4)
        self.assertEqual(info['physics']['torque_enabled'], [True]*4)
        np.testing.assert_array_equal(env.sim.spools.target, env.sim.spools.position)

    def test_zero_keeps_goal_and_unfinished_motion_continues(self):
        bank = SpoolBank(MotorDynamicsConfig(), np.ones(4))
        bank.command([1,0,0,0])
        bank.prepare(.005)
        bank.finish(np.full(4,.5), np.zeros(4), .005)
        position = bank.position.copy()
        targets = bank.target.copy()
        self.assertLess(position[0], targets[0])
        bank.command(np.zeros(4))
        np.testing.assert_array_equal(bank.target, targets)
        bank.prepare(.005)
        bank.finish(np.full(4,.5), np.zeros(4), .005)
        self.assertGreater(bank.position[0], position[0])
        np.testing.assert_array_equal(bank.position[1:], np.zeros(3))

    def test_idle_taut_cable_holds_below_limit_without_payout(self):
        sim = XL330Adapter(SIMULATOR/'params.yaml', ORDER, MotorDynamicsConfig(randomize=False))
        sim.reset([.5,.5])
        origin = sim.data.qpos[:2].copy()
        distances, directions = sim.geometry()
        sim.spools.lengths = distances+np.array([0,1,1,1])
        initial_length = sim.spools.lengths.copy()
        sim.spools.command(np.zeros(4))
        sim.spools.prepare(sim.dt)
        # Free motion corresponding to a 1 N outward load during this substep.
        dx = sim.dt**2/float(sim.model.body_mass[sim.bid])
        sim.data.qpos[:2] -= directions[0]*dx
        tension = sim._solve_cables()
        sim.spools.finish(sim.geometry()[0], tension, sim.dt)
        self.assertAlmostEqual(tension[0], 1., places=7)
        np.testing.assert_allclose(sim.data.qpos[:2], origin, atol=1e-10)
        np.testing.assert_allclose(sim.spools.lengths, initial_length, atol=1e-10)
        np.testing.assert_allclose(sim.spools.position, 0., atol=1e-8)
        np.testing.assert_array_equal(sim.spools.target, np.zeros(4))

    def test_conflicting_cables_reach_force_limit_without_solver_payout(self):
        directions = np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
        cap = np.full(4, .13)
        impulse = XL330Adapter._bounded_impulses(directions, np.full(4, 1e-6), cap, .005/.062)
        np.testing.assert_allclose(impulse, cap, atol=1e-10)
        np.testing.assert_allclose(directions.T@impulse, 0., atol=1e-10)

    def test_rated_motor_and_string_dimensions(self):
        cfg = MotorDynamicsConfig()
        self.assertEqual(cfg.spool_radius_m, .020)
        self.assertEqual(cfg.string_diameter_m, .00045)
        self.assertEqual(cfg.rated_stall_torque_nm, .52)
        self.assertAlmostEqual(cfg.no_load_speed_ticks_s, 103*4096/60)
        bank = SpoolBank(cfg, np.ones(4))
        bank.prepare(.005)
        np.testing.assert_allclose(bank.force_limit, 26.)
        bank.tension[:] = 1
        np.testing.assert_allclose(bank.axial_stress_pa, 1/(np.pi*(.00045/2)**2))
        self.assertEqual(MotorDynamicsConfig(supply_voltage_v=3.7).rated_stall_torque_nm, .42)
        self.assertEqual(MotorDynamicsConfig(supply_voltage_v=6).rated_stall_torque_nm, .60)

    def test_stall_retains_encoder_and_target(self):
        bank = SpoolBank(MotorDynamicsConfig(), np.ones(4))
        bank.command(np.ones(4))
        for _ in range(10):
            bank.prepare(.005)
            bank.finish(np.ones(4), bank.force_limit, .005)  # immovable fixture
        np.testing.assert_allclose(bank.position, 0.)
        np.testing.assert_array_equal(bank.target, np.full(4,150))
        bank.command(np.zeros(4))
        np.testing.assert_array_equal(bank.target, np.full(4,150))

    def test_release_at_standstill_stays_slack_then_rewinds(self):
        sim = XL330Adapter(SIMULATOR/'params.yaml', ORDER, MotorDynamicsConfig(randomize=False))
        sim.reset([.5,.5])
        origin = sim.position_raw.copy()
        np.testing.assert_allclose(sim.spools.slack(sim.geometry()[0]), 0., atol=1e-12)
        sim.step([-1,0,0,0])
        released = sim.spools.slack(sim.geometry()[0]).copy()
        self.assertAlmostEqual(released[0], 150*sim.spools.m_per_tick, delta=1e-6)
        self.assertEqual(sim.spools.tension[0], 0.)
        for _ in range(3):
            sim.step(np.zeros(4))
        np.testing.assert_allclose(sim.position_raw, origin, atol=1e-10)
        np.testing.assert_allclose(sim.spools.slack(sim.geometry()[0]), released, atol=1e-6)
        sim.step([.5,0,0,0])
        self.assertAlmostEqual(sim.spools.slack(sim.geometry()[0])[0], released[0]/2, delta=1e-6)
        np.testing.assert_allclose(sim.position_raw, origin, atol=1e-10)
        self.assertEqual(sim.spools.tension[0], 0.)
        sim.step([.5,0,0,0])
        self.assertLess(sim.spools.slack(sim.geometry()[0])[0], 1e-6)
        np.testing.assert_allclose(sim.position_raw, origin, atol=1e-10)

    def test_object_motion_consumes_slack_and_held_cable_resists(self):
        sim = XL330Adapter(SIMULATOR/'params.yaml', ORDER, MotorDynamicsConfig(randomize=False))
        sim.reset([.5,.5])
        origin = sim.data.qpos[:2].copy()
        distances, directions = sim.geometry()
        # Isolate cable 1, with 1 mm slack. Hold all encoder targets at zero.
        sim.spools.lengths = distances+np.array([.001,1,1,1])
        sim.spools.prepare(sim.dt)
        sim.data.qpos[:2] = origin-directions[0]*.0005
        np.testing.assert_allclose(sim._solve_cables(), 0., atol=1e-12)
        sim.spools.finish(sim.geometry()[0], np.zeros(4), sim.dt)
        self.assertAlmostEqual(sim.spools.slack(sim.geometry()[0])[0], .0005, places=8)
        sim.spools.prepare(sim.dt)
        sim.data.qpos[:2] = origin-directions[0]*.0011
        tension = sim._solve_cables()
        self.assertGreater(tension[0], 0.)
        self.assertLess(tension[0], 26.)
        sim.spools.finish(sim.geometry()[0], tension, sim.dt)
        self.assertLess(sim.spools.slack(sim.geometry()[0])[0], 1e-8)
        self.assertAlmostEqual(sim.spools.position[0], 0., places=7)

    def test_overload_payout_is_force_limited(self):
        sim = XL330Adapter(SIMULATOR/'params.yaml', ORDER, MotorDynamicsConfig(randomize=False))
        sim.reset([.5,.5])
        distances, directions = sim.geometry()
        sim.spools.lengths = distances+np.array([0,1,1,1])
        sim.spools.prepare(sim.dt)
        sim.data.qpos[:2] -= directions[0]*.1
        tension = sim._solve_cables()
        self.assertAlmostEqual(tension[0], 26., places=7)
        sim.spools.finish(sim.geometry()[0], tension, sim.dt)
        self.assertLess(sim.spools.position[0], 0.)
        self.assertTrue(np.all(sim.spools.lengths >= sim.geometry()[0]-1e-10))

    def test_anchors_keep_raw_locations_and_order(self):
        sim = XL330Adapter(SIMULATOR/'params.yaml', ORDER)
        old_center = np.array([-.285, -.415])
        np.testing.assert_allclose(sim.anchors+BOARD_CENTER,
                                  (core.anchors_for(sim.p)+old_center)[[2,3,1,0]])
        np.testing.assert_array_equal(normalize(BOARD_LOW), [0,0])
        np.testing.assert_array_equal(normalize(BOARD_HIGH), [1,1])
        with self.assertRaises(ValueError):
            XL330Adapter(SIMULATOR/'params.yaml', (18,18,17,16))

    def test_seeded_randomization_and_dynamics(self):
        envs = [ResetPolicyEnv(TrainingConfig(legacy_anchor_order=ORDER)) for _ in range(2)]
        first = []
        for env in envs:
            obs, info = env.reset(seed=124)
            first.append(info['physics'])
        self.assertEqual(first[0], first[1])
        np.testing.assert_array_equal(first[0]['slack_m'], np.zeros(4))
        self.assertEqual(first[0]['rated_stall_torque_nm'], .52)
        for action in ([1,0,0,-1], [0,1,-1,0], [0,0,0,0]):
            outputs = [e.step(action) for e in envs]
            np.testing.assert_array_equal(outputs[0][0], outputs[1][0])
            self.assertTrue(np.isfinite(outputs[0][0]).all())
        _, next_info = envs[0].reset()
        self.assertNotEqual(first[0], next_info['physics'])

    def test_fixed_physics_and_boundary(self):
        cfg = TrainingConfig(legacy_anchor_order=ORDER,
                             dynamics=MotorDynamicsConfig(randomize=False))
        env = ResetPolicyEnv(cfg)
        _, a = env.reset(seed=1)
        _, b = env.reset(seed=2)
        self.assertEqual(a['physics'], b['physics'])
        env.sim.data.qpos[0] = .30
        _, _, terminated, truncated, info = env.step(np.zeros(4))
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info['termination_reason'], 'control_boundary')

    def test_invalid_action_and_configuration(self):
        bank = SpoolBank(MotorDynamicsConfig(), np.ones(4))
        for action in ([1,2,3,4], [0,0,0], [np.nan,0,0,0]):
            with self.assertRaises(ValueError):
                bank.command(action)
        for cfg in (MotorDynamicsConfig(spool_radius_m=0),
                    MotorDynamicsConfig(friction_range=(.3,.1)),
                    MotorDynamicsConfig(string_diameter_m=0),
                    MotorDynamicsConfig(supply_voltage_v=7)):
            with self.assertRaises(ValueError):
                cfg.validate()

if __name__ == '__main__':
    unittest.main()
