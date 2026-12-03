"""Deterministic, dependency-free apparatus for protocol tests and chat dry runs."""
import math
from .tools import MOTORS

# Keep fake coordinates independent of hardware calibration and execution.
GOALS = ((0.20, 0.20), (0.75, 0.20), (0.75, 0.75), (0.20, 0.75), (0.50, 0.50))


class FakeRig:
    goals = GOALS
    threshold = 0.005
    manifest = {'video': False, 'synthetic': True}

    def __init__(self, max_steps, before_write):
        self.position = [0.5, 0.5]
        self.max_steps = max_steps
        self.before_write = before_write

    def observe(self):
        return [*self.position, 0.0, *self.goal, *([0.0] * 15)]

    def begin(self, episode):
        self.goal = self.goals[(episode - 1) % len(self.goals)]
        self.count = 0
        return self.observe(), {'distance_to_goal': math.dist(self.position, self.goal)}

    def monitor(self):
        return None

    def step(self, action):
        self.before_write()
        self.count += 1
        executed = [max(-0.5, min(0.5, value)) for value in action]
        assert len(executed) == len(MOTORS)
        self.position[0] += (executed[2] - executed[3]) * 0.03
        self.position[1] += (executed[0] - executed[1]) * 0.03
        distance = math.dist(self.position, self.goal)
        success = distance < self.threshold
        outside = any(not 0 <= value <= 1 for value in self.position)
        truncated = self.count >= self.max_steps
        reason = 'out_of_bounds' if outside else 'goal_reached' if success else 'max_steps' if truncated else None
        return self.observe(), -distance, outside or success, truncated, {
            'distance_to_goal': distance, 'executed_action': executed,
            'action_modified': executed != action, 'safety_reason': 'fake_bound',
            'termination_reason': reason,
        }

    def record_step(self, count, row):
        pass

    def capture_frame(self):
        pass

    def quiesce(self):
        pass

    def end(self):
        pass
