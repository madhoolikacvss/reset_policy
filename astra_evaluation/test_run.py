import concurrent.futures
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

from astra_evaluation.mailbox import send
from astra_evaluation.tools import MOTORS


HOLD = {'name': 'move_strings', 'arguments': dict.fromkeys(MOTORS, 'hold')}


class ProtocolTests(unittest.TestCase):
    def start(self, *, episodes=2, steps=2, timeout=5):
        parent = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.mailbox = parent / 'chat'
        self.output = parent / 'run'
        self.process = subprocess.Popen([
            sys.executable, '-m', 'astra_evaluation.run', '--mailbox', str(self.mailbox),
            '--output', str(self.output), '--episodes', str(episodes), '--steps', str(steps),
            '--timeout', str(timeout),
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(self.shutdown)
        deadline = time.monotonic() + 3
        while not (self.output / 'manifest.json').exists():
            self.assertIsNone(self.process.poll())
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.01)
        self.admin = (self.output / 'operator.key').read_text().strip()
        self.assertEqual(self.op('status')['state'], 'between_episodes')

    def shutdown(self):
        if self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=5)

    def op(self, name, **fields):
        fields.setdefault('key', self.admin)
        return send(self.mailbox, {'op': name, **fields}, timeout=5)

    def move(self, key, ticket, call=HOLD):
        return self.op('move', key=key, ticket=ticket, call=call)

    def log(self, name):
        return [json.loads(line) for line in (self.output / name).read_text().splitlines()]

    def test_exclusive_ticket_and_episode_rollover(self):
        self.start()
        key = self.op('next')['controller_key']
        self.assertIn('error', self.op('next'))
        self.assertIn('error', self.op('stop', key=key))
        first = self.op('observe', key=key)
        ticket = first['ticket']
        self.assertEqual(ticket, self.op('observe', key=key)['ticket'])
        self.assertIn('error', self.move(key, ticket, {'name': 'raw_write', 'arguments': {}}))
        action = {'name': 'move_strings', 'arguments': dict(zip(MOTORS, (
            'pull_full', 'release_full', 'hold', 'hold')))}
        with concurrent.futures.ThreadPoolExecutor() as pool:
            replies = list(pool.map(lambda _: self.move(key, ticket, action), range(5)))
        self.assertEqual(sum(reply.get('state') == 'ready' for reply in replies), 1)
        self.assertEqual(len(self.log('intents.jsonl')), 1)
        next_obs = self.op('observe', key=key)
        self.assertEqual(next_obs['feedback']['executed_action'], [0.5, -0.5, 0, 0])
        self.assertIn('error', self.move(key, ticket))
        self.assertEqual(self.move(key, next_obs['ticket'])['state'], 'episode_ended')
        new_key = self.op('next')['controller_key']
        self.assertNotEqual(key, new_key)
        self.assertIn('error', self.op('observe', key=key))
        new_obs = self.op('observe', key=new_key)
        self.assertIsNone(new_obs['feedback'])
        self.assertEqual(new_obs['observation'][:2], next_obs['observation'][:2])
        self.assertIn('error', self.move(new_key, next_obs['ticket']))
        self.assertEqual(self.move(new_key, new_obs['ticket'])['state'], 'ready')
        final = self.op('observe', key=new_key)
        self.assertEqual(self.move(new_key, final['ticket'])['state'], 'episode_ended')
        self.assertEqual(self.process.wait(timeout=5), 0)
        self.assertEqual(self.op('observe', key=new_key)['state'], 'episode_ended')
        self.assertEqual([ep['goal_index'] for ep in self.log('episodes.jsonl')], [0, 1])

    def test_stop_invalidates_active_episode(self):
        self.start()
        key = self.op('next')['controller_key']
        self.op('observe', key=key)
        self.assertTrue(self.op('stop')['stop_requested'])
        self.assertEqual(self.process.wait(timeout=5), 0)
        self.assertEqual(self.log('steps.jsonl'), [])
        self.assertEqual(self.log('episodes.jsonl')[0]['termination_reason'], 'operator_stop')
        self.assertEqual(self.op('observe', key=key)['state'], 'episode_ended')

    def test_decision_timeout(self):
        self.start(timeout=0.7)
        key = self.op('next')['controller_key']
        self.op('observe', key=key)
        self.assertEqual(self.process.wait(timeout=5), 1)
        self.assertEqual(self.log('intents.jsonl'), [])
        episode = self.log('episodes.jsonl')[0]
        self.assertTrue(episode['aborted'])
        self.assertEqual(episode['termination_reason'], 'Decision timeout')

    def test_full_goal_rotation(self):
        self.start(episodes=100, steps=1)
        for _ in range(100):
            key = self.op('next')['controller_key']
            obs = self.op('observe', key=key)
            self.assertEqual(self.move(key, obs['ticket'])['state'], 'episode_ended')
        self.assertEqual(self.process.wait(timeout=5), 0)
        self.assertEqual([ep['goal_index'] for ep in self.log('episodes.jsonl')], list(range(5)) * 20)
        self.assertEqual(len(self.log('steps.jsonl')), 100)


if __name__ == '__main__':
    unittest.main()
