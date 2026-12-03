"""Own one evaluation run and serve local Codex chat commands through a local mailbox."""
import argparse
from contextlib import ExitStack
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import queue
import secrets
import signal
import sys
import threading
import time
from dataclasses import dataclass, field

from .mailbox import POLL_SECONDS, REQUEST_NAME, publish, read_request, terminal_path
from .tools import decode

POLL_INTERVAL = 0.5
ROOT = Path(__file__).resolve().parents[1]


def serial(value):
    if hasattr(value, 'tolist'):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def encode(value):
    return json.dumps(value, default=serial, allow_nan=False)


def write(stream, value):
    stream.write(encode(value) + '\n')
    stream.flush()


def matches(value, token):
    return isinstance(value, str) and value.isascii() and hmac.compare_digest(value, token)


def observation(value):
    values = [float(item) for item in value]
    if len(values) != 20 or not all(map(math.isfinite, values)):
        raise RuntimeError('Missing or invalid observation')
    return values


class Rejected(Exception):
    """An invalid request that leaves the apparatus state unchanged."""


class Stopping(Exception):
    """An operator stop interrupted work before another write."""


@dataclass
class Episode:
    number: int
    goal: tuple
    controller: str = field(default_factory=secrets.token_urlsafe)
    started: float = field(default_factory=time.monotonic)
    steps: int = 0
    total_reward: float = 0.0
    interventions: int = 0
    obs: list = field(default_factory=list)
    info: dict = field(default_factory=dict)
    feedback: dict | None = None
    outcome: dict | None = None
    ticket: str = ''
    deadline: float = 0.0
    delivered: float | None = None


@dataclass
class Work:
    op: str
    call: dict | None = None
    action: list | None = None
    latency: float | None = None
    done: threading.Event = field(default_factory=threading.Event)
    reply: dict = field(default_factory=dict)


class Evaluation:
    def __init__(self, output, episodes, steps, timeout):
        self.output = output
        self.started = time.monotonic()
        self.limit = episodes
        self.max_steps = steps
        self.timeout = timeout
        self.admin = secrets.token_urlsafe()
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.pending = queue.Queue(maxsize=1)
        self.phase = 'initializing'
        self.current = None
        self.completed = 0
        self.message = None
        self.command_deadline = None

    def status(self):
        return {'state': self.phase, 'completed': self.completed, 'scheduled': self.limit,
                'episode': self.current.number if self.current else None,
                'step': self.current.steps if self.current else None, 'message': self.message,
                'run_wall_time_s': time.monotonic() - self.started,
                'stop_requested': self.stop.is_set() and self.phase not in ('completed', 'failed')}

    def controller_view(self, episode):
        if episode.outcome is not None:
            return {'state': 'episode_ended', 'outcome': episode.outcome, 'feedback': episode.feedback}
        if self.phase != 'ready' or self.stop.is_set():
            return {'state': 'stopping' if self.stop.is_set() else self.phase}
        if time.monotonic() >= episode.deadline:
            raise Rejected('Decision expired')
        if episode.delivered is None:
            episode.delivered = time.monotonic()
        return {'state': 'ready', 'ticket': episode.ticket, 'step': episode.steps + 1,
                'observation': episode.obs, 'feedback': episode.feedback}

    def dispatch(self, request):
        if not isinstance(request, dict):
            raise Rejected('Expected a request object')
        op = request.get('op')
        fields = {'status': set(), 'stop': set(), 'next': set(), 'observe': set(), 'move': {'ticket', 'call'}}
        if not isinstance(op, str) or op not in fields or set(request) != {'op', 'key'} | set(fields[op]):
            raise Rejected('Invalid request fields')
        with self.lock:
            if op in ('status', 'stop', 'next'):
                if not matches(request['key'], self.admin):
                    raise Rejected('Operator capability required')
                if op == 'status':
                    return self.status()
                if op == 'stop':
                    self.stop.set()
                    return self.status()
                if self.phase != 'between_episodes' or self.stop.is_set():
                    raise Rejected('Cannot open an episode in the current state')
                self.phase = 'resetting'
                work = Work(op)
            else:
                ep = self.current
                if ep is None or not matches(request['key'], ep.controller):
                    raise Rejected('Episode capability expired or invalid')
                if op == 'observe':
                    return self.controller_view(ep)
                if self.phase != 'ready' or self.stop.is_set():
                    raise Rejected('No movement can be accepted in the current state')
                remaining = ep.deadline - time.monotonic()
                if remaining <= 0 or ep.delivered is None or not matches(request['ticket'], ep.ticket):
                    raise Rejected('Stale, expired or already-consumed observation')
                try:
                    action = decode(request['call'])
                except ValueError as exc:
                    raise Rejected(str(exc)) from exc
                work = Work(op, request['call'], action, time.monotonic() - ep.delivered)
                self.command_deadline = ep.deadline
                ep.ticket = ''
                self.phase = 'moving'
            self.pending.put_nowait(work)
        return work

    def before_write(self):
        if self.stop.is_set():
            raise Stopping('Operator stop')
        if self.command_deadline is not None and time.monotonic() >= self.command_deadline:
            reason = 'Reset exceeded timeout' if self.phase == 'resetting' else 'Decision expired before motor write'
            raise RuntimeError(reason)

    def publish(self, ep):
        self.command_deadline = None
        ep.ticket = secrets.token_urlsafe()
        ep.deadline = time.monotonic() + self.timeout
        ep.delivered = None
        self.phase = 'ready'

    def begin(self, rig, work):
        self.before_write()
        ep = Episode(self.completed + 1, rig.goals[self.completed % 5])
        with self.lock:
            self.current = ep
        self.command_deadline = ep.started + self.timeout
        obs, ep.info = rig.begin(ep.number)
        ep.obs = observation(obs)
        self.before_write()
        with self.lock:
            self.publish(ep)
        work.reply = {'state': 'ready', 'controller_key': ep.controller}

    def finish(self, rig, ep, reason, *, aborted=False):
        outcome = {
            'episode': ep.number, 'goal_index': (ep.number - 1) % 5, 'goal': ep.goal,
            'steps_attempted': ep.steps, 'total_reward': ep.total_reward,
            'goal_reached': reason == 'goal_reached',
            'final_distance_to_goal': ep.info.get('distance_to_goal'),
            'termination_reason': reason, 'aborted': aborted,
            'safety_interventions': ep.interventions,
            'wall_time_s': time.monotonic() - ep.started,
        }
        write(self.outcomes, outcome)
        with self.lock:
            ep.outcome = outcome
            if not aborted:
                self.completed += 1
        rig.end()

    def move(self, rig, work):
        ep = self.current
        self.before_write()
        safety_termination = rig.monitor()
        if safety_termination:
            ep.info = safety_termination
            self.finish(rig, ep, ep.info['termination_reason'])
            with self.lock:
                self.command_deadline = None
                self.phase = 'between_episodes'
                work.reply = self.controller_view(ep)
            return
        self.before_write()
        with self.lock:
            ep.steps += 1
        row = {'episode': ep.number, 'step': ep.steps, 'observation_before': ep.obs,
               'call': work.call, 'requested_action': work.action, 'decision_latency_s': work.latency}
        write(self.intents, row)
        start = time.monotonic()
        try:
            obs, reward, terminated, truncated, info = rig.step(work.action)
        except Exception as exc:
            write(self.steps, {**row, 'error': str(exc), 'step_wall_time_s': time.monotonic() - start})
            raise
        ep.info = info
        ep.total_reward += float(reward)
        ep.interventions += int(info.get('action_modified', False))
        executed = info.get('executed_action', info.get('executed_actions'))
        row.update(observation_after=obs, reward=reward, info=info, executed_action=executed,
                   step_wall_time_s=time.monotonic() - start)
        write(self.steps, row)
        rig.record_step(ep.steps, row)
        if info.get('hardware_error') or not info.get('execution_success', True) or not info.get('cube_detected', True):
            raise RuntimeError(info.get('execution_error_message') or info.get('termination_reason') or 'Step failed')
        ep.obs = observation(obs)
        rig.capture_frame()
        ep.feedback = {key: row[key] for key in ('requested_action', 'executed_action', 'reward')}
        ep.feedback.update({key: info.get(key) for key in
                            ('distance_to_goal', 'action_modified', 'safety_reason', 'safety_detail')})
        if terminated or truncated or ep.steps >= self.max_steps:
            self.finish(rig, ep, info.get('termination_reason') or 'max_steps')
            with self.lock:
                self.command_deadline = None
                self.phase = 'between_episodes'
                work.reply = self.controller_view(ep)
        else:
            with self.lock:
                self.publish(ep)
                # Read explicitly so latency starts with the next observation request.
                work.reply = {'state': 'ready'}

    def serve(self, create_rig):
        work = None
        final_phase = 'failed'
        try:
            with ExitStack() as stack:
                self.steps = stack.enter_context((self.output / 'steps.jsonl').open('x'))
                self.intents = stack.enter_context((self.output / 'intents.jsonl').open('x'))
                self.outcomes = stack.enter_context((self.output / 'episodes.jsonl').open('x'))
                rig = None
                try:
                    rig = create_rig(stack, self.before_write)
                    with self.lock:
                        self.phase = 'between_episodes'
                    idle_since = time.monotonic()
                    while not self.stop.is_set() and self.completed < self.limit:
                        try:
                            work = self.pending.get(timeout=POLL_INTERVAL)
                        except queue.Empty:
                            ep = self.current
                            if ep and ep.outcome is None and time.monotonic() >= ep.deadline:
                                raise RuntimeError('Decision timeout')
                            if (ep is None or ep.outcome is not None) and time.monotonic() - idle_since >= self.timeout:
                                raise RuntimeError('Operator/controller handoff timeout')
                            termination = rig.monitor()
                            if ep and ep.outcome is None and termination:
                                ep.info = termination
                                self.finish(rig, ep, ep.info['termination_reason'])
                                with self.lock:
                                    # A request may already be queued. Its phase blocks a new lease.
                                    if self.phase == 'ready':
                                        self.phase = 'between_episodes'
                                idle_since = time.monotonic()
                            continue
                        if work.op == 'next':
                            self.begin(rig, work)
                        elif self.current.outcome is not None:
                            with self.lock:
                                self.command_deadline = None
                                self.phase = 'between_episodes'
                                work.reply = self.controller_view(self.current)
                        else:
                            self.move(rig, work)
                        idle_since = time.monotonic()
                        work.done.set()
                        work = None
                    final_phase = 'completed' if self.completed == self.limit else 'stopped'
                except Stopping:
                    final_phase = 'stopped'
                finally:
                    self.stop.set()
                    with self.lock:
                        self.phase = 'cleaning_up'
                    if rig is not None:
                        exc = sys.exception()
                        if exc is not None or final_phase != 'completed':
                            try:
                                rig.quiesce()
                            finally:
                                if self.current and self.current.outcome is None:
                                    reason = str(exc) if exc and not isinstance(exc, Stopping) else 'operator_stop'
                                    self.finish(rig, self.current, reason, aborted=True)
        except Exception as exc:
            self.message = f'{type(exc).__name__}: {exc}'
            print(self.message, file=sys.stderr)
            final_phase = 'failed'
        finally:
            self.stop.set()
            with self.lock:
                self.phase = final_phase
            for pending in (work, None if self.pending.empty() else self.pending.get_nowait()):
                if pending:
                    pending.reply = {'state': final_phase, 'error': self.message or 'Run ended'}
                    pending.done.set()
            temporary = self.output / 'status.tmp'
            temporary.write_text(encode(self.status()) + '\n')
            temporary.replace(self.output / 'status.json')
        return final_phase


def mailbox_loop(directory, evaluation, done):
    pending = {}
    while True:
        for path in directory.iterdir():
            if not REQUEST_NAME.fullmatch(path.name):
                continue
            try:
                request = read_request(path)
                if done.is_set():
                    raise Rejected('Run ended')
                response = evaluation.dispatch(request)
            except FileNotFoundError:
                continue
            except (OSError, Rejected, ValueError, RecursionError) as exc:
                response = {'error': str(exc)}
            finally:
                path.unlink(missing_ok=True)
            reply = path.with_suffix('.reply')
            if reply not in pending:
                pending[reply] = response
        for reply, response in list(pending.items()):
            if isinstance(response, Work):
                if not response.done.is_set():
                    continue
                response = response.reply
            publish(reply, encode(response))
            del pending[reply]
        if done.wait(POLL_SECONDS) and not pending:
            break
    ep = evaluation.current
    if ep and ep.outcome is not None:
        publish(terminal_path(directory, ep.controller), encode(evaluation.controller_view(ep)))
    publish(directory / 'closed', '')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='New run directory')
    parser.add_argument('--mailbox', type=Path, required=True, help='New local mailbox directory')
    parser.add_argument('--hardware', choices=('pilot', 'full'), help='Explicit physical run mode')
    parser.add_argument('--episodes', type=int, help='Fake or pilot only')
    parser.add_argument('--steps', type=int, help='Fake or pilot only')
    parser.add_argument('--timeout', type=float, default=120)
    parser.add_argument('--no-video', action='store_true')
    args = parser.parse_args()
    if args.hardware == 'full' and (args.episodes is not None or args.steps is not None or args.no_video):
        parser.error('Full evaluation requires 100 episodes, 400 steps and video')
    episodes = args.episodes if args.episodes is not None else (1 if args.hardware == 'pilot' else 100)
    steps = args.steps if args.steps is not None else (5 if args.hardware == 'pilot' else 400)
    if not (1 <= episodes <= 100 and 1 <= steps <= 400 and math.isfinite(args.timeout) and args.timeout > 0):
        parser.error('Invalid schedule or timeout')
    if args.hardware == 'pilot' and (episodes != 1 or steps > 5):
        parser.error('The supervised pilot allows one episode and at most five steps')
    os.umask(0o077)
    args.output.mkdir(parents=True, exist_ok=False)
    instructions = Path(__file__).with_name('SKILL.md').read_bytes()
    (args.output / 'controller_instructions.md').write_bytes(instructions)
    evaluation = Evaluation(args.output, episodes, steps, args.timeout)
    (args.output / 'operator.key').write_text(evaluation.admin + '\n')
    (args.output / 'pid').write_text(str(os.getpid()) + '\n')
    args.mailbox.mkdir()
    for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, lambda *_: evaluation.stop.set())

    def create_rig(stack, before_write):
        if args.hardware:
            sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'src/scripts')]
            from .hardware import HardwareRig
            rig = HardwareRig(stack, args.output, steps, before_write, video=not args.no_video)
        else:
            from .fake import FakeRig
            rig = FakeRig(steps, before_write)
        manifest = {
            'mode': args.hardware or 'fake', 'controller': 'local Codex chat',
            'requested_model': 'gpt-6.2-astra', 'conversation_fork': 'none',
            'controller_instructions_sha256': hashlib.sha256(instructions).hexdigest(),
            'episodes': episodes, 'max_steps': steps, 'decision_timeout_s': args.timeout,
            'goals_m': rig.goals, 'actual_success_threshold_m': rig.threshold, **rig.manifest,
        }
        (args.output / 'manifest.json').write_text(encode(manifest) + '\n')
        return rig

    done = threading.Event()

    def serve_mailbox():
        try:
            mailbox_loop(args.mailbox, evaluation, done)
        except Exception as exc:
            evaluation.stop.set()
            print(f'Mailbox failure: {exc}', file=sys.stderr)

    worker = threading.Thread(target=serve_mailbox)
    worker.start()
    try:
        print(f'Listening in {args.mailbox}', flush=True)
        return 1 if evaluation.serve(create_rig) == 'failed' else 0
    finally:
        done.set()
        worker.join()


if __name__ == '__main__':
    sys.exit(main())
