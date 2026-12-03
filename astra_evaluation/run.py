"""Run from repository root: python -m astra_evaluation.run --help."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import time
from .tools import TOOL, decode, guarded_filter

ROOT = Path(__file__).resolve().parents[1]


def serial(value):
    if hasattr(value, 'tolist'):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def write(stream, value):
    stream.write(json.dumps(value, default=serial) + '\n')
    stream.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bridge', required=True, help='JSON argv array for an Astra inference adapter')
    parser.add_argument('--model', required=True, help='Actual provider model identifier, recorded verbatim')
    parser.add_argument('--output', type=Path, required=True, help='New run directory')
    parser.add_argument('--timeout', type=float, default=120)
    parser.add_argument('--no-video', action='store_true')
    args = parser.parse_args()
    command = json.loads(args.bridge)
    if not isinstance(command, list) or not command or not all(isinstance(x, str) for x in command):
        parser.error('--bridge must be a nonempty JSON array of strings')
    if args.timeout <= 0:
        parser.error('--timeout must be positive')
    args.output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(ROOT / 'src'))
    sys.path.insert(0, str(ROOT / 'src/scripts'))
    from main_sac import create_environment
    from reset_policy.config import config
    from reset_policy.logging.sac_logger import SACLogger
    from reset_policy.logging.video_recorder import EpisodeVideoRecorder
    if len(config.environment.fixed_goals) != 5:
        raise ValueError('Evaluation requires exactly five fixed goals')
    config.environment.use_fixed_goals = True
    config.environment.max_steps = 400
    env = cameras = port = video = logger = None
    try:
        env, cameras, executor, port = create_environment()
        env._apply_safety_filter = guarded_filter(env, env._apply_safety_filter)
        env.renderer.save_dir = args.output / 'renderings'
        env.renderer.save_dir.mkdir()
        logger = SACLogger(args.output / 'rl_compatible')
        if not args.no_video:
            video = EpisodeVideoRecorder(save_dir=args.output / 'videos')
        manifest = {'model': args.model, 'bridge': command, 'episodes': 100,
                    'max_steps': 400, 'actual_success_threshold': env.goal_success_threshold,
                    'video': not args.no_video,
                    'config': {k: asdict(getattr(config, k)) for k in ('motor','dynamixel','safety','environment')}}
        (args.output / 'manifest.json').write_text(json.dumps(manifest, default=serial, indent=2))
        skill = Path(__file__).with_name('SKILL.md').read_text()
        with (args.output / 'steps.jsonl').open('w') as steps, (args.output / 'episodes.jsonl').open('w') as episodes:
            for episode in range(1, 101):
                started = time.monotonic()
                count, total, interventions = 0, 0.0, 0
                info = {}
                reason = 'aborted'
                try:
                    obs, info = env.reset(options={'episode_num': episode})
                    logger.start_episode(episode)
                    if video:
                        video.start_episode(episode)
                    history = []
                    for count in range(1, 401):
                        request = {'model': args.model, 'instructions': skill, 'tools': [TOOL],
                                   'observation': obs, 'step': count, 'history': history}
                        before = obs.copy()
                        t = time.monotonic()
                        response = subprocess.run(command, input=json.dumps(request, default=serial),
                                                  text=True, capture_output=True, timeout=args.timeout, check=True)
                        call = json.loads(response.stdout)
                        action = decode(call)
                        import numpy as np
                        action = np.asarray(action, dtype=np.float32)
                        obs, reward, terminated, truncated, info = env.step(action)
                        total += reward
                        interventions += int(info.get('action_modified', False))
                        row = {'episode': episode, 'step': count, 'observation_before': before,
                               'call': call, 'requested_action': action, 'observation_after': obs,
                               'reward': reward, 'info': info, 'wall_time_s': time.monotonic()-t}
                        write(steps, row)
                        history.append(row)
                        history = history[-8:]
                        logger.log_step(step_num=count, action_count=executor.action_count,
                                        obs_before=before, action_raw=action, step_info=info)
                        if video:
                            video.capture_frame()
                        if info.get('hardware_error'):
                            raise RuntimeError('Hardware error: evaluation stopped')
                        if terminated or truncated:
                            break
                    reason = info.get('termination_reason') or 'max_steps'
                    env.render()
                except BaseException as exc:
                    reason = type(exc).__name__ + ': ' + str(exc)
                    raise
                finally:
                    write(episodes, {'episode': episode, 'goal_index': (episode-1)%5,
                                     'goal': config.environment.fixed_goals[(episode-1)%5],
                                     'steps_attempted': count, 'total_reward': total,
                                     'goal_reached': info.get('goal_reached', False),
                                     'final_distance_to_goal': info.get('distance_to_goal'),
                                     'termination_reason': reason, 'safety_interventions': interventions,
                                     'wall_time_s': time.monotonic()-started})
                    if video:
                        video.end_episode()
                    logger.close_motor_log()
    finally:
        for resource, method in ((env,'close'), (video,'close'), (logger,'close'), (cameras,'close'), (port,'closePort')):
            if resource is not None:
                try:
                    getattr(resource, method)()
                except Exception as exc:
                    print('Cleanup failed:', exc, file=sys.stderr)


if __name__ == '__main__':
    main()
