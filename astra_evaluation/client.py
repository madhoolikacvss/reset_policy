"""Local Codex chat client for the evaluation process."""
import argparse
import json
from pathlib import Path
import sys

from .mailbox import send
from .tools import MOTORS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mailbox', type=Path, required=True)
    commands = parser.add_subparsers(dest='op', required=True)
    for op in ('status', 'stop', 'next'):
        commands.add_parser(op).add_argument('--run', type=Path, required=True)
    commands.add_parser('observe').add_argument('key')
    move = commands.add_parser('move')
    move.add_argument('key')
    move.add_argument('ticket')
    for motor in MOTORS:
        move.add_argument(f'motor_{motor}', metavar=f'MOTOR_{motor}')
    args = parser.parse_args()
    try:
        if args.op == 'status' and (args.run / 'status.json').is_file():
            print((args.run / 'status.json').read_text().strip())
            return 0
        key = (args.run / 'operator.key').read_text().strip() if hasattr(args, 'run') else args.key
        request = {'op': args.op, 'key': key}
        if args.op == 'move':
            request.update(ticket=args.ticket, call={'name': 'move_strings', 'arguments': {
                motor: getattr(args, f'motor_{motor}') for motor in MOTORS}})
        try:
            result = send(args.mailbox, request)
        except (FileNotFoundError, ConnectionRefusedError):
            if args.op != 'status':
                raise
            result = json.loads((args.run / 'status.json').read_text())
        print(json.dumps(result))
        return int('error' in result)
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
