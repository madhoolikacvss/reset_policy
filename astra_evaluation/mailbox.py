"""Atomic local requests and replies using files available in the Codex sandbox."""
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import stat
import time

POLL_SECONDS = 0.05
MAX_REQUEST = 4096
REQUEST_NAME = re.compile(r'[0-9a-f]{32}\.request')


def publish(path, data):
    temporary = path.with_suffix('.tmp')
    with temporary.open('x') as stream:
        stream.write(data)
    temporary.replace(path)


def terminal_path(directory, key):
    digest = hashlib.sha256(key.encode()).hexdigest()
    return directory / f'terminal-{digest}.json'


def send(directory, request, *, timeout=180):
    identifier = secrets.token_hex(16)
    request_path = directory / (identifier + '.request')
    reply = directory / (identifier + '.reply')
    stopped = directory / 'closed'
    def after_close():
        if request['op'] == 'observe':
            try:
                return json.loads(terminal_path(directory, request['key']).read_text())
            except FileNotFoundError:
                pass
        raise ConnectionRefusedError('Evaluation mailbox closed')

    if stopped.exists():
        return after_close()
    publish(request_path, json.dumps(request))
    deadline = time.monotonic() + timeout
    try:
        while True:
            try:
                return json.loads(reply.read_text())
            except FileNotFoundError:
                if stopped.exists():
                    # Check again because the final reply is published before the close marker.
                    try:
                        return json.loads(reply.read_text())
                    except FileNotFoundError:
                        return after_close()
                if time.monotonic() >= deadline:
                    raise TimeoutError('No reply. Check status or observe before making another request.')
                time.sleep(POLL_SECONDS)
    finally:
        request_path.unlink(missing_ok=True)
        reply.unlink(missing_ok=True)


def read_request(path: Path):
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError('Expected a regular request file')
        payload = stream.read(MAX_REQUEST + 1)
        if len(payload) > MAX_REQUEST:
            raise ValueError('Request exceeds size limit')
        return json.loads(payload)
