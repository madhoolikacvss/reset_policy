"""Validated tool boundary; deliberately has no direct motor control API."""
import math

LEVELS = {'release_full': -1.0, 'release_half': -0.5, 'release_fine': -0.1,
          'hold': 0.0, 'pull_fine': 0.1, 'pull_half': 0.5, 'pull_full': 1.0}
MOTORS = ('16', '17', '18', '19')
TOOL = {'name': 'move_strings', 'description': 'One safety-filtered environment step.',
        'parameters': {'type': 'object', 'properties': {
            m: {'type': 'string', 'enum': list(LEVELS)} for m in MOTORS},
            'required': list(MOTORS), 'additionalProperties': False}}


def decode(call):
    if not isinstance(call, dict) or set(call) != {'name', 'arguments'}:
        raise ValueError('Expected exactly name and arguments')
    args = call['arguments']
    if call['name'] != TOOL['name'] or not isinstance(args, dict) or set(args) != set(MOTORS):
        raise ValueError('Invalid tool or motor keys')
    if any(not isinstance(v, str) or v not in LEVELS for v in args.values()):
        raise ValueError('Unknown motion primitive')
    return [LEVELS[args[m]] for m in MOTORS]


def guarded_filter(env, original):
    """Fail closed at the exact filter invocation, including missing telemetry."""
    def apply(action):
        if env.safety_filter is None:
            raise RuntimeError('Safety filter is required')
        result = original(action)
        safe_action = result['action']
        if (result['reason'] == 'no_filter' or len(safe_action) != len(MOTORS)
                or not all(math.isfinite(float(v)) and abs(float(v)) <= 1 for v in safe_action)):
            raise RuntimeError('Safety filter unavailable or returned invalid action')
        return result
    return apply
