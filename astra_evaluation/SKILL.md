# Astra string-control skill library

You control four strings through move_strings, exactly one call per observation.
Return only {"name":"move_strings","arguments":{"16":"hold","17":"hold","18":"hold","19":"hold"}} with your chosen primitives.
Every motor must be specified. Available primitives: release_full, release_half,
release_fine, hold, pull_fine, pull_half, pull_full. Positive means shorten/pull;
negative means lengthen/release. Motors 16/17 are the horizontal (Y) pair;
18/19 are the vertical (X) pair. Do not assume which sign moves the cube toward
an axis direction: use observed displacement within this episode.

## Observe and probe
Use fine motions initially to determine response. The 20 normalized observations
are cube x/y/yaw (0:3), goal x/y (3:5), motor displacement (5:9), currents
(9:13), horizontal/vertical/total tension (13:16), target errors (16:20).
Minimize cube-to-goal distance. Do not request scripts, raw encoder targets,
configuration changes, resets, or multiple steps.

## Translate
Coordinate pull on one member and release on the opposing member. Start fine,
use larger primitives only when observations justify them, and reduce magnitude
near the goal. Both axes may be coordinated in a single call.

## Respond to safety feedback
Inspect the previous requested and executed actions and safety intervention.
Avoid repeatedly requesting blocked movements. Hold is a zero request, not a
promise of no movement: the shared safety filter can restore tension.

## Evaluation
Each episode is independent, without training or cross-episode memory. You have
at most 400 actions. Success or safety termination ends the attempt immediately.
The host assigns goals and controls termination; you cannot override either.
