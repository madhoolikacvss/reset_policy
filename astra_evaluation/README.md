# Astra evaluation

Run from the repository root with the existing RL dependencies installed:

```powershell
python -m astra_evaluation.run --model YOUR_MODEL_ID --bridge '["python", "path/to/your_astra_adapter.py"]' --output astra_evaluation/runs/run_001
python -m unittest astra_evaluation.test_tools
```

The adapter is the remaining service-specific integration: it reads one JSON request
from stdin, calls your Astra inference service, and prints exactly one JSON tool
call to stdout. Send diagnostics to stderr. Use the supplied instructions, tools,
observation, and within-episode history. Do not retain cross-episode memory.
No Astra endpoint or API model identifier is assumed or bundled. The bridge is a
trusted local program, not model-generated executable code. Keep credentials in
its environment. A bridge process is started for every decision; a timeout,
invalid response, or nonzero exit aborts the run without retrying motor commands.

The harness performs 100 attempts, cycling the existing five goals in order
(20 attempts per goal), with up to 400 steps each. Shared RL success and safety
termination remain authoritative. Normal resets preserve the cube position;
the existing out-of-bounds reset may reposition it. Rotation does not guarantee
a large starting distance if previous attempts fail. No SAC training, HER,
checkpoint loading, or parameter updates occur.

The skill library is SKILL.md. The model chooses named per-motor primitives,
which the host maps to bounded normalized actions. This discretizes SAC's
continuous action space; account for that restriction when comparing results.
All commands pass through the existing environment safety filter and Dynamixel
executor. Missing safety filtering aborts evaluation. Existing reset/reposition
behavior is reused and is not a model-accessible tool.

Outputs include manifest.json (configuration and actual success threshold),
steps.jsonl (tool decisions, observations, latency, rewards, executed actions and
safety details), episodes.jsonl (outcomes including aborted attempts), the shared
SAC per-step motor CSVs under rl_compatible/, camera MP4s and board renderings.
The shared logger also creates unused SAC training/episode CSV headers; evaluation
summaries are in episodes.jsonl. Executor diagnostics retain their existing paths.
Video uses the existing per-step capture cadence, so inference latency is not
represented as real-time video. --no-video explicitly disables recording.

The runtime environment currently uses a 0.005 m success threshold, although
config declares 0.03 m; this harness preserves runtime behavior and records it.
The model is given the same normalized observation vector, plus within-episode
feedback. No cross-episode model history is carried over.

Hardware execution has not been validated by the offline tests. Run only on the
configured apparatus. The shared factory's initialization cleanup limitations
remain: if initialization fails before returning resources, its caller cannot
close those unreturned resources. Evaluation is not automatically resumed after
an abort, so incomplete runs do not count as 100 completed attempts.
