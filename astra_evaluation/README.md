# Astra cube-positioning evaluation

A persistent local Python process owns the apparatus and runs the SAC environment. This Codex chat coordinates the run and starts one fresh `gpt-6.2-astra` subagent per episode. The controller uses a local filesystem mailbox through `astra_evaluation.client`. The mailbox works inside the chat sandbox without network access or inference API credentials.

## Offline startup

From the repository root, in one terminal:

```bash
BASE=$(mktemp -d /tmp/astra-fake.XXXXXX)
printf 'BASE=%s\n' "$BASE"
python -m astra_evaluation.run --mailbox "$BASE/chat" --output "$BASE/run" --episodes 2 --steps 2
```

Use the printed directory as `BASE` in the coordinator's terminal or shell commands. The default without `--hardware` is a synthetic apparatus and imports no hardware dependencies. Run protocol and validation tests with:

```bash
python -m unittest astra_evaluation.test_tools astra_evaluation.test_run
```

With the lab dependencies installed, run the mocked safety and cleanup tests as well.

```bash
MPLCONFIGDIR=/tmp/astra-mpl /home/madhoolika/miniconda3/envs/reset/bin/python \
  -m unittest astra_evaluation.test_hardware
```

## Start and monitor episodes from Codex

Run the following as the coordinator before starting an agent. These commands assume `BASE` identifies the active fake, pilot, or full run.

```bash
python -m astra_evaluation.client --mailbox "$BASE/chat" status --run "$BASE/run"
python -m astra_evaluation.client --mailbox "$BASE/chat" next --run "$BASE/run"
```

Wait for `between_episodes` before `next`. The service assigns the goal, resets the environment, then returns a new `controller_key`. Open exactly one Codex subagent with `model=gpt-6.2-astra` and `fork_turns=none`. Give it the exact text of the frozen `controller_instructions.md` in the output directory, the absolute mailbox path, and that episode's key. Use the same prompt template and model settings throughout. Provide no earlier outcomes, actions, or strategies. After the agent returns a terminal state, check coordinator status and wait for that agent to finish before opening the next episode. The server automatically exits after the scheduled attempts. A controller can reread its current observation, and the final controller can recover its terminal response after shutdown with `observe`.

One capability can act at a time. `observe` returns the same ticket until it is used or expires. `move` validates the four named primitives and consumes the ticket before queuing one step. Concurrent submissions, old tickets, and old episode keys cannot trigger another write. If a client loses a response, use `observe` or coordinator `status` before proceeding. The owner enforces the 120-second default limit for decisions, reset/recovery, and coordinator handoffs. A client exit does not cancel an accepted command.

### Episode history access

Fresh context and the controller protocol prevent prior episodes from being included in the prompt or returned through prior episode keys. In this workspace a fresh subagent could read an owner-only synthetic file as the same OS UID (1004). The agents share filesystem access. Permissions such as `0700` and `0600` protect against other local users, and a normal subagent could still read accessible historical logs or the operator capability. The fixed instructions prohibit this. Strict isolation would require an independently enforced broker and a controller identity or filesystem sandbox that cannot read the run artifacts, modify the owner code, or open hardware devices. That deployment has not been verified here. The server also cannot attest to which model or chat agent holds a capability. [Codex subagent settings](https://learn.chatgpt.com/docs/agent-configuration/subagents)

## Lab preflight and supervised pilot

On `lambda-dual`, the Conda environment at `/home/madhoolika/miniconda3/envs/reset` passed the import and device permission checks from the host. The tracking camera (serial `144223023540`) resolved to `/dev/video20`, and the recording camera (serial `243623021110`) to `/dev/video22`. Node numbers can change. The configured Dynamixel adapter is FTDI `FT89FK0C` at 1 Mbps, protocol 2.0, with expected IDs 16–19. Run this read-only check in the lab host terminal. It queries camera device metadata and checks serial permissions without opening the motor bus.

```bash
RL_PY=/home/madhoolika/miniconda3/envs/reset/bin/python
MPLCONFIGDIR=/tmp/astra-mpl "$RL_PY" -m astra_evaluation.preflight
```

Exit status 0 confirms imports, configuration files, and device permissions. Motor IDs, live motor telemetry, camera frames, tag tracking, initial alignment, movement, recovery, and torque-off behavior still require the supervised pilot. The agent sandbox may hide device nodes. Run the hardware owner in the lab host terminal and give both shells access to the same `BASE` directory.

After explicit authorization to begin the supervised pilot, stop any SAC training or other motor utilities, verify the apparatus and physical power cutoff, and position the cube within the board with both tags visible. Run this from the repository root in a host terminal and keep that terminal open for supervision. Startup can enable torque. The pilot defaults to one episode of at most five model movements with video.

```bash
set -o pipefail
BASE=$(mktemp -d /tmp/astra-pilot.XXXXXX)
printf 'BASE=%s\n' "$BASE"
MPLCONFIGDIR=/tmp/astra-mpl "$RL_PY" -u -m astra_evaluation.run \
  --hardware pilot --mailbox "$BASE/chat" --output "$BASE/run" 2>&1 | tee "$BASE/owner.log"
```

Use the coordinator commands above to run the episode. Check terminal state, the observed machine behavior, close/torque-disable messages, and the output artifacts before considering the pilot successful. Physical testing has not been performed yet. After a successful pilot and separate authorization, repeat this startup with a new `BASE=$(mktemp -d /tmp/astra-full.XXXXXX)` and `--hardware full`. Full mode fixes the schedule at 100 attempts with video and a 400-step cap per attempt.

## Stop and recover

```bash
python -m astra_evaluation.client --mailbox "$BASE/chat" stop --run "$BASE/run"
python -m astra_evaluation.client --mailbox "$BASE/chat" status --run "$BASE/run"
```

The stop command revokes movement acceptance and the owner checks stop again before writes. A packet already being submitted and motion from earlier commands can continue until the owner reaches shutdown. The lab supervisor has the physical power cutoff for emergencies. If the mailbox fails, press Ctrl-C in the foreground owner terminal. For a detached owner, verify the recorded PID with `ps -p "$(cat "$BASE/run/pid")" -o pid,args` and send `kill -TERM "$(cat "$BASE/run/pid")"`. Check status and the owner log. If torque disable is unconfirmed, the process is unresponsive, or movement is unsafe, use the physical cutoff. A killed process or broken serial link cannot confirm torque disable.

For a failed or interrupted run, keep its artifacts, confirm the owner is gone and the apparatus is safe, correct the cause shown in `status.json` and the owner log, and run preflight again. Start any authorized retry with a new `BASE`. No in-place resume, auto-reboot, replay of an accepted command, or automatic relaunch occurs. The shared factory closes partially initialized resources and attempts torque disable if initialization had begun. Never reuse a failed run's mailbox or keys.

## Comparison to SAC+HER

- The SAC+HER entry point calls `create_environment()` without a threshold override. `ResetPolicyEnv` therefore terminates for success at a strict distance below **0.005 m**. The declared 0.03 m in `config.environment.goal_success_threshold` is unused in that path. Astra uses and records the same runtime threshold. Use baseline rollouts from the matching runtime, and report the threshold alongside the comparison.
- Both use the 20-element normalized observation, the RL safety filter, the Dynamixel delta, travel and target-gap limits, and the shared RL step and early termination logic. Astra selects seven levels per motor. SAC can select any normalized continuous action before filtering. Compare per-goal success, final distance, steps, intervention rates, and wall time. Separate aborted attempts from completed outcomes and include idle/decision time when reporting wall time.
- The existing five goals cycle in order, 20 attempts each. Normal resets preserve cube position. The owner reuses the RL out-of-bounds recovery geometry and converts recovery pulls and tension restoration into shared filtered executor steps, with torque kept enabled. This changes the recovery path from SAC's direct writes and temporary torque release. Recovery is initiated only by the owner, logged separately, and bounded by the reset deadline. An aborted run may have fewer than 100 attempts.
- During decisions and handoffs the motors hold their last targets. The owner polls live motor telemetry and camera pose and stops on missing required telemetry, faults, or unsafe hold conditions. Out-of-bounds drift ends the active episode. The evaluation path disables automatic reboot and position repair. Its strict telemetry and holding checks can stop a run earlier than the original SAC path.
- Video MP4s use RL's per-step recording cadence, with an initial frame. They do not represent real-time model inference. Wall time and decision latency are in the logs.

## Output files

`manifest.json` records the schedule, runtime threshold, settings, and controller instruction hash. `intents.jsonl` records requests that reach step execution before an executor write, including elapsed time from the first observation read to acceptance. `steps.jsonl` records before/after observations, requested and filtered actions, reward, safety feedback, and step time. A failed or interrupted write can leave an intent without a confirmed step result. Check `executor/action_log.csv` and the owner log before interpreting it. `episodes.jsonl` contains outcomes, including aborted attempts. Hardware runs also save shared motor CSVs under `rl_compatible/`, executor diagnostics, `recovery.jsonl`, board PNGs, and camera MP4s. `status.json` records the final owner state and total run wall time, including handoffs.
