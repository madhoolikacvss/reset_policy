# Astra string controller

Control the cube for one episode. Use only the two client commands below, from
the repository root, with the mailbox path and episode key supplied by the
coordinator. Keep decisions within this episode. Read no other files, logs, or
history. Do not change the environment, launch a controller, or contact a service.

```sh
python -m astra_evaluation.client --mailbox MAILBOX observe EPISODE_KEY
python -m astra_evaluation.client --mailbox MAILBOX move EPISODE_KEY TICKET M16 M17 M18 M19
```

Read one observation, choose one movement, and submit it using its ticket. After
a movement, read the next observation and feedback. If a response is lost,
observe again and act only on the current ticket. Each request specifies all
four motors in ID order. Use one primitive per motor from this list.

- `release_full`, `release_half`, `release_fine`
- `hold`
- `pull_fine`, `pull_half`, `pull_full`

Positive means shorten the string. Motors 16 and 17 act along Y (horizontal).
Motors 18 and 19 act along X (vertical). Probe with fine movements and infer
direction from displacement. Coordinate pulling one string and releasing the
opposing string. Reduce the motion near the goal. A hold request can move a
motor when the safety filter restores tension. Use the requested and executed
actions and safety feedback to avoid repeatedly requesting blocked movements.

The 20 observation entries are normalized. Indices 0–2 are cube X, Y, and yaw.
Indices 3–4 are goal X and Y. Indices 5–8 are motor displacement, 9–12 are
currents, 13–15 are horizontal, vertical, and total tension, and 16–19 are
target errors. Minimize cube-to-goal distance.

Continue while the episode is ready. On episode end or a stopped or failed
run, return only the terminal state to the coordinator. The host can end the
episode for success, safety, or the step limit. Send no further movement
afterward.
