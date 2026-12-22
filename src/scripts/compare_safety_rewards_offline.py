"""Paired offline comparison of SAC intervention costs. No hardware writes."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reset_policy.config import config
from reset_policy.control.safety_filter import SafetyFilter


MOTORS = tuple(config.motor.motor_ids)
LEGACY_IDS = (18, 19, 17, 16)  # Old IDs in current motor order.
WEIGHT = config.environment.safety_penalty_weight
ROUTINE = frozenset({"slack_restore", "tension_too_low"})
ADVISORY = frozenset({"current_aware_scaling"})
NOISE_FLOOR = 1e-6


def score(result):
    """Keep common reward terms fixed and score only the intervention cost."""
    correction = np.abs(result.raw_action - result.safe_action)
    reason = result.reason.value
    multiplier = 1.2 if any(word in reason for word in
                            ("over_current", "tension", "opposing", "slack_restore")) else 1.0
    baseline = min(1.0, WEIGHT * multiplier * float(correction.mean())) if result.modified else 0.0

    severity = dict.fromkeys(MOTORS, 0.0)
    reversed_by_protection = set()
    for event in result.interventions:
        event_weight = .25 if event.reason in ROUTINE else 1.0 if event.reason in ADVISORY else 1.5
        for motor, before, after in zip(event.motor_ids, event.before, event.after):
            if abs(after - before) > NOISE_FLOOR:
                severity[motor] = max(severity[motor], event_weight)
                if event_weight > 1.0 and before * after < 0:
                    reversed_by_protection.add(motor)
    weights = np.array([severity[motor] for motor in MOTORS])
    protective_reversal = np.array([m in reversed_by_protection for m in MOTORS]) & (
        result.raw_action * result.safe_action < 0
    )
    candidate = min(1.0, WEIGHT * float(np.mean(weights * correction))
                    + .15 * float(np.mean(protective_reversal)))
    return baseline, candidate


def new_filter():
    with redirect_stdout(StringIO()):
        return SafetyFilter(log_interventions=False)


def controlled_cases():
    # All positions are relative to the episode encoder reference.
    cases = [
        ("clean_move", [.4, 0, 0, 0], [100] * 4, [5] * 4, [25] * 4, [0] * 4, None),
        ("routine_slack", [-.8, 0, 0, 0], [0, 100, 100, 100], [5] * 4, [25] * 4, [0] * 4, None),
        ("routine_pair_release", [-.8, -.8, 0, 0], [0, 0, 100, 100], [5] * 4, [25] * 4, [0] * 4, None),
        ("single_overcurrent", [.8, 0, 0, 0], [800, 100, 100, 100], [5] * 4, [25] * 4, [0] * 4, None),
        ("opposing_pulls", [.7, .5, 0, 0], [150] * 4, [5] * 4, [25] * 4, [0] * 4, None),
        ("slack_and_thermal", [-.8, 0, 0, 0], [0, 100, 100, 100], [5] * 4, [60, 25, 25, 25], [0] * 4, None),
        ("overlapping_current_limits", [.8] * 4, [700, 400, 650, 450], [5] * 4, [25] * 4, [0] * 4, None),
        ("stuck_forced_release", [.8, 0, 0, 0], [450, 100, 100, 100], [5] * 4, [25] * 4, [0] * 4, [0] * 4),
        ("position_taper", [.8, 0, 0, 0], [100] * 4, [5] * 4, [25] * 4, [7900, 0, 0, 0], None),
    ]
    rows = []
    for name, action, current, voltage, temp, position, previous in cases:
        filt = new_filter()
        if name == "routine_pair_release":
            # Isolate the pair rule. Individual slack restoration normally runs first.
            filt.enable_slack_motor_restore = False
        filt.prev_positions = None if previous is None else np.asarray(previous)
        result = filt.filter(np.asarray(action), np.asarray(current), np.asarray(position),
                             np.zeros(4), np.asarray(voltage), np.asarray(temp))
        a, b = score(result)
        rows.append({"case": name, "original_cost": a, "reason_specific_cost": b,
                     "executed": result.safe_action.tolist(),
                     "rules": [event.reason for event in result.interventions]})
    return rows


def ids_for(frame):
    return MOTORS if f"obs_motor_{MOTORS[0]}_current_norm" in frame else LEGACY_IDS


def columns(prefix, ids, suffix=""):
    return [f"{prefix}{motor}{suffix}" for motor in ids]


def signature(count, action):
    if pd.isna(count) or not np.isfinite(action).all():
        return None
    return int(count), tuple(np.round(action, 6))


def executor_index(path):
    frame = pd.read_csv(path)
    ids = MOTORS if f"action_m{MOTORS[0]}" in frame else LEGACY_IDS
    actions = frame[columns("action_m", ids)].to_numpy(float)
    voltage = frame[columns("voltage_m", ids, "_V")].to_numpy(float)
    temp = frame[columns("temperature_m", ids, "_C")].to_numpy(float)
    # One signature may appear in multiple runs. Ambiguous matches are never used.
    index = {}
    for i, count in enumerate(frame.action_count):
        key = signature(count, actions[i])
        if key is not None:
            index[key] = i if key not in index else None
    return index, voltage, temp, len(frame)


def summarize(frame):
    if frame.empty:
        return {"rows": 0}
    delta = frame.reason_specific_cost - frame.original_cost
    return {
        "rows": len(frame),
        "mean_original_cost": float(frame.original_cost.mean()),
        "mean_reason_specific_cost": float(frame.reason_specific_cost.mean()),
        "mean_historical_logged_intervention_cost": float(frame.logged_cost.mean()),
        "fraction_changed_vs_historical_action": float(frame.changed_vs_historical_action.mean()),
        "reason_specific_lower": int((delta < -NOISE_FLOOR).sum()),
        "reason_specific_higher": int((delta > NOISE_FLOOR).sum()),
        "equal": int((delta.abs() <= NOISE_FLOOR).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sac_logs", type=Path)
    parser.add_argument("executor_log", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    index, voltage, temp, executor_rows = executor_index(args.executor_log)
    episodes = pd.read_csv(args.sac_logs / "sac_episodes.csv").set_index("episode")
    metrics = pd.read_csv(args.sac_logs / "sac_train_metrics.csv")
    cases = controlled_cases()
    pd.DataFrame(cases).to_csv(args.output / "controlled_cases.csv", index=False)
    records = []
    missing = Counter()
    rules = Counter()
    nonprotective = ROUTINE | ADVISORY
    files = sorted((args.sac_logs / "motor_logs_sac").glob("episode_*_motors.csv"))
    total = 0
    for path in files:
        frame = pd.read_csv(path)
        if frame.empty:
            continue
        ids = ids_for(frame)
        action = frame[columns("action_m", ids)].to_numpy(float)
        executed = frame[columns("executed_m", ids)].to_numpy(float)
        currents = frame[columns("obs_motor_", ids, "_current_norm")].to_numpy(float)
        positions = frame[columns("obs_motor_", ids, "_pos_delta_norm")].to_numpy(float)
        steps, counts = frame.step.to_numpy(), frame.action_count.to_numpy()
        logged = pd.to_numeric(frame.safety_filtering_penalty, errors="coerce").to_numpy()
        historical_reasons = frame.safety_reason.to_numpy()
        episode = int(path.stem.split("_")[1])
        outcome = "unknown"
        if episode - 1 in episodes.index:
            outcome = str(episodes.at[episode - 1, "termination_reason"])
        filt = new_filter()
        total += len(frame)
        matched = [index.get(signature(count, a)) for count, a in zip(counts, executed)]
        for i, raw in enumerate(action):
            consecutive = i > 0 and steps[i] == steps[i - 1] + 1 and counts[i] == counts[i - 1] + 1
            if not consecutive:
                filt.prev_positions = None
            if not np.isfinite(np.r_[raw, currents[i], positions[i]]).all():
                filt.prev_positions = None
                missing["invalid_observation_or_action"] += 1
                continue
            if np.any(np.abs(positions[i]) >= 1) or np.any(np.abs(currents[i]) >= 1):
                filt.prev_positions = None
                missing["clipped_observation"] += 1
                continue
            # The executor logs telemetry after sending a command. Use only the
            # preceding linked row as a proxy for the next pre-command V/T.
            j = matched[i - 1] if consecutive else None
            paired = j is not None and matched[i] is not None and matched[i] == j + 1
            has_proxy = paired and bool(np.isfinite(np.r_[voltage[j], temp[j]]).all())
            replay_pos = np.rint(positions[i] * config.safety.max_position)
            current = np.rint(currents[i] * config.dynamixel.current_limit_mA)
            result = filt.filter(raw, current, replay_pos, np.zeros(4),
                                 voltage[j] if has_proxy else None, temp[j] if has_proxy else None)
            a, b = score(result)
            events = {event.reason for event in result.interventions}
            rules.update(events)
            group = "protective" if events - nonprotective else "routine_or_advisory" if events else "clean"
            records.append({
                "episode": episode, "step": int(steps[i]), "outcome": outcome,
                "thermal_voltage_proxy": has_proxy, "rule_group": group,
                "historical_safety_reason": historical_reasons[i], "replayed_rules": "|".join(sorted(events)),
                "logged_cost": -logged[i], "original_cost": a, "reason_specific_cost": b,
                "changed_vs_historical_action": bool(np.max(np.abs(result.safe_action - executed[i])) > 1e-3),
            })

    frame = pd.DataFrame(records)
    frame.to_csv(args.output / "paired_steps.csv", index=False)
    report = {
        "sac_episode_summary_rows": len(episodes), "training_metric_rows": len(metrics),
        "motor_log_files": len(files), "historical_steps": total,
        "executor_rows": executor_rows, "excluded": dict(missing), "controlled_cases": cases,
        "all_replayed": summarize(frame),
        "with_previous_executor_voltage_and_temperature": summarize(frame[frame.thermal_voltage_proxy]),
        "without_voltage_or_temperature": summarize(frame[~frame.thermal_voltage_proxy]),
        "by_rule_group": {name: summarize(group) for name, group in frame.groupby("rule_group")},
        "by_logged_outcome": {name: summarize(group) for name, group in frame.groupby("outcome")},
        "replayed_rule_counts": dict(rules.most_common()),
        "scope": "Cost-only action-filter replay. No counterfactual cube motion or target execution inferred.",
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
