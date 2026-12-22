"""Capture known cube placements and compare active and candidate calibration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np

if __package__:
    from .calibration import ACTIVE_CALIBRATION, INTRINSICS
    from .cameras import CameraConfig, CameraPair
    from .object_tracker import BoardProjector, ObjectTracker, RedCubeMask
else:
    from calibration import ACTIVE_CALIBRATION, INTRINSICS
    from cameras import CameraConfig, CameraPair
    from object_tracker import BoardProjector, ObjectTracker, RedCubeMask


PLACEMENTS_CM = ((20, 25), (30, 45), (40, 60))


def capture_placement(camera, output, index, count):
    frames = []
    last_timestamp = None
    deadline = time.monotonic() + 5
    while len(frames) < count and time.monotonic() < deadline:
        rgb, timestamp = camera.read_external(timeout=.5)
        if timestamp == last_timestamp:
            time.sleep(.01)
            continue
        last_timestamp = timestamp
        path = output / f"check_{index}_{len(frames) + 1}.png"
        if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
            raise OSError(f"Could not save {path}")
        frames.append((path.name, rgb, timestamp))
    if len(frames) != count:
        raise RuntimeError(f"Captured {len(frames)}/{count} distinct frames at placement {index}")
    return frames


def evaluate(tracker, frames, expected):
    samples = []
    for name, rgb, timestamp in frames:
        state = tracker.estimate(rgb, timestamp)
        xy = [state.x, state.y] if state.detected else None
        error = (np.asarray(xy) - expected) * 1000 if xy is not None else None
        samples.append({
            "image": name, "xy_m": xy,
            "error_xy_mm": error.tolist() if error is not None else None,
            "error_mm": float(np.linalg.norm(error)) if error is not None else None,
            "reason": state.reason,
        })
    detected = [sample for sample in samples if sample["xy_m"] is not None]
    result = {"detected": len(detected), "frames": samples}
    if detected:
        points = np.asarray([sample["xy_m"] for sample in detected])
        mean = points.mean(axis=0)
        result.update(
            mean_xy_m=mean.tolist(),
            mean_error_mm=float(1000 * np.linalg.norm(mean - expected)),
            max_error_mm=max(sample["error_mm"] for sample in detected),
            jitter_rms_mm=(
                float(1000 * np.sqrt(np.mean(np.sum((points - mean) ** 2, axis=1))))
                if len(points) > 1 else None
            ),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path, help="Directory containing the candidate calibration")
    parser.add_argument("--cube-side-mm", type=float, default=60,
                        help="Measured cube side length for placement prompts (default: 60)")
    parser.add_argument("--frames", type=int, default=3)
    args = parser.parse_args()
    if not 0 < args.cube_side_mm < 400 or args.frames < 1:
        parser.error("Use a cube side between 0 and 400 mm and at least one frame.")

    active = BoardProjector(ACTIVE_CALIBRATION, INTRINSICS)
    candidate = BoardProjector(args.session / ACTIVE_CALIBRATION.name, INTRINSICS)
    if (active.serial, active.size) != (candidate.serial, candidate.size):
        parser.error("Active and candidate calibration must use the same camera and resolution.")
    output = args.session / "checks"
    output.mkdir(exist_ok=True)
    if any(output.iterdir()):
        parser.error(f"{output} already contains data. Move it aside before collecting new checks.")

    trackers = {
        name: ObjectTracker(board, RedCubeMask())
        for name, board in (("active", active), ("candidate", candidate))
    }
    report = {"cube_side_mm": args.cube_side_mm, "placements": []}
    half_side_cm = args.cube_side_mm / 20
    width, height = active.size
    with CameraPair(CameraConfig(external_serial=active.serial, width=width, height=height,
                                 max_frame_age=.35)) as camera:
        for index, (down, left) in enumerate(PLACEMENTS_CM, 1):
            print(f"\nPlacement {index}/{len(PLACEMENTS_CM)}")
            print(f"Cube center: {down:g} cm down, {left:g} cm left from the top-right origin.")
            print(f"With faces aligned, the nearest cube edges should be "
                  f"{down - half_side_cm:g} cm down and {left - half_side_cm:g} cm left.")
            try:
                response = input("Remove any occluding stops, let the cube settle, then press Enter (q to stop): ")
            except EOFError:
                break
            if response.strip().lower() == "q":
                break
            expected = -np.array([down, left]) / 100
            frames = capture_placement(camera, output, index, args.frames)
            placement = {"placement": index, "expected_xy_m": expected.tolist()}
            for name, tracker in trackers.items():
                stats = evaluate(tracker, frames, expected)
                placement[name] = stats
                print(f"  {name}: {stats['detected']}/{len(frames)} detections", end="")
                if stats["detected"]:
                    print(f", mean-position error {stats['mean_error_mm']:.1f} mm"
                          f", max error {stats['max_error_mm']:.1f} mm", end="")
                    if stats["jitter_rms_mm"] is not None:
                        print(f", RMS jitter {stats['jitter_rms_mm']:.1f} mm", end="")
                print()
            report["placements"].append(placement)
            (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    print(f"Saved {len(report['placements'])} checked placements in {output}.")


if __name__ == "__main__":
    main()
