"""Capture RealSense RGB-D bags for reconstruction. Run with --help for options."""

import argparse
import json
import math
from pathlib import Path
import shutil
import sys
import time

import pyrealsense2 as rs


SERIAL = "243623021110"
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DIR = (SCRIPT_DIR.parent.parent / "simulation_integration" / "rgbd_captures"
               if SCRIPT_DIR.name == "scripts" and SCRIPT_DIR.parent.name == "src"
               else Path.cwd() / "rgbd_captures")
GIB = 1024**3


def calibration(profile):
    device = profile.get_device()
    color = profile.get_stream(rs.stream.color).as_video_stream_profile()
    depth = profile.get_stream(rs.stream.depth).as_video_stream_profile()
    transform = depth.get_extrinsics_to(color)

    def describe(stream):
        i = stream.get_intrinsics()
        return dict(width=i.width, height=i.height, fps=stream.fps(),
                    format=str(stream.format()), fx=i.fx, fy=i.fy, ppx=i.ppx,
                    ppy=i.ppy, model=str(i.model), coeffs=list(i.coeffs))

    return dict(serial=device.get_info(rs.camera_info.serial_number),
                camera=device.get_info(rs.camera_info.name),
                depth_unit_m=device.first_depth_sensor().get_depth_scale(),
                depth=describe(depth), color=describe(color),
                depth_to_color=dict(rotation_column_major=list(transform.rotation),
                                    translation_m=list(transform.translation)))


def list_devices(context):
    serials = []
    for device in context.query_devices():
        def info(key):
            return device.get_info(key) if device.supports(key) else "unknown"

        serial = info(rs.camera_info.serial_number)
        serials.append(serial)
        print(f"{info(rs.camera_info.name)} | serial {serial} | "
              f"USB {info(rs.camera_info.usb_type_descriptor)}", flush=True)
    if not serials:
        print("RealSense SDK detected no devices. Check the USB data cable, port "
              "and camera access in Windows settings.")
    return serials


def select_config(pipe, serial):
    # Keep both streams and explicit device selection even on lower bandwidth links.
    for width, height, dw, dh, fps in (
        (1280, 720, 848, 480, 15),
        (1280, 720, 640, 480, 15),
        (640, 480, 640, 480, 15),
        (640, 480, 640, 480, 30),
        (0, 0, 0, 0, 0),
    ):
        config = rs.config()
        config.enable_device(serial)
        config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        config.enable_stream(rs.stream.depth, dw, dh, rs.format.z16, fps)
        try:
            profile = config.resolve(pipe)
        except RuntimeError as exc:
            last_error = str(exc)
            continue
        for stream in (rs.stream.color, rs.stream.depth):
            video = profile.get_stream(stream).as_video_stream_profile()
            print(f"{stream}: {video.width()}x{video.height()} at {video.fps()} fps")
        return config
    raise RuntimeError(f"Camera {serial} was detected, but RGB-D setup failed: "
                       f"{last_error}. Close other camera apps and try a direct USB 3 port.")


def capture(args, bag):
    if args.preview:
        import cv2
        import numpy as np

    context = rs.context()
    if args.serial not in list_devices(context):
        raise RuntimeError(f"Requested serial {args.serial} was not detected. "
                           "Use --list-devices to check the connected camera.")
    pipe = rs.pipeline(context)
    config = select_config(pipe, args.serial)
    bag.parent.mkdir(parents=True, exist_ok=False)
    config.enable_record_to_file(str(bag))
    try:
        profile = pipe.start(config)
    except RuntimeError as exc:
        if not any(bag.parent.iterdir()):
            bag.parent.rmdir()
        raise RuntimeError(f"Camera detected and profiles resolved, but streaming "
                           f"failed to start: {exc}") from exc
    pairs = 0
    try:
        data = calibration(profile)
        bag.with_suffix(".json").write_text(json.dumps(data, indent=2) + "\n")
        print(f"Recording {bag}  (Ctrl+C to finish)", flush=True)
        start = report = last_pair = time.monotonic()
        try:
            while True:
                frames = pipe.wait_for_frames(5000)
                color, depth = frames.get_color_frame(), frames.get_depth_frame()
                now = time.monotonic()
                if color and depth:
                    pairs += 1
                    last_pair = now
                    if args.preview:
                        rgb = cv2.resize(np.asanyarray(color.get_data()), (640, 360))
                        z = cv2.convertScaleAbs(np.asanyarray(depth.get_data()),
                                               alpha=255 * data["depth_unit_m"] / 2)
                        heat = cv2.applyColorMap(cv2.resize(z, (640, 360)), cv2.COLORMAP_TURBO)
                        cv2.imshow("Color | Depth (0-2 m)   Q to finish", np.hstack((rgb, heat)))
                        if cv2.waitKey(1) & 255 in (27, ord("q"), ord("Q")):
                            break
                elif now - last_pair > 5:
                    raise RuntimeError("No paired color and depth frames for 5 seconds.")
                if now >= report:
                    free = shutil.disk_usage(bag.parent).free / GIB
                    print(f"{now-start:.1f}s   {pairs} pairs received   {free:.1f} GiB free",
                          flush=True)
                    if free < 2:
                        print("Low disk space. Finishing early.", file=sys.stderr)
                        break
                    report = now + 1
                if args.duration and now - start >= args.duration:
                    break
        except KeyboardInterrupt:
            print("\nFinishing recording.")
    finally:
        pipe.stop()
        if args.preview:
            cv2.destroyAllWindows()


def check_playback(bag):
    config = rs.config()
    config.enable_device_from_file(str(bag), False)
    config.enable_stream(rs.stream.color)
    config.enable_stream(rs.stream.depth)
    pipe = rs.pipeline()
    pipe.start(config)
    try:
        for _ in range(30):
            frames = pipe.wait_for_frames(5000)
            if frames.get_color_frame() and frames.get_depth_frame():
                return
        raise RuntimeError("Could not read a color/depth pair from the recording.")
    finally:
        pipe.stop()


def main():
    parser = argparse.ArgumentParser(description=f"Record color and raw depth from {SERIAL}.")
    parser.add_argument("name", nargs="?", help="Unique recording name, with or without .bag")
    parser.add_argument("--list-devices", action="store_true", help="List cameras and exit")
    parser.add_argument("--serial", default=SERIAL, help=f"Camera serial (default {SERIAL})")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DIR,
                        help=f"Parent folder (default {DEFAULT_DIR})")
    parser.add_argument("--duration", type=float, help="Seconds to record (default until Ctrl+C)")
    parser.add_argument("--preview", action="store_true", help="Show live color and depth. Q stops.")
    args = parser.parse_args()
    if args.list_devices:
        list_devices(rs.context())
        return
    if not args.name:
        parser.error("Provide a recording name or use --list-devices")
    name = args.name.strip().removesuffix(".bag").strip()
    if not name or name in (".", "..") or Path(name).name != name:
        parser.error("Use a recording name without directories. Set --output-dir separately.")
    if args.duration is not None and (not math.isfinite(args.duration) or args.duration <= 0):
        parser.error("--duration must be a positive number of seconds")
    root = args.output_dir.expanduser().resolve()
    bag = root / name / f"{name}.bag"
    if bag.parent.exists():
        parser.error(f"{bag.parent} already exists. Choose another name.")
    root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(root).free < 2 * GIB:
        parser.error("Less than 2 GiB free. Choose another --output-dir.")
    capture(args, bag)
    check_playback(bag)
    print(f"Playback confirmed a color/depth pair. Saved {bag} and {bag.with_suffix('.json')}")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, ImportError) as exc:
        sys.exit(f"Recording or playback check failed: {exc}")
