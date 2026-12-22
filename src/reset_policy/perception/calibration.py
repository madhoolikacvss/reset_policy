"""Capture a board reference and cube photos, then fit a camera-to-board mapping."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .cameras import CameraConfig, CameraPair
    from .object_tracker import BoardProjector, ObjectTracker, RedCubeMask
else:
    from cameras import CameraConfig, CameraPair
    from object_tracker import BoardProjector, ObjectTracker, RedCubeMask


CALIBRATION_DIR = Path(__file__).resolve().parent
ACTIVE_CALIBRATION = CALIBRATION_DIR / "cube_board_calibration.json"
INTRINSICS = CALIBRATION_DIR / "camera_intrinsics.yaml"
LABELS = ("top-right (origin)", "top-left", "bottom-left", "bottom-right")
BOARD_XY = np.array([[0., 0.], [0., -.905], [-.605, -.905], [-.605, 0.]])


def fit_board(corners, camera_matrix, distortion, height):
    corners = np.asarray(corners, dtype=np.float64)
    if (corners.shape != (4, 2) or not np.isfinite(corners).all()
            or not cv2.isContourConvex(corners.astype(np.float32))
            or abs(cv2.contourArea(corners.astype(np.float32), oriented=True)) < 100):
        raise ValueError("Select four distinct corners in the indicated perimeter order.")

    # Physical right, up, and above the board form a right-handed 3D frame.
    surface = np.column_stack((BOARD_XY[:, 1], BOARD_XY[:, 0], np.zeros(4)))
    count, rotations, translations, _ = cv2.solvePnPGeneric(
        surface, corners, camera_matrix, distortion, flags=cv2.SOLVEPNP_IPPE,
    )
    for rotation, translation in zip(rotations[:count], translations[:count]):
        matrix = cv2.Rodrigues(rotation)[0]
        camera_position = (-matrix.T @ translation).ravel()
        elevated = surface.copy()
        elevated[:, 2] = height
        depths = (elevated @ matrix.T + translation.ravel())[:, 2]
        if camera_position[2] <= height or np.any(depths <= 0):
            continue
        fit_uv = cv2.projectPoints(elevated, rotation, translation, camera_matrix, distortion)[0]
        surface_uv = cv2.projectPoints(surface, rotation, translation, camera_matrix, distortion)[0]
        residuals = np.linalg.norm(surface_uv.reshape(4, 2) - corners, axis=1)
        return fit_uv.reshape(4, 2), residuals
    raise ValueError("No valid pose above the board. Check the corner labels and intrinsics.")


def capture(camera, output, count):
    for index in range(count + 1):
        filename = "board.png" if index == 0 else f"cube_{index:02d}.png"
        instruction = "Clear board and frame all corners" if index == 0 else f"Place cube anywhere ({index}/{count})"
        while True:
            rgb, _ = camera.read_external()
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            display = bgr.copy()
            cv2.putText(display, f"{instruction} | Space: save | Esc: quit",
                        (15, 32), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 255, 255), 2)
            cv2.imshow("Capture calibration photos", display)
            key = cv2.waitKey(30) & 255
            if key == 27:
                return False
            if key == 32:
                if not cv2.imwrite(str(output / filename), bgr):
                    raise OSError(f"Could not save {filename}")
                break
    cv2.destroyWindow("Capture calibration photos")
    return True


def capture_terminal(camera, output, count):
    """Capture fresh frames after each placement is confirmed over SSH."""
    for index in range(count + 1):
        filename = "board.png" if index == 0 else f"cube_{index:02d}.png"
        prompt = "Clear the board" if index == 0 else f"Place cube ({index}/{count})"
        try:
            response = input(f"{prompt}. Enter to capture, q to stop: ").strip().lower()
        except EOFError:
            return False
        if response == "q":
            return False
        rgb, _ = camera.read_external()
        if not cv2.imwrite(str(output / filename), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
            raise OSError(f"Could not save {filename}")
        print(f"Saved {output / filename}")
    return True


def select_corners(image):
    window = "Match board corners"
    corners = []

    def click(event, x, y, _flags, _data):
        if event == cv2.EVENT_LBUTTONDOWN and len(corners) < 4:
            corners.append((x, y))

    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window, click)
    while True:
        display = image.copy()
        prompt = f"Click physical {LABELS[len(corners)]}" if len(corners) < 4 else "Enter: fit calibration"
        cv2.putText(display, f"{prompt} | Backspace: undo | Esc: quit", (15, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 255, 255), 2)
        for index, point in enumerate(corners):
            cv2.drawMarker(display, point, (0, 255, 255), markerSize=16)
            cv2.putText(display, str(index + 1), (point[0] + 8, point[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 255, 255), 2)
        cv2.imshow(window, display)
        key = cv2.waitKey(30) & 255
        if key == 27:
            return None
        if key in (8, 127) and corners:
            corners.pop()
        if key in (10, 13) and len(corners) == 4:
            return corners


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path, help="Directory for images and candidate calibration")
    parser.add_argument("--cube-height-mm", required=True, type=float)
    parser.add_argument("--count", type=int, default=25, help="Number of cube photos to capture")
    parser.add_argument("--reuse-images", action="store_true", help="Use existing board.png and cube_*.png")
    parser.add_argument("--corners", type=Path, help="Read saved corner pixels from JSON instead of opening the picker")
    parser.add_argument("--headless", action="store_true", help="Capture with terminal prompts and fit with --corners")
    args = parser.parse_args()
    headless = args.headless or not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    if headless and args.reuse_images and not args.corners:
        parser.error("Headless fitting requires --corners with four [u, v] pairs from board.png")
    height = args.cube_height_mm / 1000
    if not 0 < height < .2 or args.count < 0:
        parser.error("Cube height must be between 0 and 200 mm and count must be nonnegative")
    session = args.session.resolve()
    if session == CALIBRATION_DIR.resolve():
        parser.error("Choose a separate session directory to preserve the active calibration")
    existing = BoardProjector(ACTIVE_CALIBRATION, INTRINSICS)
    width, image_height = existing.size

    try:
        if not args.reuse_images:
            session.mkdir(parents=True, exist_ok=True)
            if any(session.iterdir()):
                parser.error("Capture requires an empty session directory. Use --reuse-images to fit existing photos.")
            with CameraPair(CameraConfig(external_serial=existing.serial, width=width,
                                         height=image_height, max_frame_age=.35)) as camera:
                capture_photos = capture_terminal if headless else capture
                if not capture_photos(camera, session, args.count):
                    return

        reference = cv2.imread(str(session / "board.png"))
        if reference is None or reference.shape[:2] != (image_height, width):
            parser.error(f"Expected {width} × {image_height} board.png in {session}")
        if headless and not args.corners:
            print(f"Capture complete. Get the four corner pixels from {session / 'board.png'},")
            print("then rerun with --reuse-images --corners corners.json.")
            return
        if args.corners:
            corners = json.loads(args.corners.read_text())
        else:
            corners = select_corners(reference)
        if corners is None:
            return
        uv = np.asarray(corners, dtype=float)
        if uv.shape != (4, 2) or np.any(uv < 0) or np.any(uv >= [width, image_height]):
            parser.error("Corner pixels must be four (u, v) pairs inside board.png")
        fit_uv, residuals = fit_board(uv, existing.camera_matrix, existing.distortion, height)
    finally:
        if not headless and not (args.reuse_images and args.corners):
            cv2.destroyAllWindows()

    (session / "board_corners.json").write_text(json.dumps(uv.tolist(), indent=2) + "\n")
    candidate = session / ACTIVE_CALIBRATION.name
    payload = {
        "source": "board_surface_pose",
        "marker_height_m": height,
        "reference_description": (
            "Physical board surface corners with known dimensions; projected to the cube-top plane. "
            "Origin top-right. Negative X down and negative Y left."
        ),
        "views": {"top": {
            "serial": existing.serial,
            "size_wh": existing.size,
            "fit_xy_m": BOARD_XY.tolist(),
            "fit_uv": fit_uv.tolist(),
            "check_xy_m": [],
            "check_uv": [],
            "surface_corner_reprojection_px": residuals.tolist(),
        }},
    }
    candidate.write_text(json.dumps(payload, indent=2) + "\n")
    board = BoardProjector(candidate, INTRINSICS)
    tracker = ObjectTracker(board, RedCubeMask())
    observations = []
    for photo in sorted(session.glob("cube_*.png")):
        bgr = cv2.imread(str(photo))
        state = tracker.estimate(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), None) if bgr is not None else None
        observations.append({
            "image": photo.name,
            "detected": bool(state and state.detected),
            "center_uv": state.center_uv if state else None,
            "xy_m": [state.x, state.y] if state and state.detected else None,
            "reason": state.reason if state else "image_unreadable",
        })
    (session / "cube_observations.json").write_text(json.dumps(observations, indent=2) + "\n")
    print(f"Candidate saved to {candidate}")
    print(f"Board corner fit residuals (pixels): {np.round(residuals, 2)}")
    print(f"Cube detected in {sum(row['detected'] for row in observations)}/{len(observations)} photos.")
    print("Absolute accuracy requires independently measured check points.")


if __name__ == "__main__":
    main()
