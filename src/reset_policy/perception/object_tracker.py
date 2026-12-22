"""Offline-first object center estimation in the pilot board coordinate frame."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np


class ObjectMaskModel(Protocol):
    def mask(self, rgb: np.ndarray) -> np.ndarray:
        """Return a uint8 mask with 255 for object pixels and zero for background."""


class RedCubeMask:
    """Color baseline for the red pilot cube under the pilot lighting."""

    def mask(self, rgb: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        low = cv2.inRange(hsv, (0, 105, 75), (12, 255, 255))
        high = cv2.inRange(hsv, (168, 105, 75), (179, 255, 255))
        return cv2.morphologyEx(low | high, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))


@dataclass(frozen=True)
class ObjectObservation:
    timestamp: float | None
    detected: bool = False
    x: float | None = None
    y: float | None = None
    yaw: float | None = None
    center_uv: tuple[float, float] | None = None
    area_px: int | None = None
    reason: str | None = None


class BoardProjector:
    def __init__(self, calibration_path: Path, intrinsics_path: Path):
        calibration = json.loads(calibration_path.read_text())
        view = calibration["views"]["top"]
        self.serial = view["serial"]
        self.size = tuple(view["size_wh"])
        self.height_m = float(calibration["marker_height_m"])
        self.fit_xy = np.asarray(view["fit_xy_m"], dtype=np.float64)
        self.check_xy = np.asarray(view["check_xy_m"], dtype=np.float64).reshape(-1, 2)
        self.check_uv = np.asarray(view["check_uv"], dtype=np.float64).reshape(-1, 2)
        fit_uv = np.asarray(view["fit_uv"], dtype=np.float64)
        storage = cv2.FileStorage(str(intrinsics_path), cv2.FILE_STORAGE_READ)
        try:
            self.camera_matrix = storage.getNode("camera_matrix").mat()
            self.distortion = storage.getNode("distortion_coefficients").mat()
        finally:
            storage.release()
        if self.camera_matrix is None or self.distortion is None:
            raise ValueError("Missing camera intrinsics")
        self.homography, _ = cv2.findHomography(self._undistort(fit_uv), self.fit_xy)
        if self.homography is None or not np.isfinite(self.homography).all():
            raise ValueError("Invalid board homography")
        self.check_errors_m = (
            np.linalg.norm(self.project(self.check_uv) - self.check_xy, axis=1)
            if len(self.check_uv) else np.empty(0)
        )
        # Allow edge targets to extend beyond the calibration point at their center.
        self.roi = np.zeros(self.size[::-1], dtype=np.uint8)
        hull = cv2.convexHull(fit_uv.astype(np.int32))
        cv2.fillConvexPoly(self.roi, hull, 255)
        self.roi = cv2.dilate(self.roi, np.ones((37, 37), np.uint8))

    def _undistort(self, uv: np.ndarray) -> np.ndarray:
        return cv2.undistortPoints(
            uv.reshape(-1, 1, 2), self.camera_matrix, self.distortion, P=self.camera_matrix
        ).reshape(-1, 2)

    def project(self, uv: np.ndarray) -> np.ndarray:
        ideal_uv = self._undistort(np.asarray(uv, dtype=np.float64))
        return cv2.perspectiveTransform(ideal_uv[None, :, :], self.homography)[0]


class ObjectTracker:
    def __init__(self, board: BoardProjector, model: ObjectMaskModel,
                 area_range_px: tuple[int, int] = (600, 16000)):
        self.board = board
        self.model = model
        self.area_range_px = area_range_px

    def estimate(self, rgb: np.ndarray, timestamp: float | None) -> ObjectObservation:
        if rgb.shape != (*self.board.size[::-1], 3) or rgb.dtype != np.uint8:
            return ObjectObservation(timestamp, reason="invalid_rgb_frame")

        mask = cv2.bitwise_and(self.model.mask(rgb), self.board.roi)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        candidates = []
        for index in range(1, count):
            left, top, width, height, area = map(int, stats[index])
            if not self.area_range_px[0] <= area <= self.area_range_px[1]:
                continue
            if min(left, top) <= 0 or left + width >= rgb.shape[1] or top + height >= rgb.shape[0]:
                continue
            if area / (width * height) < 0.35:
                continue
            candidates.append(index)

        if len(candidates) != 1:
            reason = "ambiguous_object" if candidates else "object_missing"
            return ObjectObservation(timestamp, reason=reason)

        index = candidates[0]
        ys, xs = np.where(labels == index)
        uv = np.array([xs.mean(), ys.mean()])
        x, y = map(float, self.board.project(uv[None, :])[0])
        if not np.isfinite([x, y]).all():
            return ObjectObservation(timestamp, reason="invalid_projection")
        return ObjectObservation(
            timestamp, detected=True, x=x, y=y, center_uv=tuple(map(float, uv)),
            area_px=int(stats[index, cv2.CC_STAT_AREA]),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--intrinsics", type=Path, required=True)
    parser.add_argument("images", type=Path, nargs="+")
    args = parser.parse_args()
    board = BoardProjector(args.calibration, args.intrinsics)
    tracker = ObjectTracker(board, RedCubeMask())
    print(json.dumps({"check_errors_mm": (board.check_errors_m * 1000).tolist(),
                      "reference_height_m": board.height_m}))
    for path in args.images:
        bgr = cv2.imread(str(path))
        if bgr is None:
            parser.error(f"Could not read {path}")
        # A still image has no verified capture time.
        result = tracker.estimate(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), timestamp=None)
        print(json.dumps({"image": str(path), **asdict(result)}))


if __name__ == "__main__":
    main()
