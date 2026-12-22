"""Live camera adapter for the HSV cube tracker used by SAC."""

from __future__ import annotations

from dataclasses import replace
import time

from .cameras import CameraError, CameraPair
from .object_tracker import ObjectObservation, ObjectTracker


class CubeTracker:
    def __init__(self, camera: CameraPair, tracker: ObjectTracker, max_frame_age: float):
        self.camera = camera
        self.tracker = tracker
        self.max_frame_age = max_frame_age

    def get_state(self) -> ObjectObservation:
        try:
            rgb, timestamp = self.camera.read_external(timeout=self.max_frame_age)
        except CameraError:
            return ObjectObservation(None, reason="camera_frame_unavailable")

        state = self.tracker.estimate(rgb, timestamp)
        if time.monotonic() - timestamp > self.max_frame_age:
            return ObjectObservation(timestamp, reason="camera_frame_stale")
        if not state.detected:
            return state
        # Preserve the checkpoint input shape for position-only perception.
        return replace(state, yaw=0.0)

    def get_position(self) -> tuple[float, float] | None:
        state = self.get_state()
        if not state.detected:
            return None
        return state.x, state.y
