"""Real-time laptop webcam hand-gesture bridge for Unity (MediaPipe GestureRecognizer -> UDP).

Run:
    D:\\GraduationProject\\venv\\Scripts\\python.exe hand_gesture_bridge.py
"""
from __future__ import annotations

import argparse
import json
import math
import os
import socket
import sys
import time
import traceback
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Sequence

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = PROJECT_DIR / "weights" / "gesture_recognizer.task"
EXPORT_DIR = PROJECT_DIR / "unity_export"
LOG_FILE = EXPORT_DIR / "gesture_bridge.log"
GESTURE_RECOGNIZER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task"
)
# Kept for backwards compatibility if referenced externally
HAND_LANDMARKER_URL = GESTURE_RECOGNIZER_URL

PINCH_ENTER_RATIO = 0.36
PINCH_EXIT_RATIO = 0.50

AXIS_BOXES: dict[str, tuple[float, float, float, float]] = {
    "X": (0.02, 0.11, 0.12, 0.19),
    "Y": (0.13, 0.11, 0.23, 0.19),
    "Z": (0.24, 0.11, 0.34, 0.19),
}


@dataclass
class Landmark:
    x: float
    y: float
    z: float = 0.0


class OneEuroFilter:
    """Adaptive low-pass filter that suppresses jitter at rest without adding fast-motion lag."""

    def __init__(self, min_cutoff: float = 1.4, beta: float = 0.045, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev: float | None = None

    @staticmethod
    def _alpha(dt: float, cutoff: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-4))
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    def filter(self, value: float, ts: float) -> float:
        if self._t_prev is None or self._x_prev is None:
            self._x_prev = value
            self._dx_prev = 0.0
            self._t_prev = ts
            return value

        dt = min(0.2, max(1.0 / 120.0, ts - self._t_prev))
        self._t_prev = ts

        dx = (value - self._x_prev) / dt
        a_d = self._alpha(dt, self.d_cutoff)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        self._dx_prev = dx_hat

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a_x = self._alpha(dt, cutoff)
        x_hat = a_x * value + (1.0 - a_x) * self._x_prev
        self._x_prev = x_hat
        return x_hat


def _outside_dead_zone(delta: float, threshold: float) -> float:
    return math.copysign(max(0.0, abs(delta) - threshold), delta)


def _dist2d(a: Landmark, b: Landmark) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def _dist3d(a: Landmark, b: Landmark) -> float:
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)


def _finger_extended(lm: Sequence[Landmark], tip: int, pip: int) -> bool:
    """True when fingertip is notably farther from wrist (0) than its PIP joint."""
    return _dist2d(lm[tip], lm[0]) > _dist2d(lm[pip], lm[0]) * 1.15


def _palm_size(lm: Sequence[Landmark]) -> float:
    return max(_dist2d(lm[0], lm[9]), 1e-4)


def _palm_size_3d(lm: Sequence[Landmark]) -> float:
    return max(_dist3d(lm[0], lm[9]), 1e-4)


def _pinch_ratio(lm_2d: Sequence[Landmark], lm_world: Sequence[Landmark] | None = None) -> float:
    """Normalized thumb-tip to index-tip distance using 3D world landmarks when available."""
    if lm_world is not None and len(lm_world) >= 21:
        return _dist3d(lm_world[4], lm_world[8]) / _palm_size_3d(lm_world)
    return _dist2d(lm_2d[4], lm_2d[8]) / _palm_size(lm_2d)


def _is_pinching(
    lm: Sequence[Landmark],
    ratio: float = PINCH_ENTER_RATIO,
    lm_world: Sequence[Landmark] | None = None,
) -> bool:
    return _pinch_ratio(lm, lm_world) < ratio


def _extended_fingers(lm: Sequence[Landmark]) -> tuple[bool, bool, bool, bool, bool]:
    thumb = _dist2d(lm[4], lm[17]) > _dist2d(lm[3], lm[17]) * 1.1
    index = _finger_extended(lm, 8, 6)
    middle = _finger_extended(lm, 12, 10)
    ring = _finger_extended(lm, 16, 14)
    pinky = _finger_extended(lm, 20, 18)
    return thumb, index, middle, ring, pinky


def _wrap_angle_deg(delta_deg: float) -> float:
    """Wrap angle delta into (-180, 180] degrees."""
    return ((delta_deg + 180.0) % 360.0) - 180.0


class GestureTracker:
    """Transition-safe state machine converting MediaPipe GestureRecognizer output into UDP packets."""

    def __init__(
        self,
        rotate_gain: float = 240.0,
        pan_gain: float = 2.6,
        zoom_gain: float = 3.2,
        roll_gain: float = 1.0,
        dead_zone: float = 0.004,
        ema_alpha: float = 0.45,
        hold_frames: int = 7,
        min_cutoff: float = 1.4,
        beta: float = 0.045,
        d_cutoff: float = 1.0,
        transition_cooldown: float = 0.22,
        action_cooldown: float = 0.55,
        missing_grace_s: float = 0.12,
        checkbox_dwell_s: float = 0.38,
    ) -> None:
        self.rotate_gain = rotate_gain
        self.pan_gain = pan_gain
        self.zoom_gain = zoom_gain
        self.roll_gain = roll_gain
        self.dead_zone = dead_zone
        self.ema_alpha = ema_alpha
        self.hold_frames = hold_frames
        self.transition_cooldown = transition_cooldown
        self.action_cooldown = action_cooldown
        self.missing_grace_s = missing_grace_s
        self.checkbox_dwell_s = checkbox_dwell_s
        self._bypass_filter = ema_alpha >= 0.999

        self.precision = False
        self.turntable = False
        self.axes: dict[str, bool] = {"X": True, "Y": True, "Z": True}
        self.axes_version: int = 0
        self.viewer_revision = -1
        self.axis_boxes = AXIS_BOXES
        self.pointer: Landmark | None = None
        self.hover_axis: str | None = None
        self.hover_progress: float = 0.0
        self.last_toggled_axis: tuple[str, float] | None = None
        self._hover_start_ts: float | None = None
        self._latched_axis: str | None = None

        self._dx_filter = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self._dy_filter = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self._panx_filter = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self._pany_filter = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self._zoom_filter = OneEuroFilter(max(4.0, min_cutoff), beta, d_cutoff)
        self._roll_filter = OneEuroFilter(min_cutoff, beta, d_cutoff)

        self._prev_pinch_xy: tuple[float, float] | None = None
        self._prev_pan_xy: tuple[float, float] | None = None
        self._prev_two_hand_dist: float | None = None
        self._prev_two_hand_angle: float | None = None

        self._pinch_active = False
        self._active_mode = "idle"  # idle | rotate | pan | zoom
        self._pending_mode: str | None = None
        self._pending_frames = 0

        self._was_two_hand = False
        self._hand_count = 0
        self._two_hand_guard_until = -1.0
        self._action_guard_until = -1.0
        self._last_seen_ts: float | None = None
        self._had_gap = False

        self._hold_started = 0.0
        self._thumb_up_frames = 0
        self._thumb_down_frames = 0
        self._reset_frames = 0
        self._reset_fired = False
        self._thumb_up_fired = False
        self._thumb_down_fired = False

    def _reset_motion_anchors(self) -> None:
        self._prev_pinch_xy = None
        self._prev_pan_xy = None
        self._prev_two_hand_dist = None
        self._prev_two_hand_angle = None
        self._dx_filter.reset()
        self._dy_filter.reset()
        self._panx_filter.reset()
        self._pany_filter.reset()
        self._zoom_filter.reset()
        self._roll_filter.reset()

    def _reset_discrete_holds(self) -> None:
        self._hold_started = 0.0
        self._thumb_up_frames = 0
        self._thumb_down_frames = 0
        self._reset_frames = 0
        self._reset_fired = False
        self._thumb_up_fired = False
        self._thumb_down_fired = False

    def _clear_checkbox_hover(self) -> None:
        self.hover_axis = None
        self.hover_progress = 0.0
        self._hover_start_ts = None
        self._latched_axis = None

    def _filter_val(self, filt: OneEuroFilter, val: float, ts: float) -> float:
        return val if self._bypass_filter else filt.filter(val, ts)

    def accept_viewer_reply(self, reply: bytes) -> bool:
        """Use the rendered Unity button bounds and pick up mouse changes once."""
        if reply == b"SpatialViewer":  # Older editor receiver
            return True
        try:
            tag, revision, mask, x, y, w, h, step = reply.split(b"|")
            if tag != b"SpatialViewer":
                return False
            revision, mask = int(revision), int(mask)
            x, y, w, h, step = map(float, (x, y, w, h, step))
        except ValueError:
            return False
        if revision > self.viewer_revision:
            self.viewer_revision = revision
            self.axes = {axis: bool(mask & (1 << i)) for i, axis in enumerate("XYZ")}
            self._clear_checkbox_hover()
            self.axis_boxes = {
                axis: (x + i * step, y, x + i * step + w, y + h)
                for i, axis in enumerate("XYZ")
            }
        return True

    def update(
        self,
        hands: Sequence[Sequence[Landmark]],
        ts: float | None = None,
        world_hands: Sequence[Sequence[Landmark]] | None = None,
        canned_gestures: Sequence[tuple[str, float]] | None = None,
    ) -> dict:
        self.pointer = None
        now = time.time() if ts is None else float(ts)
        raw_gesture = "None"
        confidence = 0.0
        if canned_gestures:
            raw_gesture, confidence = canned_gestures[0]

        self._hand_count = len(hands)
        # Low-light webcams can deliver only 7.5 fps (133 ms per frame).
        grace = max(self.missing_grace_s, .18) if self._was_two_hand else self.missing_grace_s
        # A partial detection should pause a two-hand gesture, not start
        # one-hand commands or repeatedly throw away the separation anchor.
        if (len(hands) == 1 and self._was_two_hand and self._last_seen_ts is not None
                and now - self._last_seen_ts <= grace):
            self._had_gap = True
            return self._packet("idle", ts=now, confidence=confidence, raw_gesture=raw_gesture)

        # Empty frame handling with brief tracking-loss grace window
        if not hands:
            if (
                self._active_mode in ("rotate", "pan", "zoom")
                and self._last_seen_ts is not None
                and (now - self._last_seen_ts) <= grace
            ):
                self._had_gap = True
                return self._packet(self._active_mode, ts=now, confidence=confidence, raw_gesture=raw_gesture)

            self._reset_motion_anchors()
            self._reset_discrete_holds()
            self._clear_checkbox_hover()
            self._pinch_active = False
            self._active_mode = "idle"
            self._pending_mode = None
            self._pending_frames = 0
            self._was_two_hand = False
            self._had_gap = False
            return self._packet("idle", ts=now)

        was_gap = self._had_gap
        self._had_gap = False
        previous_seen = self._last_seen_ts
        self._last_seen_ts = now
        sens = 0.25 if self.precision else 1.0

        # Two-hand Zoom + Steering-Wheel Roll
        if len(hands) >= 2:
            self._was_two_hand = True
            self._pinch_active = False
            self._reset_discrete_holds()
            self._clear_checkbox_hover()
            self._pending_mode = None
            self._pending_frames = 0

            h0, h1 = hands[0], hands[1]
            c0 = Landmark((h0[0].x + h0[9].x) * 0.5, (h0[0].y + h0[9].y) * 0.5)
            c1 = Landmark((h1[0].x + h1[9].x) * 0.5, (h1[0].y + h1[9].y) * 0.5)
            dist = _dist2d(c0, c1)
            angle_deg = math.degrees(math.atan2(c1.y - c0.y, c1.x - c0.x))

            if (self._active_mode != "zoom" or self._prev_two_hand_dist is None
                    or (was_gap and (abs(dist - self._prev_two_hand_dist) > 0.15
                                    or now - previous_seen > grace * 2))):
                self._reset_motion_anchors()
                self._active_mode = "zoom"
                self._prev_two_hand_dist = self._filter_val(self._zoom_filter, dist, now)
                self._prev_two_hand_angle = angle_deg
                return self._packet("zoom", ts=now, confidence=confidence, raw_gesture=raw_gesture)

            # Filter absolute separation. Only advance the anchor by the motion
            # applied, so slow spreads accumulate and holding still cannot drift.
            distance = self._filter_val(self._zoom_filter, dist, now)
            raw_z = _outside_dead_zone(distance - self._prev_two_hand_dist, self.dead_zone)
            self._prev_two_hand_dist += raw_z
            zoom_delta = raw_z * self.zoom_gain * sens

            raw_roll = _wrap_angle_deg(
                angle_deg - (self._prev_two_hand_angle if self._prev_two_hand_angle is not None else angle_deg)
            )
            # Detection order is unstable. A line joining two palms has a
            # 180-degree period, so reversing the hands must not spin the model.
            raw_roll = (raw_roll + 90.0) % 180.0 - 90.0
            raw_roll = _outside_dead_zone(raw_roll, 1.2)
            self._prev_two_hand_angle += raw_roll
            rot_z = self._filter_val(self._roll_filter, raw_roll, now) * self.roll_gain * sens if self.axes["Z"] else 0.0

            return self._packet(
                "zoom",
                rot_z=rot_z,
                zoom_delta=zoom_delta,
                ts=now,
                confidence=confidence,
                raw_gesture=raw_gesture,
            )

        # Transition guard: 2 hands -> 1 hand settle period prevents stray jump
        if self._was_two_hand:
            self._was_two_hand = False
            self._two_hand_guard_until = previous_seen + self.transition_cooldown
            self._reset_motion_anchors()
            self._reset_discrete_holds()
            self._pinch_active = False
            self._active_mode = "idle"
            self._pending_mode = None
            self._pending_frames = 0

        lm = hands[0]
        lm_world = world_hands[0] if world_hands and len(world_hands) > 0 else None
        pinch_ratio = _pinch_ratio(lm, lm_world)
        thumb, index, middle, ring, pinky = _extended_fingers(lm)
        palm_sz = _palm_size(lm)

        def ml_is(name: str, thresh: float = 0.58) -> bool:
            return raw_gesture == name and confidence >= thresh

        no_ml = raw_gesture in ("None", "") or confidence < .50

        pinch_clear = pinch_ratio >= (PINCH_EXIT_RATIO if self._pinch_active else PINCH_ENTER_RATIO)
        is_open_palm = ml_is("Open_Palm", 0.58) or (
            no_ml and thumb and index and middle and ring and pinky and pinch_clear
        )
        is_fist = ml_is("Closed_Fist", 0.58) or (
            no_ml and not index and not middle and not ring and not pinky
        )
        is_thumb_up = ml_is("Thumb_Up", 0.60) or (
            no_ml and thumb and not index and not middle and not ring and not pinky and lm[4].y < lm[0].y - palm_sz * 0.25
        )
        is_thumb_down = ml_is("Thumb_Down", 0.60) or (
            no_ml and thumb and not index and not middle and not ring and not pinky and lm[4].y > lm[0].y + palm_sz * 0.25
        )
        is_iloveyou = ml_is("ILoveYou", 0.60) or (
            no_ml and thumb and index and not middle and not ring and pinky
        )

        # 1) Open Palm -> Neutral hold / transition bridge (does nothing so user can safely switch gestures)
        if is_open_palm:
            self._reset_motion_anchors()
            self._reset_discrete_holds()
            self._clear_checkbox_hover()
            self._pinch_active = False
            self._active_mode = "idle"
            self._pending_mode = None
            self._pending_frames = 0
            return self._packet("idle", ts=now, confidence=confidence, raw_gesture=raw_gesture)

        # 2) Closed Fist -> Neutral release / idle pose (never locks or triggers pinch-rotate)
        if is_fist:
            self._reset_motion_anchors()
            self._reset_discrete_holds()
            self._clear_checkbox_hover()
            self._pinch_active = False
            self._active_mode = "idle"
            self._pending_mode = None
            self._pending_frames = 0
            return self._packet("idle", ts=now, confidence=confidence, raw_gesture=raw_gesture)

        # Guard window after 2-hand release or discrete action toggle
        if now < self._two_hand_guard_until or now < self._action_guard_until:
            self._reset_motion_anchors()
            self._pinch_active = False
            self._active_mode = "idle"
            self._pending_mode = None
            self._pending_frames = 0
            return self._packet("idle", ts=now, confidence=confidence, raw_gesture=raw_gesture)

        def held(frames: int) -> bool:
            if frames == 1:
                self._hold_started = now
            # Keep the original frame threshold at 30 fps. At low frame rates
            # use elapsed time, still requiring at least three detections.
            count = max(2, self.hold_frames - 1)
            return frames >= count or (frames >= 3 and now - self._hold_started >= count / 30)

        # 3) Thumb Up -> Toggle Auto-Turntable
        if is_thumb_up:
            self._reset_motion_anchors()
            self._clear_checkbox_hover()
            self._pinch_active = False
            self._active_mode = "idle"
            self._pending_mode = None
            self._pending_frames = 0
            self._thumb_down_frames = self._reset_frames = 0
            self._thumb_up_frames += 1
            if held(self._thumb_up_frames) and not self._thumb_up_fired:
                self.turntable = not self.turntable
                self._thumb_up_fired = True
                self._action_guard_until = now + self.action_cooldown
                return self._packet("toggle_turntable", ts=now, confidence=confidence, raw_gesture=raw_gesture)
            return self._packet("idle", ts=now, confidence=confidence, raw_gesture=raw_gesture)

        self._thumb_up_frames = 0
        self._thumb_up_fired = False

        # 4) Thumb Down -> Toggle Precision Slow Mode
        if is_thumb_down:
            self._reset_motion_anchors()
            self._clear_checkbox_hover()
            self._pinch_active = False
            self._active_mode = "idle"
            self._pending_mode = None
            self._pending_frames = 0
            self._reset_frames = 0
            self._thumb_down_frames += 1
            if held(self._thumb_down_frames) and not self._thumb_down_fired:
                self.precision = not self.precision
                self._thumb_down_fired = True
                self._action_guard_until = now + self.action_cooldown
                return self._packet("toggle_precision", ts=now, confidence=confidence, raw_gesture=raw_gesture)
            return self._packet("idle", ts=now, confidence=confidence, raw_gesture=raw_gesture)

        self._thumb_down_frames = 0
        self._thumb_down_fired = False

        # 5) I Love You -> Reset 3D model transform (position, rotation, scale)
        if is_iloveyou:
            self._reset_motion_anchors()
            self._clear_checkbox_hover()
            self._pinch_active = False
            self._active_mode = "idle"
            self._pending_mode = None
            self._pending_frames = 0
            self._reset_frames += 1
            if held(self._reset_frames) and not self._reset_fired:
                self.precision = False
                self.turntable = False
                self._reset_fired = True
                self._action_guard_until = now + self.action_cooldown
                return self._packet("reset", ts=now, confidence=confidence, raw_gesture=raw_gesture)
            return self._packet("idle", ts=now, confidence=confidence, raw_gesture=raw_gesture)

        self._reset_frames = 0
        self._reset_fired = False

        # Pinch hysteresis + ML arbitration against explicit Pointing_Up / Victory
        ml_pointing = ml_is("Pointing_Up", 0.50)
        ml_victory = ml_is("Victory", 0.55)
        is_pointing_up = ml_pointing or (no_ml and index and not middle and not ring and not pinky)
        is_victory = ml_victory or (no_ml and index and middle and not ring and not pinky)

        if ml_is("Pointing_Up", 0.62) or ml_is("Victory", 0.62):
            self._pinch_active = False
        elif self._pinch_active:
            self._pinch_active = pinch_ratio < PINCH_EXIT_RATIO
        else:
            self._pinch_active = pinch_ratio < PINCH_ENTER_RATIO

        # Pointing_Up -> Index-finger axis checkbox selection only (never pans/moves the model)
        if (
            not self._pinch_active
            and self._active_mode not in ("rotate", "pan")
            and is_pointing_up
            and not is_victory
        ):
            self.pointer = lm[8]
            if self.viewer_revision >= 0:
                # Reach the corners without losing the hand at the webcam edge.
                self.pointer = Landmark(
                    min(1.0, max(0.0, (lm[8].x - .15) / .70)),
                    min(1.0, max(0.0, (lm[8].y - .10) / .80)),
                )
            hit = next((axis for axis, (left, top, right, bottom) in self.axis_boxes.items()
                        if left <= self.pointer.x <= right and top <= self.pointer.y <= bottom), None)
            if hit is not None:
                self._reset_motion_anchors()
                self._active_mode = "idle"
                self._pending_mode = None
                self._pending_frames = 0
                if hit == self._latched_axis:
                    self.hover_axis = hit
                    self.hover_progress = 1.0
                    return self._packet("idle", ts=now, confidence=confidence, raw_gesture=raw_gesture)
                if hit != self.hover_axis:
                    self.hover_axis = hit
                    self._hover_start_ts = now
                    self.hover_progress = 0.0
                    self._latched_axis = None
                    return self._packet("idle", ts=now, confidence=confidence, raw_gesture=raw_gesture)
                elapsed = now - (self._hover_start_ts if self._hover_start_ts is not None else now)
                self.hover_progress = min(1.0, elapsed / max(self.checkbox_dwell_s, 1e-3))
                if elapsed >= self.checkbox_dwell_s:
                    self.axes[hit] = not self.axes[hit]
                    self.axes_version += 1
                    self._latched_axis = hit
                    self.last_toggled_axis = (hit, now)
                    self.hover_progress = 1.0
                    return self._packet("toggle_axis", ts=now, confidence=confidence, raw_gesture=f"Axis_{hit}")
                return self._packet("idle", ts=now, confidence=confidence, raw_gesture=raw_gesture)
        self._clear_checkbox_hover()

        if self._pinch_active:
            candidate_mode = "rotate"
        elif is_victory:
            candidate_mode = "pan"
        else:
            candidate_mode = "idle"

        # Smooth mode transitions: direct switch between active continuous modes requires 2 confirming frames
        if candidate_mode == "idle":
            self._active_mode = "idle"
            self._pending_mode = None
            self._pending_frames = 0
            self._reset_motion_anchors()
            return self._packet("idle", ts=now, confidence=confidence, raw_gesture=raw_gesture)

        if candidate_mode != self._active_mode:
            if self._active_mode == "idle":
                self._active_mode = candidate_mode
                self._pending_mode = None
                self._pending_frames = 0
                self._reset_motion_anchors()
            else:
                if self._pending_mode != candidate_mode:
                    self._pending_mode = candidate_mode
                    self._pending_frames = 1
                else:
                    self._pending_frames += 1
                self._reset_motion_anchors()
                if self._pending_frames < 2:
                    return self._packet("idle", ts=now, confidence=confidence, raw_gesture=raw_gesture)
                self._active_mode = candidate_mode
                self._pending_mode = None
                self._pending_frames = 0
        else:
            self._pending_mode = None
            self._pending_frames = 0

        # 6) Rotate (Pinch + Move) constrained by ticked axes
        if self._active_mode == "rotate":
            self.turntable = False
            px = (lm[4].x + lm[8].x) * 0.5
            py = (lm[4].y + lm[8].y) * 0.5
            if self._prev_pinch_xy is None or (was_gap and math.hypot(px - self._prev_pinch_xy[0], py - self._prev_pinch_xy[1]) > 0.15):
                self._reset_motion_anchors()
                self._prev_pinch_xy = (px, py)
                return self._packet("rotate", ts=now, confidence=confidence, raw_gesture=raw_gesture)

            x, y = self._prev_pinch_xy
            dx = _outside_dead_zone(px - x, self.dead_zone)
            dy = _outside_dead_zone(py - y, self.dead_zone)
            self._prev_pinch_xy = (x + dx, y + dy)

            ax, ay, az = self.axes["X"], self.axes["Y"], self.axes["Z"]
            if not (ax or ay or az):
                self._dx_filter.reset()
                self._dy_filter.reset()
                return self._packet("rotate", ts=now, confidence=confidence, raw_gesture=raw_gesture)

            fdx = self._filter_val(self._dx_filter, dx, now)
            fdy = self._filter_val(self._dy_filter, dy, now)

            rot_x = (fdy * self.rotate_gain * sens) if ax else 0.0
            rot_y = (fdx * self.rotate_gain * sens) if ay else 0.0
            rot_z = 0.0
            if az:
                if not ay:
                    rot_z = fdx * self.rotate_gain * sens
                elif not ax:
                    rot_z = fdy * self.rotate_gain * sens

            return self._packet(
                "rotate",
                rot_x=rot_x,
                rot_y=rot_y,
                rot_z=rot_z,
                ts=now,
                confidence=confidence,
                raw_gesture=raw_gesture,
            )

        # 7) Pan / Move (Victory + Move)
        if self._active_mode == "pan":
            px = (lm[8].x + lm[12].x) * 0.5
            py = (lm[8].y + lm[12].y) * 0.5
            if self._prev_pan_xy is None or (was_gap and math.hypot(px - self._prev_pan_xy[0], py - self._prev_pan_xy[1]) > 0.15):
                self._reset_motion_anchors()
                self._prev_pan_xy = (px, py)
                return self._packet("pan", ts=now, confidence=confidence, raw_gesture=raw_gesture)

            x, y = self._prev_pan_xy
            dx = _outside_dead_zone(px - x, self.dead_zone)
            dy = _outside_dead_zone(y - py, self.dead_zone)  # Screen +y is down.
            fpx = self._filter_val(self._panx_filter, dx, now)
            fpy = self._filter_val(self._pany_filter, dy, now)
            self._prev_pan_xy = (x + dx, y - dy)
            return self._packet(
                "pan",
                pan_x=fpx * self.pan_gain * sens,
                pan_y=fpy * self.pan_gain * sens,
                ts=now,
                confidence=confidence,
                raw_gesture=raw_gesture,
            )

        return self._packet("idle", ts=now, confidence=confidence, raw_gesture=raw_gesture)

    def _packet(
        self,
        gesture: str,
        rot_x: float = 0.0,
        rot_y: float = 0.0,
        rot_z: float = 0.0,
        pan_x: float = 0.0,
        pan_y: float = 0.0,
        zoom_delta: float = 0.0,
        ts: float = 0.0,
        confidence: float = 0.0,
        raw_gesture: str = "None",
    ) -> dict:
        return {
            "gesture": gesture,
            "hands": self._hand_count,
            "rotX": round(rot_x, 3),
            "rotY": round(rot_y, 3),
            "rotZ": round(rot_z, 3),
            "panX": round(pan_x, 4),
            "panY": round(pan_y, 4),
            "zoomDelta": round(zoom_delta, 4),
            "axisX": self.axes["X"],
            "axisY": self.axes["Y"],
            "axisZ": self.axes["Z"],
            "axesVersion": self.axes_version,
            "viewerRevision": self.viewer_revision,
            "pointing": self.pointer is not None,
            "pointX": round(self.pointer.x, 5) if self.pointer else 0,
            "pointY": round(self.pointer.y, 5) if self.pointer else 0,
            "hoverAxis": self.hover_axis or "",
            "hoverProgress": round(self.hover_progress, 3),
            "precision": self.precision,
            "turntable": self.turntable,
            "confidence": round(confidence, 2),
            "rawGesture": raw_gesture,
            "ts": ts,
        }


def ensure_model_file(model_path: Path = DEFAULT_MODEL_PATH) -> Path:
    if model_path.is_file() and model_path.stat().st_size > 0:
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = model_path.with_suffix(".task.tmp")
    print(f"Downloading MediaPipe gesture_recognizer.task to {model_path}...", flush=True)
    try:
        urllib.request.urlretrieve(GESTURE_RECOGNIZER_URL, str(tmp_path))
        os.replace(tmp_path, model_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return model_path


def _read_loaded_model_name(export_dir: Path = EXPORT_DIR) -> str | None:
    """Return the filename of the model most recently loaded by Unity (.model_loaded)."""
    marker = Path(export_dir) / ".model_loaded"
    if not marker.is_file():
        return None
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        glb_str = str(data.get("glb", "")).strip()
        return Path(glb_str.replace("\\", "/")).name if glb_str else None
    except (OSError, ValueError, TypeError):
        return None


def _log_error(exc: BaseException, log_file: Path = LOG_FILE) -> None:
    """Write unhandled errors to gesture_bridge.log and stderr so console failures aren't lost."""
    msg = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {type(exc).__name__}: {exc}\n{traceback.format_exc()}\n"
    try:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with log_file.open("a", encoding="utf-8") as fh:
            fh.write(msg)
    except OSError:
        pass
    print(msg, file=sys.stderr, flush=True)


@dataclass
class _Detection:
    points: list[Landmark]
    world: list[Landmark]
    gesture: tuple[str, float]

    @property
    def palm(self) -> Landmark:
        wrist, base = self.points[0], self.points[9]
        return Landmark((wrist.x + base.x) / 2, (wrist.y + base.y) / 2)

    def overlaps(self, other: "_Detection") -> bool:
        # A hand can appear in the full image and both overlapping regions.
        # Use the palm, not handedness (two users may show the same hand).
        size = max(_palm_size(self.points), _palm_size(other.points))
        return _dist2d(self.palm, other.palm) < max(.045, .75 * size)


def _detections(result, width, height, left=0, tile_width=None, pad=0):
    """Map a padded crop back to the mirrored full camera frame."""
    sx = ((tile_width or width) + 2 * pad) / width
    sy = (height + 2 * pad) / height
    worlds = result.hand_world_landmarks or []
    gestures = result.gestures or []
    for i, hand in enumerate(result.hand_landmarks or []):
        if len(hand) != 21:
            continue
        points = [Landmark(p.x * sx + (left - pad) / width, p.y * sy - pad / height, p.z * sx)
                  for p in hand]
        world = [Landmark(p.x, p.y, p.z) for p in worlds[i]] if i < len(worlds) else []
        labels = gestures[i] if i < len(gestures) else []
        gesture = (labels[0].category_name, float(labels[0].score)) if labels else ("None", 0.0)
        yield _Detection(points, world, gesture)


def _find_hands(rgb, result, scan):
    """Keep full-frame tracking and recover misses at a second scale."""
    import cv2

    height, width = rgb.shape[:2]
    found = []

    def add_unique(candidates):
        for hand in candidates:
            if not any(hand.overlaps(existing) for existing in found):
                found.append(hand)
                if len(found) == 2:
                    break

    add_unique(_detections(result, width, height))
    if len(found) == 2:
        return found

    # A small neutral border gives the palm detector room to place its box
    # beyond an image edge. Never mirror the border into a phantom hand.
    tile_width = round(width * .60)
    pad = round(height * .04)
    offsets = [0, width - tile_width]
    if found and found[0].palm.x < .5:
        offsets.reverse()
    for left in offsets:
        crop = cv2.copyMakeBorder(rgb[:, left:left + tile_width], pad, pad, pad, pad,
                                  cv2.BORDER_CONSTANT, value=(85, 85, 85))
        add_unique(_detections(scan(crop), width, height, left, tile_width, pad))
        if len(found) == 2:
            break
    return found


def _open_camera(camera_index: int):
    import cv2

    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open webcam index {camera_index}.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


@contextmanager
def _single_bridge(directory: Path):
    """Serialize camera startup as well as tracking. OS releases this on a crash."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".gesture_bridge.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Another gesture bridge is starting or already active.") from exc
        yield


def run_webcam(
    camera_index: int = 0,
    udp_host: str = "127.0.0.1",
    udp_port: int = 5055,
    export_dir: Path = EXPORT_DIR,
    follow_unity: bool = True,
) -> int:
    import cv2
    from mediapipe import Image as MpImage, ImageFormat
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    model_path = ensure_model_file()

    options = vision.GestureRecognizerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    # Still-image mode isolates the crops from each other and from the video
    # tracker's temporal state, even when the camera only delivers a few fps.
    recovery_options = vision.GestureRecognizerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=.35,
        min_hand_presence_confidence=.35,
    )

    tracker = GestureTracker()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    start_ms = time.monotonic_ns() // 1_000_000
    last_ts_ms = -1
    pid_file = export_dir / ".gesture_bridge.pid"
    model_name = _read_loaded_model_name(export_dir)
    ready = False
    failed_reads = 0
    cap = None
    try:
        with (
            vision.GestureRecognizer.create_from_options(options) as recognizer,
            vision.GestureRecognizer.create_from_options(recovery_options) as recovery,
        ):
            def scan(crop):
                return recovery.recognize(MpImage(image_format=ImageFormat.SRGB, data=crop))

            cap = _open_camera(camera_index)
            last_reply = time.monotonic()
            if follow_unity:
                udp_host = socket.gethostbyname(udp_host)
                sock.settimeout(.02)
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    failed_reads += 1
                    if failed_reads >= 30:
                        raise RuntimeError(f"Webcam {camera_index} stopped returning frames.")
                    time.sleep(.03)
                    continue
                failed_reads = 0

                now_mono = time.monotonic()
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                ts_ms = max(last_ts_ms + 1, (time.monotonic_ns() // 1_000_000) - start_ms)
                last_ts_ms = ts_ms

                result = recognizer.recognize_for_video(
                    MpImage(image_format=ImageFormat.SRGB, data=rgb),
                    ts_ms,
                )
                detections = _find_hands(rgb, result, scan)
                packet = tracker.update(
                    [hand.points for hand in detections],
                    ts=ts_ms / 1000.0,
                    world_hands=[hand.world for hand in detections],
                    canned_gestures=[hand.gesture for hand in detections],
                )
                sock.sendto(json.dumps(packet).encode("utf-8"), (udp_host, udp_port))

                if follow_unity:
                    try:
                        reply, peer = sock.recvfrom(256)
                    except (socket.timeout, ConnectionResetError):
                        reply, peer = b"", None
                    if peer == (udp_host, udp_port) and reply == b"SpatialViewer:closed":
                        break
                    if peer != (udp_host, udp_port) or not tracker.accept_viewer_reply(reply):
                        if now_mono - last_reply > 2:
                            if not ready:
                                raise RuntimeError("Unity did not acknowledge gesture packets on UDP.")
                            print("Unity stopped responding. Releasing webcam.", flush=True)
                            break
                        continue
                    last_reply = now_mono

                if not ready:
                    temp = pid_file.with_suffix(".tmp")
                    temp.write_text(str(os.getpid()), encoding="utf-8")
                    os.replace(temp, pid_file)
                    ready = True
                    print(f"[hand_gesture_bridge] Tracking webcam {camera_index} -> "
                          f"{udp_host}:{udp_port} | Model: {model_name or 'waiting for Unity'}", flush=True)

    except KeyboardInterrupt:
        pass
    finally:
        try:
            if pid_file.is_file() and pid_file.read_text(encoding="utf-8").strip() == str(os.getpid()):
                pid_file.unlink(missing_ok=True)
        except OSError:
            pass
        sock.close()
        if cap is not None:
            cap.release()

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--host", default="127.0.0.1", help="Unity UDP host")
    parser.add_argument("--port", type=int, default=5055, help="Unity UDP port")
    parser.add_argument("--glb", type=Path, default=None, help="Optional .glb model to load in Unity before tracking")
    parser.add_argument("--no-preview", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--export-dir", type=Path, default=EXPORT_DIR, help="Unity watch directory")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--follow-unity", action="store_true", help="Wait for UDP replies and stop when Unity closes")
    args = parser.parse_args()

    try:
        if args.glb is not None:
            glb_path = args.glb.resolve()
            if not glb_path.is_file():
                raise FileNotFoundError(f"GLB file not found: {glb_path}")
            from pipeline.unity import open_in_unity

            print(f"[hand_gesture_bridge] Ensuring {glb_path.name} is open and loaded in Unity...", flush=True)
            open_in_unity(
                [SimpleNamespace(name=glb_path.stem, glb_path=glb_path)],
                launch_gestures=True,
                camera=args.camera, udp_host=args.host, udp_port=args.port,
                wait_for_load=True,
                export_dir=args.export_dir,
            )

            return 0

        if not args.worker:
            from pipeline.unity import start_gesture_bridge
            start_gesture_bridge(args.export_dir, args.host, args.port, camera=args.camera)
            return 0

        with _single_bridge(args.export_dir):
            return run_webcam(args.camera, args.host, args.port, export_dir=args.export_dir, follow_unity=args.follow_unity)
    except Exception as exc:
        _log_error(exc, args.export_dir / "gesture_bridge.log")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
