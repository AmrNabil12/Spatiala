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

AXIS_COLORS_RGB: dict[str, tuple[int, int, int]] = {
    "X": (255, 95, 95),
    "Y": (80, 235, 130),
    "Z": (95, 165, 255),
}


def _hit_test_axis(x: float, y: float) -> str | None:
    """Return 'X', 'Y', or 'Z' if normalized point (x, y) lies inside its checkbox card."""
    for axis, (x1, y1, x2, y2) in AXIS_BOXES.items():
        if x1 <= x <= x2 and y1 <= y <= y2:
            return axis
    return None

# MediaPipe 21-point hand skeleton connections for preview overlay
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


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
        self.hover_axis: str | None = None
        self.hover_progress: float = 0.0
        self.last_toggled_axis: tuple[str, float] | None = None
        self._hover_start_ts: float | None = None
        self._latched_axis: str | None = None

        self._dx_filter = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self._dy_filter = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self._panx_filter = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self._pany_filter = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self._zoom_filter = OneEuroFilter(min_cutoff, beta, d_cutoff)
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
        self._two_hand_guard_until = -1.0
        self._action_guard_until = -1.0
        self._last_seen_ts: float | None = None
        self._had_gap = False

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

    def update(
        self,
        hands: Sequence[Sequence[Landmark]],
        ts: float | None = None,
        world_hands: Sequence[Sequence[Landmark]] | None = None,
        canned_gestures: Sequence[tuple[str, float]] | None = None,
    ) -> dict:
        now = time.time() if ts is None else float(ts)
        raw_gesture = "None"
        confidence = 0.0
        if canned_gestures:
            raw_gesture, confidence = canned_gestures[0]

        # Empty frame handling with brief tracking-loss grace window
        if not hands:
            if (
                self._active_mode in ("rotate", "pan", "zoom")
                and self._last_seen_ts is not None
                and (now - self._last_seen_ts) <= self.missing_grace_s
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

            zoom_delta = 0.0
            rot_z = 0.0
            if self._active_mode != "zoom" or self._prev_two_hand_dist is None or (was_gap and abs(dist - self._prev_two_hand_dist) > 0.15):
                self._reset_motion_anchors()
                self._active_mode = "zoom"
                self._prev_two_hand_dist = dist
                self._prev_two_hand_angle = angle_deg
                return self._packet("zoom", ts=now, confidence=confidence, raw_gesture=raw_gesture)

            raw_z = dist - self._prev_two_hand_dist
            if abs(raw_z) < self.dead_zone:
                raw_z = 0.0
            zoom_delta = self._filter_val(self._zoom_filter, raw_z, now) * self.zoom_gain * sens

            raw_roll = _wrap_angle_deg(
                angle_deg - (self._prev_two_hand_angle if self._prev_two_hand_angle is not None else angle_deg)
            )
            # Detection order is unstable. A line joining two palms has a
            # 180-degree period, so reversing the hands must not spin the model.
            raw_roll = (raw_roll + 90.0) % 180.0 - 90.0
            if abs(raw_roll) < 1.2:
                raw_roll = 0.0
            rot_z = self._filter_val(self._roll_filter, raw_roll, now) * self.roll_gain * sens if self.axes["Z"] else 0.0

            self._prev_two_hand_dist = dist
            self._prev_two_hand_angle = angle_deg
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
            self._two_hand_guard_until = now + self.transition_cooldown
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

        no_ml = raw_gesture in ("None", "")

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

        action_hold = max(2, self.hold_frames - 1)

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
            if self._thumb_up_frames >= action_hold and not self._thumb_up_fired:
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
            if self._thumb_down_frames >= action_hold and not self._thumb_down_fired:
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
            if self._reset_frames >= action_hold and not self._reset_fired:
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
            hit = _hit_test_axis(lm[8].x, lm[8].y)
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
                    self._action_guard_until = now + 0.15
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

            dx = px - self._prev_pinch_xy[0]
            dy = py - self._prev_pinch_xy[1]
            self._prev_pinch_xy = (px, py)

            ax, ay, az = self.axes["X"], self.axes["Y"], self.axes["Z"]
            if not (ax or ay or az):
                self._dx_filter.reset()
                self._dy_filter.reset()
                return self._packet("rotate", ts=now, confidence=confidence, raw_gesture=raw_gesture)

            if abs(dx) < self.dead_zone:
                dx = 0.0
            if abs(dy) < self.dead_zone:
                dy = 0.0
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

            dx = px - self._prev_pan_xy[0]
            dy = self._prev_pan_xy[1] - py  # screen +y is down -> hand up yields positive panY
            if abs(dx) < self.dead_zone:
                dx = 0.0
            if abs(dy) < self.dead_zone:
                dy = 0.0
            fpx = self._filter_val(self._panx_filter, dx, now)
            fpy = self._filter_val(self._pany_filter, dy, now)
            self._prev_pan_xy = (px, py)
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


def _draw_hands(frame, hand_landmarks_list, is_rgb: bool = False) -> None:
    import cv2

    line_color = (255, 210, 0) if is_rgb else (0, 210, 255)
    h, w = frame.shape[:2]
    for hand in hand_landmarks_list:
        pts = [(int(p.x * w), int(p.y * h)) for p in hand]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], line_color, 2)
        for px, py in pts:
            cv2.circle(frame, (px, py), 4, (255, 255, 255), -1)


def _draw_axis_checkboxes(rgb, tracker: GestureTracker, hands: Sequence[Sequence[Landmark]], now_ts: float) -> None:
    """Render compact horizontal X/Y/Z axis checkboxes and an index-finger cursor on the RGB frame."""
    import cv2

    h, w = rgb.shape[:2]

    for axis, (x1, y1, x2, y2) in AXIS_BOXES.items():
        px1, py1, px2, py2 = int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h)
        checked = tracker.axes[axis]
        hovering = tracker.hover_axis == axis
        recently_toggled = (
            tracker.last_toggled_axis is not None
            and tracker.last_toggled_axis[0] == axis
            and (now_ts - tracker.last_toggled_axis[1]) <= 0.35
        )
        base_col = AXIS_COLORS_RGB[axis]
        bg_col = (34, 40, 48) if checked else (20, 22, 26)
        border_col = (255, 235, 110) if (hovering or recently_toggled) else (base_col if checked else (95, 100, 110))
        cv2.rectangle(rgb, (px1, py1), (px2, py2), bg_col, -1)
        cv2.rectangle(rgb, (px1, py1), (px2, py2), border_col, 2)

        # Checkbox square on the left of the compact horizontal card
        box_sz = max(14, int((py2 - py1) * 0.52))
        bx1 = px1 + 7
        by1 = (py1 + py2 - box_sz) // 2
        bx2, by2 = bx1 + box_sz, by1 + box_sz
        if checked:
            cv2.rectangle(rgb, (bx1, by1), (bx2, by2), base_col, -1)
            p_a = (bx1 + int(box_sz * 0.20), by1 + int(box_sz * 0.52))
            p_b = (bx1 + int(box_sz * 0.44), by1 + int(box_sz * 0.78))
            p_c = (bx1 + int(box_sz * 0.84), by1 + int(box_sz * 0.24))
            cv2.line(rgb, p_a, p_b, (15, 18, 22), 2)
            cv2.line(rgb, p_b, p_c, (15, 18, 22), 2)
        else:
            cv2.rectangle(rgb, (bx1, by1), (bx2, by2), (130, 135, 145), 2)

        label_col = (245, 248, 252) if checked else (130, 135, 145)
        cv2.putText(
            rgb,
            axis,
            (bx2 + 8, by2 - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            label_col,
            2,
        )

        if hovering and tracker.hover_progress > 0.0:
            fill_w = max(2, int((px2 - px1 - 4) * min(1.0, tracker.hover_progress)))
            cv2.rectangle(rgb, (px1 + 2, py2 - 4), (px1 + 2 + fill_w, py2 - 1), (255, 235, 110), -1)

    if hands and hands[0][8].x <= 0.42 and hands[0][8].y <= 0.28:
        fx, fy = int(hands[0][8].x * w), int(hands[0][8].y * h)
        cursor_col = (255, 235, 110) if tracker.hover_axis else (100, 255, 220)
        cv2.circle(rgb, (fx, fy), 8, cursor_col, 2)
        cv2.circle(rgb, (fx, fy), 2, (255, 255, 255), -1)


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


class _PreviewWindow:
    """Shows webcam + landmark overlay using cv2 highgui or a tkinter fallback."""

    def __init__(self, title: str = "SpatialViewer - Webcam Hand Gestures", enabled: bool = True) -> None:
        self.title = title
        self.mode = "cv2" if enabled else "none"
        self._root = None
        self._label = None
        self._photo = None
        self._cv2_opened = False
        self._pil_image = None
        self._image_tk = None
        self._quit_requested = False
        self._reset_requested = False

    def _on_close(self) -> None:
        self._quit_requested = True

    def _on_key(self, event) -> None:
        keysym = (getattr(event, "keysym", "") or "").lower()
        if keysym in ("q", "escape"):
            self._quit_requested = True
        elif keysym == "r":
            self._reset_requested = True

    def show(self, frame, is_rgb: bool = False) -> tuple[bool, bool]:
        self._reset_requested = False
        if self.mode == "none":
            return False, False

        import cv2

        if self.mode == "cv2":
            try:
                bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR) if is_rgb else frame
                cv2.imshow(self.title, bgr)
                if not self._cv2_opened:
                    self._cv2_opened = True
                    print(f"[hand_gesture_bridge] Webcam preview opened (cv2): {self.title}", flush=True)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) == 0:
                    self._quit_requested = True
                elif key in (ord("r"), ord("R")):
                    self._reset_requested = True
                return self._quit_requested, self._reset_requested
            except cv2.error:
                self._cv2_opened = False
                self.mode = "tk"

        if self.mode == "tk":
            if self._root is None:
                try:
                    import tkinter as tk
                    from PIL import Image, ImageTk

                    root = tk.Tk()
                    root.title(self.title)
                    root.protocol("WM_DELETE_WINDOW", self._on_close)
                    root.bind("<Key>", self._on_key)
                    root.lift()
                    root.attributes("-topmost", True)
                    root.after(1000, lambda: root.attributes("-topmost", False))
                    try:
                        root.focus_force()
                    except Exception:
                        pass
                    label = tk.Label(root)
                    label.pack()
                    self._root = root
                    self._label = label
                    self._pil_image = Image
                    self._image_tk = ImageTk
                    print(f"[hand_gesture_bridge] Webcam preview opened (tk): {self.title}", flush=True)
                except Exception as exc:
                    print(f"Preview window unavailable ({exc}); running headless. Press Ctrl+C to quit.", flush=True)
                    self.mode = "none"
                    return False, False

            try:
                rgb = frame if is_rgb else cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                photo = self._image_tk.PhotoImage(image=self._pil_image.fromarray(rgb))
                self._photo = photo
                self._label.configure(image=photo)
                self._root.update_idletasks()
                self._root.update()
            except Exception:
                self._quit_requested = True

            return self._quit_requested, self._reset_requested

        return False, False

    def close(self) -> None:
        if self.mode == "cv2":
            try:
                import cv2

                cv2.destroyAllWindows()
            except Exception:
                pass
        elif self.mode == "tk" and self._root is not None:
            try:
                self._root.destroy()
            except Exception:
                pass
            self._root = None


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
    show_preview: bool = True,
    export_dir: Path = EXPORT_DIR,
    follow_unity: bool = False,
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
        min_hand_detection_confidence=0.55,
        min_hand_presence_confidence=0.55,
        min_tracking_confidence=0.55,
    )

    tracker = GestureTracker()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    preview = _PreviewWindow(enabled=show_preview)
    start_ms = time.monotonic_ns() // 1_000_000
    last_ts_ms = -1
    prev_loop_t = time.monotonic()
    fps = 0.0

    pid_file = export_dir / ".gesture_bridge.pid"
    model_name = _read_loaded_model_name(export_dir)
    last_model_check = time.monotonic()
    ready = False
    failed_reads = 0
    cap = None
    try:
        with vision.GestureRecognizer.create_from_options(options) as recognizer:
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
                dt_loop = max(1e-4, now_mono - prev_loop_t)
                prev_loop_t = now_mono
                fps = (0.9 * fps + 0.1 * (1.0 / dt_loop)) if fps > 0 else (1.0 / dt_loop)

                if now_mono - last_model_check >= 2.0:
                    model_name = _read_loaded_model_name(export_dir)
                    last_model_check = now_mono

                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                ts_ms = max(last_ts_ms + 1, (time.monotonic_ns() // 1_000_000) - start_ms)
                last_ts_ms = ts_ms

                result = recognizer.recognize_for_video(
                    MpImage(image_format=ImageFormat.SRGB, data=rgb),
                    ts_ms,
                )
                hands = [
                    [Landmark(p.x, p.y, p.z) for p in hand]
                    for hand in (result.hand_landmarks or [])
                ]
                world_hands = [
                    [Landmark(p.x, p.y, p.z) for p in hand]
                    for hand in (result.hand_world_landmarks or [])
                ]
                canned_gestures = [
                    (g[0].category_name, float(g[0].score)) if g else ("None", 0.0)
                    for g in (result.gestures or [])
                ]

                packet = tracker.update(
                    hands,
                    ts=ts_ms / 1000.0,
                    world_hands=world_hands,
                    canned_gestures=canned_gestures,
                )
                sock.sendto(json.dumps(packet).encode("utf-8"), (udp_host, udp_port))

                if follow_unity:
                    try:
                        reply, peer = sock.recvfrom(64)
                    except (socket.timeout, ConnectionResetError):
                        reply, peer = b"", None
                    if reply != b"SpatialViewer" or peer != (udp_host, udp_port):
                        if now_mono - last_reply > 10:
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

                if preview.mode != "none":
                    if result.hand_landmarks:
                        _draw_hands(rgb, result.hand_landmarks, is_rgb=True)
                    _draw_axis_checkboxes(rgb, tracker, hands, ts_ms / 1000.0)

                    badges = []
                    if packet["turntable"]:
                        badges.append("SPIN")
                    if packet["precision"]:
                        badges.append("SLOW")
                    active_axes = "".join(ax for ax in ("X", "Y", "Z") if tracker.axes[ax]) or "NONE"
                    badges.append(f"AXES:{active_axes}")
                    badge_str = f" [{' '.join(badges)}]" if badges else ""
                    ml_str = f" ({packet['rawGesture']} {packet['confidence']:.2f})" if packet["rawGesture"] != "None" else ""

                    h, w = rgb.shape[:2]
                    cv2.rectangle(rgb, (0, 0), (w, 40), (18, 22, 28), -1)
                    cv2.rectangle(rgb, (0, h - 30), (w, h), (18, 22, 28), -1)
                    top_txt = f"{model_name or 'Unity'} | {packet['gesture'].upper()}{badge_str}{ml_str} | {fps:.0f} FPS"
                    cv2.putText(rgb, top_txt, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (100, 255, 160), 2)
                    cv2.putText(
                        rgb,
                        "Pinch:Rot | V:Move | PointBox:Axis | 2Hand:Zoom+Roll | ThumbUp:Spin | ThumbDn:Slow | ILY:Reset | Palm:Hold",
                        (8, h - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.34,
                        (225, 225, 225),
                        1,
                    )

                should_quit, should_reset = preview.show(rgb, is_rgb=True)
                if should_quit:
                    break
                if should_reset:
                    tracker.precision = False
                    tracker.turntable = False
                    sock.sendto(
                        json.dumps({
                            "gesture": "reset",
                            "rotX": 0.0,
                            "rotY": 0.0,
                            "rotZ": 0.0,
                            "panX": 0.0,
                            "panY": 0.0,
                            "zoomDelta": 0.0,
                            "axisX": tracker.axes["X"],
                            "axisY": tracker.axes["Y"],
                            "axisZ": tracker.axes["Z"],
                            "axesVersion": tracker.axes_version,
                            "precision": False,
                            "turntable": False,
                            "confidence": 1.0,
                            "rawGesture": "KeyReset",
                            "ts": time.time(),
                        }).encode("utf-8"),
                        (udp_host, udp_port),
                    )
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
        preview.close()

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--host", default="127.0.0.1", help="Unity UDP host")
    parser.add_argument("--port", type=int, default=5055, help="Unity UDP port")
    parser.add_argument("--glb", type=Path, default=None, help="Optional .glb model to load in Unity before tracking")
    parser.add_argument("--no-preview", action="store_true", help="Disable webcam preview window (headless UDP only)")
    parser.add_argument("--export-dir", type=Path, default=EXPORT_DIR, help="Unity watch directory")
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
                launch_gestures=False,
                wait_for_load=True,
                export_dir=args.export_dir,
            )

        with _single_bridge(args.export_dir):
            return run_webcam(args.camera, args.host, args.port, show_preview=not args.no_preview,
                              export_dir=args.export_dir, follow_unity=args.follow_unity or args.glb is not None)
    except Exception as exc:
        _log_error(exc, args.export_dir / "gesture_bridge.log")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
