"""Unit tests for the hand-gesture state machine in hand_gesture_bridge.py."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hand_gesture_bridge import GestureTracker, Landmark, _find_hands


def _base_hand() -> list[Landmark]:
    # 21 landmarks with wrist at (0.5, 0.8) and palm center at (0.5, 0.6)
    pts = [Landmark(0.5, 0.8) for _ in range(21)]
    pts[0] = Landmark(0.5, 0.8)
    pts[3] = Landmark(0.42, 0.65)
    pts[4] = Landmark(0.35, 0.58)
    pts[5] = Landmark(0.46, 0.60)
    pts[6] = Landmark(0.46, 0.50)
    pts[8] = Landmark(0.46, 0.35)
    pts[9] = Landmark(0.50, 0.60)
    pts[10] = Landmark(0.50, 0.50)
    pts[12] = Landmark(0.50, 0.34)
    pts[13] = Landmark(0.54, 0.60)
    pts[14] = Landmark(0.54, 0.50)
    pts[16] = Landmark(0.54, 0.35)
    pts[17] = Landmark(0.58, 0.62)
    pts[18] = Landmark(0.58, 0.52)
    pts[20] = Landmark(0.58, 0.38)
    return pts


def _shift_hand(pts: list[Landmark], dx: float, dy: float) -> list[Landmark]:
    return [Landmark(p.x + dx, p.y + dy, p.z) for p in pts]


class TestEdgeDetection(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.frame = np.zeros((480, 640, 3), dtype=np.uint8)

    @staticmethod
    def result(*hands):
        return SimpleNamespace(hand_landmarks=list(hands), hand_world_landmarks=list(hands),
                               gestures=[[SimpleNamespace(category_name="Victory", score=.9)] for _ in hands])

    def test_missed_hand_recovered_with_original_coordinates_and_label(self):
        left = _shift_hand(_base_hand(), -.36, 0)
        right = _shift_hand(_base_hand(), .38, -.32)
        right[8].z = -.12

        def scan(tile):
            height, width = tile.shape[:2]
            pad = (height - 480) // 2
            offset = 640 - (width - 2 * pad)
            points = [Landmark((p.x*640 - offset + pad) / width, (p.y*480 + pad) / height, p.z*640/width)
                      for p in right]
            return self.result(points)

        recovered = _find_hands(self.frame, self.result(left), scan)
        self.assertEqual(len(recovered), 2)
        self.assertEqual(recovered[1].gesture, ("Victory", .9))
        for actual, expected in zip(recovered[1].points, right):
            self.assertAlmostEqual(actual.x, expected.x)
            self.assertAlmostEqual(actual.y, expected.y)
            self.assertAlmostEqual(actual.z, expected.z)

    def test_no_hands_in_primary_can_recover_both_edges(self):
        scans = iter([_shift_hand(_base_hand(), -.36, -.30), _shift_hand(_base_hand(), .36, .15)])
        found = _find_hands(self.frame, self.result(), lambda _: self.result(next(scans)))
        self.assertEqual(len(found), 2)
        self.assertLess(found[0].palm.x, .15)
        self.assertGreater(found[1].palm.x, .85)

    def test_repeated_palm_in_full_frame_and_crops_cannot_start_zoom(self):
        hand = _base_hand()
        count = 0

        def scan(tile):
            nonlocal count
            height, width = tile.shape[:2]
            pad = (height - 480) // 2
            offset = count * (640 - width + 2 * pad)
            count += 1
            return self.result([Landmark((p.x*640 - offset + pad) / width, (p.y*480 + pad) / height)
                                for p in hand])

        found = _find_hands(self.frame, self.result(hand, _shift_hand(hand, .01, 0)), scan)
        self.assertEqual(count, 2)
        self.assertEqual(len(found), 1)

    def test_two_distinct_palms_skip_extra_inference(self):
        hands = self.result(_shift_hand(_base_hand(), -.31, 0), _shift_hand(_base_hand(), .31, 0))
        found = _find_hands(self.frame, hands, lambda _: self.fail("Unnecessary edge pass"))
        self.assertEqual(len(found), 2)


class TestGestureTracker(unittest.TestCase):
    def test_pinch_rotate(self) -> None:
        tracker = GestureTracker(dead_zone=0.001, ema_alpha=1.0)
        h1 = _base_hand()
        # Bring thumb tip (4) close to index tip (8)
        h1[4] = Landmark(0.46, 0.36)
        p1 = tracker.update([h1], ts=1.0)
        self.assertEqual(p1["gesture"], "rotate")
        self.assertEqual(p1["rotY"], 0.0)

        h2 = _shift_hand(h1, 0.05, -0.02)
        p2 = tracker.update([h2], ts=1.03)
        self.assertEqual(p2["gesture"], "rotate")
        self.assertGreater(p2["rotY"], 0.0)
        self.assertLess(p2["rotX"], 0.0)

    def test_two_hand_zoom(self) -> None:
        tracker = GestureTracker(dead_zone=0.001, ema_alpha=1.0)
        left = _shift_hand(_base_hand(), -0.15, 0.0)
        right = _shift_hand(_base_hand(), 0.15, 0.0)
        p1 = tracker.update([left, right], ts=1.0)
        self.assertEqual(p1["gesture"], "zoom")
        self.assertEqual(p1["zoomDelta"], 0.0)

        left2 = _shift_hand(left, -0.05, 0.0)
        right2 = _shift_hand(right, 0.05, 0.0)
        p2 = tracker.update([left2, right2], ts=1.03)
        self.assertEqual(p2["gesture"], "zoom")
        self.assertGreater(p2["zoomDelta"], 0.0)

    def test_slow_two_hand_zoom_accumulates_and_reverses_with_partial_drops(self):
        for drop in (False, True):
            tracker = GestureTracker()
            def move(i, separation):
                pair = [_shift_hand(_base_hand(), side * separation / 2, 0) for side in (-1, 1)]
                if drop and i % 2:
                    pair.pop()
                packet = tracker.update(pair, ts=1+i/30)
                self.assertEqual(packet["hands"], len(pair))
                self.assertEqual(packet["rotZ"], 0)
                return packet["zoomDelta"]

            # Each frame travels less than the historical per-frame threshold.
            spread = sum(move(i, .3 + .003*i) for i in range(41))
            close = sum(move(i, .42 - .003*(i-40)) for i in range(41, 81))
            self.assertGreater(spread, .30)
            self.assertLess(close, -.30)
            settled = sum(move(i, .30) for i in range(81, 110))
            self.assertAlmostEqual(spread + close + settled, 0, delta=.02)

    def test_webcam_at_seven_and_a_half_fps_keeps_zoom_and_short_holds(self):
        tracker = GestureTracker()
        left = _shift_hand(_base_hand(), -.15, 0)
        right = _shift_hand(_base_hand(), .15, 0)
        tracker.update([left, right], ts=0)
        pause = tracker.update([left], ts=1/7.5)
        self.assertEqual(pause["hands"], 1)
        self.assertEqual(pause["gesture"], "idle")
        resume = tracker.update([left, _shift_hand(right, .06, 0)], ts=2/7.5)
        self.assertGreater(resume["zoomDelta"], .1)
        for i in range(3):
            packet = tracker.update([left], ts=1+i/7.5, canned_gestures=[("Thumb_Up", .94)])
        self.assertEqual(packet["gesture"], "toggle_turntable")
        self.assertTrue(packet["turntable"])

    def test_zoom_does_not_drift_on_stationary_hands_or_jump_after_loss(self):
        tracker = GestureTracker()
        left = _shift_hand(_base_hand(), -.15, 0)
        right = _shift_hand(_base_hand(), .15, 0)
        for i in range(40):
            packet = tracker.update([left, _shift_hand(right, .001*(-1)**i, 0)], ts=1+i/30)
            self.assertEqual(packet["zoomDelta"], 0)
        tracker.update([left], ts=2.4)
        packet = tracker.update([left, _shift_hand(right, .22, 0)], ts=2.45)
        self.assertEqual(packet["zoomDelta"], 0)

    def test_fist_and_open_palm_stay_idle_and_bridge_transitions(self) -> None:
        tracker = GestureTracker(hold_frames=2, dead_zone=0.001, ema_alpha=1.0)
        fist = _base_hand()
        # Curl all 4 fingers below PIP
        for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)):
            fist[tip] = Landmark(fist[pip].x, fist[pip].y + 0.12)

        for i in range(4):
            pkt = tracker.update([fist], ts=1.0 + i * 0.03)
            self.assertEqual(pkt["gesture"], "idle")
            self.assertNotIn("locked", pkt)

        # Immediately pinching after a fist works with zero lock-out
        pinch = _base_hand()
        pinch[4] = Landmark(0.46, 0.36)
        p_rot = tracker.update([pinch], ts=1.20)
        self.assertEqual(p_rot["gesture"], "rotate")

        # Open Palm stays idle indefinitely (never triggers reset or clears precision/turntable)
        tracker.precision = True
        tracker.turntable = True
        palm = _base_hand()
        for i in range(10):
            pkt_palm = tracker.update([palm], ts=2.0 + i * 0.03, canned_gestures=[("Open_Palm", 0.92)])
            self.assertEqual(pkt_palm["gesture"], "idle")
            self.assertEqual(pkt_palm["rotX"], 0.0)
            self.assertEqual(pkt_palm["rotY"], 0.0)
            self.assertEqual(pkt_palm["panX"], 0.0)
            self.assertEqual(pkt_palm["panY"], 0.0)
        self.assertTrue(tracker.precision)
        self.assertTrue(tracker.turntable)

        # Using Open Palm as a bridge into Victory pan anchors cleanly with zero spike
        victory = _base_hand()
        for tip, pip in ((16, 14), (20, 18)):
            victory[tip] = Landmark(victory[pip].x, victory[pip].y + 0.12)
        p_v1 = tracker.update([victory], ts=2.40, canned_gestures=[("Victory", 0.90)])
        self.assertEqual(p_v1["gesture"], "pan")
        self.assertEqual(p_v1["panX"], 0.0)
        self.assertEqual(p_v1["panY"], 0.0)
        p_v2 = tracker.update([_shift_hand(victory, 0.06, -0.04)], ts=2.43, canned_gestures=[("Victory", 0.90)])
        self.assertEqual(p_v2["gesture"], "pan")
        self.assertGreater(p_v2["panX"], 0.0)
        self.assertGreater(p_v2["panY"], 0.0)

    def test_pinch_hysteresis_and_3d_world_landmarks(self) -> None:
        tracker = GestureTracker(dead_zone=0.001, ema_alpha=1.0)

        # 2D landmarks appear non-pinching, while 3D world landmarks show clear pinch (< 0.36)
        h_2d = _base_hand()
        h_world_pinch = _base_hand()
        h_world_pinch[4] = Landmark(0.46, 0.36, 0.0)  # dist ~0.01, ratio ~0.05 < 0.36
        p1 = tracker.update([h_2d], ts=1.0, world_hands=[h_world_pinch])
        self.assertEqual(p1["gesture"], "rotate")

        # Relax fingers slightly to 0.43 ratio -> between enter (0.36) and exit (0.50), hysteresis stays active!
        h_world_mid = _base_hand()
        h_world_mid[8] = Landmark(0.46, 0.35, 0.0)
        h_world_mid[4] = Landmark(0.46, 0.35 + 0.086, 0.0)  # palm_size=0.2 -> 0.43
        p2 = tracker.update([_shift_hand(h_2d, 0.03, 0.0)], ts=1.03, world_hands=[h_world_mid])
        self.assertEqual(p2["gesture"], "rotate")
        self.assertGreater(p2["rotY"], 0.0)

        # Release past 0.50 -> cleanly exits pinch
        h_world_open = _base_hand()  # ratio > 0.50
        p3 = tracker.update([h_2d], ts=1.06, world_hands=[h_world_open])
        self.assertEqual(p3["gesture"], "idle")

    def test_victory_pan_and_transition_zero_spike(self) -> None:
        tracker = GestureTracker(dead_zone=0.001, ema_alpha=1.0)
        # Enter rotate via pinch
        pinch = _base_hand()
        pinch[4] = Landmark(0.46, 0.36)
        tracker.update([pinch], ts=1.0)
        p_rot = tracker.update([_shift_hand(pinch, 0.04, 0.0)], ts=1.03)
        self.assertEqual(p_rot["gesture"], "rotate")
        self.assertGreater(p_rot["rotY"], 0.0)

        # Switch directly to Victory -> frame 1 suppresses transition spike ("idle"), frame 2 enters "pan" with 0.0 delta
        victory = _base_hand()
        for tip, pip in ((16, 14), (20, 18)):
            victory[tip] = Landmark(victory[pip].x, victory[pip].y + 0.12)

        p_t1 = tracker.update([victory], ts=1.06, canned_gestures=[("Victory", 0.90)])
        self.assertEqual(p_t1["gesture"], "idle")
        self.assertEqual(p_t1["panX"], 0.0)
        self.assertEqual(p_t1["rotY"], 0.0)

        p_t2 = tracker.update([victory], ts=1.09, canned_gestures=[("Victory", 0.90)])
        self.assertEqual(p_t2["gesture"], "pan")
        self.assertEqual(p_t2["panX"], 0.0)
        self.assertEqual(p_t2["panY"], 0.0)

        # Frame 3 moving right + up -> smooth positive panX and panY without rotation bleed
        p_pan = tracker.update([_shift_hand(victory, 0.05, -0.04)], ts=1.12, canned_gestures=[("Victory", 0.90)])
        self.assertEqual(p_pan["gesture"], "pan")
        self.assertGreater(p_pan["panX"], 0.0)
        self.assertGreater(p_pan["panY"], 0.0)
        self.assertEqual(p_pan["rotY"], 0.0)

        # Moving left + down -> negative panX and panY (never triggers next_model/prev_model)
        p_pan2 = tracker.update([_shift_hand(victory, -0.15, 0.05)], ts=1.15, canned_gestures=[("Victory", 0.90)])
        self.assertEqual(p_pan2["gesture"], "pan")
        self.assertLess(p_pan2["panX"], 0.0)
        self.assertLess(p_pan2["panY"], 0.0)

        # Pointing_Up outside axis checkboxes stays idle and does NOT pan the model
        point = _base_hand()
        for tip, pip in ((12, 10), (16, 14), (20, 18)):
            point[tip] = Landmark(point[pip].x, point[pip].y + 0.12)
        p_pt1 = tracker.update([point], ts=1.20, canned_gestures=[("Pointing_Up", 0.90)])
        p_pt2 = tracker.update([_shift_hand(point, 0.08, -0.06)], ts=1.23, canned_gestures=[("Pointing_Up", 0.90)])
        self.assertEqual(p_pt1["gesture"], "idle")
        self.assertEqual(p_pt2["gesture"], "idle")
        self.assertEqual(p_pt2["panX"], 0.0)
        self.assertEqual(p_pt2["panY"], 0.0)

    def test_two_hand_zoom_and_roll_plus_one_hand_settle_guard(self) -> None:
        tracker = GestureTracker(dead_zone=0.001, ema_alpha=1.0, transition_cooldown=0.22)
        left = _shift_hand(_base_hand(), -0.20, 0.0)
        right = _shift_hand(_base_hand(), 0.20, 0.0)
        p1 = tracker.update([left, right], ts=1.0)
        self.assertEqual(p1["gesture"], "zoom")
        self.assertEqual(p1["rotZ"], 0.0)

        # Spread apart AND tilt like a steering wheel
        left2 = _shift_hand(_base_hand(), -0.25, -0.05)
        right2 = _shift_hand(_base_hand(), 0.25, 0.05)
        p2 = tracker.update([left2, right2], ts=1.03)
        self.assertEqual(p2["gesture"], "zoom")
        self.assertGreater(p2["zoomDelta"], 0.0)
        self.assertNotEqual(p2["rotZ"], 0.0)

        # Drop one hand while pinching -> transition_cooldown suppresses stray 1-hand rotation!
        pinch = _base_hand()
        pinch[4] = Landmark(0.46, 0.36)
        p_guard1 = tracker.update([pinch], ts=1.06)
        self.assertEqual(p_guard1["gesture"], "idle")
        p_guard2 = tracker.update([_shift_hand(pinch, 0.08, 0.0)], ts=1.15)
        self.assertEqual(p_guard2["gesture"], "idle")

        # After cooldown expires (> 0.22s since 1.06), single-hand pinch anchors cleanly at 0.0 then rotates
        p_after1 = tracker.update([pinch], ts=1.30)
        self.assertEqual(p_after1["gesture"], "rotate")
        self.assertEqual(p_after1["rotY"], 0.0)

    def test_hand_order_reversal_does_not_cause_half_turn(self):
        tracker = GestureTracker(ema_alpha=1.0)
        left = _shift_hand(_base_hand(), -.2, .01)
        right = _shift_hand(_base_hand(), .2, -.01)
        tracker.update([left, right], ts=1)
        packet = tracker.update([right, left], ts=1.03)
        self.assertEqual(packet["rotZ"], 0)
        self.assertEqual(packet["zoomDelta"], 0)

    def test_missing_frame_grace_window(self) -> None:
        tracker = GestureTracker(dead_zone=0.001, ema_alpha=1.0, missing_grace_s=0.12)
        pinch = _base_hand()
        pinch[4] = Landmark(0.46, 0.36)
        tracker.update([pinch], ts=1.0)
        p_rot = tracker.update([_shift_hand(pinch, 0.02, 0.0)], ts=1.03)
        self.assertEqual(p_rot["gesture"], "rotate")

        # Brief 2-frame drop within 0.12s preserves active mode cleanly without dropping to idle
        p_drop = tracker.update([], ts=1.08)
        self.assertEqual(p_drop["gesture"], "rotate")
        self.assertEqual(p_drop["rotY"], 0.0)

        # Longer loss past missing_grace_s resets to idle
        p_timeout = tracker.update([], ts=1.20)
        self.assertEqual(p_timeout["gesture"], "idle")

    def test_turntable_precision_and_iloveyou_reset(self) -> None:
        tracker = GestureTracker(hold_frames=3, action_cooldown=0.40, dead_zone=0.001, ema_alpha=1.0)
        hand = _base_hand()

        # Thumb_Up (action_hold = 2 frames) toggles turntable ON, then edge-latches
        tracker.update([hand], ts=1.0, canned_gestures=[("Thumb_Up", 0.90)])
        p_spin = tracker.update([hand], ts=1.03, canned_gestures=[("Thumb_Up", 0.90)])
        self.assertEqual(p_spin["gesture"], "toggle_turntable")
        self.assertTrue(p_spin["turntable"])
        p_latched = tracker.update([hand], ts=1.06, canned_gestures=[("Thumb_Up", 0.90)])
        self.assertEqual(p_latched["gesture"], "idle")

        # Wait past action_cooldown -> Thumb_Down toggles precision ON
        tracker.update([hand], ts=1.60, canned_gestures=[("Thumb_Down", 0.90)])
        p_prec = tracker.update([hand], ts=1.63, canned_gestures=[("Thumb_Down", 0.90)])
        self.assertEqual(p_prec["gesture"], "toggle_precision")
        self.assertTrue(p_prec["precision"])

        # ILoveYou triggers reset (position, rotation, scale) and clears precision/turntable (never reload)
        tracker.update([hand], ts=2.20, canned_gestures=[("ILoveYou", 0.90)])
        p_reset = tracker.update([hand], ts=2.23, canned_gestures=[("ILoveYou", 0.90)])
        self.assertEqual(p_reset["gesture"], "reset")
        self.assertFalse(p_reset["precision"])
        self.assertFalse(p_reset["turntable"])
        self.assertFalse(tracker.precision)
        self.assertFalse(tracker.turntable)

        # Holding ILoveYou stays edge-latched on idle
        p_reset_latched = tracker.update([hand], ts=2.26, canned_gestures=[("ILoveYou", 0.90)])
        self.assertEqual(p_reset_latched["gesture"], "idle")

        # Victory panning over an axis checkbox must keep panning and never toggle the checkbox
        victory_over_x = _shift_hand(_base_hand(), 0.07 - 0.46, 0.15 - 0.35)
        for tip, pip in ((16, 14), (20, 18)):
            victory_over_x[tip] = Landmark(victory_over_x[pip].x, victory_over_x[pip].y + 0.12)
        for i in range(20):
            pkt = tracker.update([victory_over_x], ts=3.0 + i * 0.03, canned_gestures=[("Victory", 0.90)])
            self.assertEqual(pkt["gesture"], "pan")
        self.assertTrue(tracker.axes["X"])
        self.assertEqual(tracker.axes_version, 0)

    def test_index_finger_checkbox_toggle_and_edge_latch(self) -> None:
        tracker = GestureTracker(dead_zone=0.001, ema_alpha=1.0, checkbox_dwell_s=0.38)
        point_box_x = _shift_hand(_base_hand(), 0.07 - 0.46, 0.15 - 0.35)
        for tip, pip in ((12, 10), (16, 14), (20, 18)):
            point_box_x[tip] = Landmark(point_box_x[pip].x, point_box_x[pip].y + 0.12)

        # Hover begins (no toggle yet and no pan bleed)
        p1 = tracker.update([point_box_x], ts=1.0)
        self.assertEqual(p1["gesture"], "idle")
        self.assertTrue(p1["axisX"])
        self.assertEqual(p1["panX"], 0.0)

        p2 = tracker.update([point_box_x], ts=1.20)
        self.assertEqual(p2["gesture"], "idle")
        self.assertTrue(p2["axisX"])

        # Past dwell (0.38s) -> toggles X OFF and increments axesVersion
        p3 = tracker.update([point_box_x], ts=1.45)
        self.assertEqual(p3["gesture"], "toggle_axis")
        self.assertFalse(p3["axisX"])
        self.assertTrue(p3["axisY"])
        self.assertTrue(p3["axisZ"])
        self.assertEqual(p3["axesVersion"], 1)

        # Still inside box -> edge-latched, does not flicker
        p4 = tracker.update([point_box_x], ts=2.00)
        self.assertEqual(p4["gesture"], "idle")
        self.assertFalse(p4["axisX"])
        self.assertEqual(p4["axesVersion"], 1)

        # Exit box then re-enter and dwell -> toggles X back ON
        outside = _base_hand()
        for tip, pip in ((12, 10), (16, 14), (20, 18)):
            outside[tip] = Landmark(outside[pip].x, outside[pip].y + 0.12)
        tracker.update([outside], ts=2.05)
        tracker.update([point_box_x], ts=2.10)
        p5 = tracker.update([point_box_x], ts=2.55)
        self.assertEqual(p5["gesture"], "toggle_axis")
        self.assertTrue(p5["axisX"])
        self.assertEqual(p5["axesVersion"], 2)

    def test_viewer_buttons_pointing_progress_and_mouse_sync(self) -> None:
        tracker = GestureTracker(checkbox_dwell_s=0.38)
        # Unity's first reply reports a mouse-disabled X and the rendered button bounds.
        self.assertFalse(tracker.accept_viewer_reply(b"malformed"))
        self.assertTrue(tracker.accept_viewer_reply(b"SpatialViewer|3|6|0.02|0.03|0.05|0.06|0.055"))
        self.assertFalse(tracker.axes["X"])
        point = _base_hand()
        point[8] = Landmark(.15 + .70 * .10, .10 + .80 * .06)

        def send(ts):
            return tracker.update([point], ts=ts, canned_gestures=[("Pointing_Up", .99)])

        start = send(1)
        self.assertTrue(start["pointing"])
        self.assertEqual((start["pointX"], start["pointY"]), (.10, .06))
        self.assertEqual(start["hoverAxis"], "Y")
        self.assertAlmostEqual(send(1.19)["hoverProgress"], .5)
        self.assertEqual(send(1.4)["gesture"], "toggle_axis")
        # A delayed acknowledgement must not undo the finger selection.
        tracker.accept_viewer_reply(b"SpatialViewer|3|6|0.02|0.03|0.05|0.06|0.055")
        self.assertFalse(send(2)["axisY"])
        self.assertEqual(send(2.5)["axesVersion"], 1)
        self.assertFalse(tracker.update([], ts=3)["pointing"])
        tracker.accept_viewer_reply(b"SpatialViewer|4|5|0.02|0.03|0.05|0.06|0.055")
        self.assertEqual(tracker.axes, {"X": True, "Y": False, "Z": True})

    def test_axis_constraints_single_pair_all_and_none(self) -> None:
        cases = (
            ((True, True, True), True, True, False),
            ((True, False, False), True, False, False),
            ((False, True, False), False, True, False),
            ((False, False, True), False, False, True),
            ((False, True, True), False, True, True),
            ((False, False, False), False, False, False),
        )
        pinch = _base_hand()
        pinch[4] = Landmark(0.46, 0.36)
        shifted = _shift_hand(pinch, 0.05, -0.04)

        for (ax, ay, az), exp_x, exp_y, exp_z in cases:
            tracker = GestureTracker(dead_zone=0.001, ema_alpha=1.0)
            tracker.axes = {"X": ax, "Y": ay, "Z": az}
            tracker.update([pinch], ts=1.0)
            pkt = tracker.update([shifted], ts=1.03)
            self.assertEqual(pkt["gesture"], "rotate")
            if exp_x:
                self.assertNotEqual(pkt["rotX"], 0.0)
            else:
                self.assertEqual(pkt["rotX"], 0.0)
            if exp_y:
                self.assertNotEqual(pkt["rotY"], 0.0)
            else:
                self.assertEqual(pkt["rotY"], 0.0)
            if exp_z:
                self.assertNotEqual(pkt["rotZ"], 0.0)
            else:
                self.assertEqual(pkt["rotZ"], 0.0)

        # When all axes are unchecked, 2-hand twist suppresses rotZ while preserving zoom
        tracker_none = GestureTracker(dead_zone=0.001, ema_alpha=1.0)
        tracker_none.axes = {"X": False, "Y": False, "Z": False}
        left = _shift_hand(_base_hand(), -0.20, 0.0)
        right = _shift_hand(_base_hand(), 0.20, 0.0)
        tracker_none.update([left, right], ts=1.0)
        p_2h = tracker_none.update(
            [_shift_hand(_base_hand(), -0.25, -0.05), _shift_hand(_base_hand(), 0.25, 0.05)],
            ts=1.03,
        )
        self.assertEqual(p_2h["gesture"], "zoom")
        self.assertGreater(p_2h["zoomDelta"], 0.0)
        self.assertEqual(p_2h["rotZ"], 0.0)

    def test_active_pinch_drag_over_checkbox_does_not_toggle(self) -> None:
        tracker = GestureTracker(dead_zone=0.001, ema_alpha=1.0, checkbox_dwell_s=0.38)
        pinch = _base_hand()
        pinch[4] = Landmark(0.46, 0.36)
        tracker.update([pinch], ts=1.0)

        # Drag active pinch directly over the X checkbox for 0.6s
        pinch_over_x = _shift_hand(pinch, 0.07 - 0.46, 0.15 - 0.35)
        for i in range(1, 20):
            pkt = tracker.update([pinch_over_x], ts=1.0 + i * 0.03)
            self.assertEqual(pkt["gesture"], "rotate")
        self.assertTrue(tracker.axes["X"])
        self.assertEqual(tracker.axes_version, 0)

    def test_precision_mode_reduces_rotation_speed_to_quarter(self) -> None:
        pinch = _base_hand()
        pinch[4] = Landmark(0.46, 0.36)
        shifted = _shift_hand(pinch, 0.08, 0.0)

        t_normal = GestureTracker(dead_zone=0.001, ema_alpha=1.0)
        t_normal.update([pinch], ts=1.0)
        p_normal = t_normal.update([shifted], ts=1.03)

        t_slow = GestureTracker(dead_zone=0.001, ema_alpha=1.0)
        t_slow.precision = True
        t_slow.update([pinch], ts=1.0)
        p_slow = t_slow.update([shifted], ts=1.03)

        self.assertGreater(p_normal["rotY"], 0.0)
        self.assertAlmostEqual(p_slow["rotY"], p_normal["rotY"] * 0.25, places=3)


if __name__ == "__main__":
    unittest.main()
