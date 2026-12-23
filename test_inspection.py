"""纯 CPU 合成轨迹、测量和工位边界测试。"""
import math
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from edge.defects import AreaChecker, compass_side, inspect_tray
from edge.rod_dot import RodDot
from edge.screw import NG, OK, ScrewTurns
from edge.top_spin_edge import EdgeTopSpin
from rotation import TopPlacement, in_zone
from server.top_spin import TopSpin


BOX = (20, 20, 140, 140)


def image(angle):
    frame = np.zeros((160, 160, 3), np.uint8)
    if angle is not None:
        a = math.radians(angle)
        pt = (80 + round(35 * math.cos(a)), 80 + round(35 * math.sin(a)))
        cv2.circle(frame, pt, 6, (0, 0, 255), -1)
    return frame


def counters(direction="cw"):
    return (RodDot(center_xy=(80, 80), direction=direction),
            EdgeTopSpin(direction=direction), TopSpin(direction=direction))


def play(counter, angles):
    for i, angle in enumerate(angles):
        now = 100 + i * 0.1
        if isinstance(counter, RodDot):
            counter.update(image(angle), now=now)
        else:
            counter.update(image(angle), BOX, now=now)


class Turns(unittest.TestCase):
    def test_oscillation(self):
        for counter in counters():
            play(counter, [0] + [30, 0] * 25)
            self.assertAlmostEqual(counter.turns, 0, places=5)

    def test_tighten_and_reverse(self):
        for direction, sign in (("cw", 1), ("ccw", -1)):
            for counter in counters(direction):
                path = list(range(0, 721, 15))
                play(counter, [sign*a for a in path])
                self.assertAlmostEqual(counter.turns, 2, delta=.01)
                if hasattr(counter, "done"):
                    self.assertTrue(counter.done)
                counter.reset()
                play(counter, [sign*a for a in path + list(range(705, 539, -15))])
                self.assertAlmostEqual(counter.turns, 1.5, delta=.01)
                if hasattr(counter, "done"):
                    self.assertFalse(counter.done)

    def test_gaps_and_reset(self):
        for counter in counters():
            play(counter, [0, None, 90, 240])
            self.assertEqual(counter.turns, 0)
            counter.reset()
            self.assertIsNone(counter.last_angle)
            self.assertIsNone(counter.last_time)
            self.assertIsNone(counter.dot)
            if isinstance(counter, RodDot):
                self.assertIsNone(counter.phi)
                self.assertEqual(counter.omega, 0)
            else:
                self.assertIsNone(counter.center)

    def test_server_out_of_order_and_reset(self):
        counter = TopSpin()
        zone = (0, 0, 160, 160)
        disk = [("compass", BOX)]
        top = [("top", BOX)]
        counter.update_frame(image(0), disk, zone, 7, 0)
        counter.update_frame(image(0), disk, zone, 8, 0)
        counter.update_frame(image(0), top, zone, 10, 0)
        counter.update_frame(image(20), top, zone, 9, 0)
        self.assertEqual(counter.hits, 1)
        counter.reset()
        counter.update_frame(image(30), top, zone, 11, 0)
        self.assertIsNone(counter.last_seq)
        counter.update_frame(image(30), top, zone, 1, 1)
        self.assertEqual(counter.hits, 0)
        self.assertEqual(counter.turns, 0)

    def test_top_placement(self):
        placement = TopPlacement()
        zone = (0, 0, 200, 200)
        top = [("top", BOX)]
        self.assertIsNone(placement.select(top, zone))
        for _ in range(2):
            placement.select([("compass", BOX)], zone)
        self.assertIsNone(placement.select([("top", (155, 155, 185, 185))], zone))
        self.assertEqual(placement.select(top, zone), BOX)
        placement.reset()
        self.assertIsNone(placement.select(top, zone))

    def test_hand_regrip(self):
        screw = ScrewTurns(min_turns=4.5)
        screw.start()
        for angle in [0] + [60, 0]*14:
            a = math.radians(angle)
            screw.update_hand([(0, 0)]*9 + [(40*math.cos(a), 40*math.sin(a))])
        screw.finish()
        self.assertEqual((screw.turns, screw.state), (0, NG))

    def test_rod_threshold(self):
        rod = RodDot(center_xy=(80, 80))
        play(rod, range(0, 1621, 15))
        screw = ScrewTurns(min_turns=4.5)
        screw.start()
        screw.set_marker_angle(rod.total_deg)
        screw.finish()
        screw.set_marker_angle(0)
        self.assertEqual(screw.state, OK)
        self.assertAlmostEqual(screw.turns, 4.5, places=5)

    def test_zone(self):
        self.assertTrue(in_zone(BOX, (0, 0, 100, 100)))
        self.assertFalse(in_zone(BOX, (100, 0, 100, 100)))
        self.assertFalse(in_zone(BOX, None))

    def test_standalone(self):
        spin = EdgeTopSpin()
        for i, a in enumerate(range(0, 721, 15)):
            spin.update_auto(image(a), roi=(10, 10, 150, 150), now=100+i*.1)
        self.assertAlmostEqual(spin.turns, 2, delta=.02)


class Inspection(unittest.TestCase):
    def test_no_implicit_standard(self):
        check = AreaChecker("compass")
        for _ in range(40):
            check.push(80)
        self.assertFalse(check.calibrated)
        self.assertIsNone(check.ok)

    def test_first_bad_and_replacement(self):
        check = AreaChecker("compass", ref=100, window=15)
        for _ in range(14):
            self.assertIsNone(check.push(80)[2])
        self.assertIs(check.push(80)[2], False)
        for _ in range(15):
            check.push(100)
        self.assertIs(check.ok, True)
        self.assertIsNone(check.push(50)[2])
        for _ in range(49):
            check.push(50)
        self.assertIs(check.ok, False)
        self.assertEqual(check.area, 50)
        check.interrupt()
        self.assertIsNone(check.ok)

    def test_profile_and_crop(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "standard.json"
            check = AreaChecker("compass", profile=path, calib=3)
            check.reset_calibration()
            frame = image(None)
            cv2.circle(frame, (80, 80), 36, (215, 215, 215), -1)
            target = dict(name="compass", box=(224, 194, 296, 266))

            def inspect(hands=()):
                return inspect_tray(check, frame, [target], (200, 160, 130, 130),
                                    (180, 150), hands)

            for _ in range(3):
                self.assertEqual(inspect()["center"], (80, 80))
            self.assertTrue(path.is_file())
            self.assertIsNone(check.ok)
            ref = check.ref
            check = AreaChecker("compass", profile=path, window=2)
            self.assertEqual(check.ref, ref)
            inspect()
            inspect()
            self.assertTrue(check.ok)
            inspect([target])
            self.assertIsNone(check.ok)
            check.reset_product()
            self.assertEqual(check.ref, ref)
            self.assertIsNotNone(check.thr)
            check.reset_calibration()
            self.assertIsNone(check.thr)
            self.assertIsNone(check.center)
            self.assertIsNone(check.ref)

    def test_blank_side(self):
        self.assertIsNone(compass_side(image(None), BOX)[0])


class StationFlow(unittest.TestCase):
    def test_buttons_and_measurements(self):
        self.run_flow("ort")

    def test_cloud_buttons(self):
        self.run_flow("http")

    def run_flow(self, backend):
        import contextlib
        import io
        import sys
        from unittest.mock import Mock, patch
        from edge import app

        buttons = app.hud.layout(1024, 600)
        actions = {0: "reset", 6: "qc", 8: "start", 63: "finish",
                   68: "judge", 98: "judge", 99: "reset_all", 100: "judge"}
        tracker = Mock(enabled=True, last_seq=0, last_cost_ms=0, hand_box=None)
        tracker.runner.remote = None
        tracker.names = dict(enumerate(["base", "support", "compass", "top"]))
        touch = Mock()
        cap = Mock()
        cap.get.return_value = 320
        index = -1

        def read():
            nonlocal index
            index += 1
            if index > 100:
                return False, None
            frame = np.full((160, 320, 3), 50, np.uint8)
            items = [("base", BOX)]
            if index < 64:
                items.append(("compass", (204, 44, 276, 116)))
                cv2.circle(frame, (240, 80), 36, (215, 215, 215), -1)
            else:
                items.append(("compass", BOX))
                cv2.circle(frame, (80, 80), 40, (215, 215, 215), -1)
            if index < 2:
                items.append(("support", (170, 10, 190, 30)))
            else:
                items.append(("support", BOX))
            if index < 70:
                items.append(("top", (270, 10, 290, 30)))
            else:
                items.append(("top", BOX))
            if 8 <= index <= 62 or index >= 70:
                a = (index - (8 if index < 70 else 70)) * 30
                marker = image(a)
                frame[:, :160][marker[:, :, 2] > 0] = (0, 0, 255)
            tracker.observations = [dict(name=n, box=b, conf=.95, trail=None) for n, b in items]
            tracker.tick.return_value = tracker.observations
            touch.poll.return_value = []
            if index in actions:
                x, y, w, h = buttons["button_"+actions[index]]
                touch.poll.return_value = [(x+w//2, y+h//2, True)]
            return True, frame

        cap.read.side_effect = read
        log = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            src = Path(tmp) / "mock.avi"
            src.touch()
            argv = ["edge", "--source", str(src), "--no-window", "--no-capture",
                    "--warmup", "0", "--layout", "none", "--loop-fps", "0",
                    "--stage-dir", tmp, "--yolo-interval", "1", "--part-calib", "3",
                    "--part-window", "3", "--rod-xy", "80", "80", "--infer-backend", backend, "--no-hand",
                    "--stage-period", "0.1", "--save-dir", tmp, "--no-sync-display",
                    "--zones", "0,0,160,160;160,0,320,160", "--detect-width", "0",
                    "--part-profile", str(Path(tmp)/"ref.json")]
            stack.enter_context(patch.object(sys, "argv", argv))
            stack.enter_context(patch.object(cv2, "VideoCapture", return_value=cap))
            stack.enter_context(patch.object(app, "PartTracker", return_value=tracker))
            stack.enter_context(patch.object(app, "TouchReader", return_value=touch))
            stack.enter_context(patch("threading.Thread.start"))
            for key in ("time", "monotonic"):
                stack.enter_context(patch("time."+key, side_effect=lambda: 100+index*.11))
            stack.enter_context(contextlib.redirect_stdout(log))
            stack.enter_context(contextlib.redirect_stderr(log))
            app.main()
        output = log.getvalue()
        self.assertNotIn("Traceback", output, output[-1200:])
        results = [line for line in output.splitlines() if line.startswith("[判定]")]
        self.assertEqual(len(results), 3, output[-1800:])
        self.assertIn("顶盖圈数不足", results[0])
        if backend == "ort":
            self.assertIn("[判定] 合格", results[1], output[-1800:])
        else:
            # 云端轮询线程未启动时，触摸仍能锁定质检、结算支撑杆，但不能误报合格。
            self.assertIn("顶盖圈数不足", results[1])
            self.assertNotIn("支撑杆", results[1])
            self.assertNotIn("质检", results[1])
        self.assertIn("实测圈数未确认", results[2])
