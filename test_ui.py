"""无摄像头、无桌面环境下验证工位界面和触摸坐标。"""

import unittest
from types import SimpleNamespace

import numpy as np

from edge import hud, launcher, run_local
from edge.framebuffer import WindowScreen
from edge.screw import ScrewTurns
from edge.defects import AreaChecker
import cv2


class Interface(unittest.TestCase):
    sizes = ((800, 480), (1024, 600), (1280, 720))

    def test_touch_targets(self):
        for w, h in self.sizes:
            layout = hud.layout(w, h)
            mask = np.zeros((h, w), np.uint8)
            for key, (x, y, b, d) in layout.items():
                if not key.startswith(("top_", "button_")):
                    continue
                self.assertLessEqual(x + b, w)
                self.assertLessEqual(y + d, h)
                self.assertFalse(mask[y : y + d, x : x + b].any())
                mask[y : y + d, x : x + b] = 1
                self.assertEqual(hud.hit_test(layout, x + b // 2, y + d // 2), key)
            self.assertIsNone(hud.hit_test(layout, 200, 150))

    def test_screens(self):
        for w, h in self.sizes:
            canvas, choices, exit_rect = launcher.build_page(w, h)
            self.assertEqual(set(choices), {"server", "edge"})
            screen = SimpleNamespace(show=lambda page: self.assertEqual(page.shape, canvas.shape))
            for mode in choices:
                launcher._show_starting(screen, w, h, mode)
            self.assertLess(exit_rect[1] + exit_rect[3], choices["server"][1])
            x, y, b, d = hud.layout(w, h)["video"]
            for state, verdict in [("idle", "待判定"), ("running", "合格"), ("ng", "不合格")]:
                canvas[:] = hud.BG
                canvas[y : y + d, x : x + b] = 37
                data = dict(
                    rows=[
                        ("判定", verdict),
                        ("完整性", "已锁定·不合格 -16.2%"),
                        ("步骤", "step_2"),
                    ],
                    top_mode="server",
                    top_turns=1.25,
                    rod_turns=4.5,
                    btn_state=state,
                )
                hud.draw(canvas, data)
                self.assertTrue((canvas[y : y + d, x : x + b] == 37).all())
            run_local._draw_local_hud(
                canvas, dict(turns=1.7, target=2, seen=True, fps=30, cost_ms=0.8)
            )
            self.assertTrue((canvas[y : y + d, x : x + b] == 37).all())
            self.assertTrue(run_local._hit_back(w - 60, 20, w, h))

    def test_click(self):
        screen = WindowScreen.__new__(WindowScreen)
        screen._events = []
        screen._on_mouse(cv2.EVENT_LBUTTONDOWN, 600, 560, 0, None)
        x, y, pressed = screen.poll()[0]
        self.assertTrue(pressed)
        self.assertEqual(hud.hit_test(hud.layout(1024, 600), x, y), "button_finish")
        self.assertEqual(screen.poll(), [])

    def test_actions(self):
        check = AreaChecker("compass", window=1)
        screw = ScrewTurns()

        def action(lock=None):
            return hud.guidance(check, lock, screw, True, ("front", 0), True, None)[0]

        self.assertEqual(action(), "reset")
        check.set_ref(100)
        check.push(100)
        self.assertEqual(action(), "qc")
        lock = (True, 0)
        self.assertEqual(action(lock), "start")
        screw.start()
        screw.set_marker_angle(1620)
        self.assertEqual(action(lock), "finish")
        screw.finish()
        self.assertEqual(action(lock), "judge")
