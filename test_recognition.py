import time
import unittest
from collections import deque

import numpy as np

from edge.app import commit_stage
from edge.detection import RemoteRunner, YoloRunner
from edge.stage_parts import PartCounter, check_tray, stage_number
from server.model import stage_id
from protocol import encode_result_frame, parse_result_frame

TRAY = (100, 0, 100, 100)
ZONE = (0, 0, 90, 90)
PARTS = ("base", "support", "compass", "top")


def part(name, tray=False, predicted=False):
    x = 120 if tray else 20
    return dict(name=name, box=(x, 20, x + 10, 30), conf=.95, predicted=predicted)


class Recognition(unittest.TestCase):
    def test_vote(self):
        h = deque([(1, dict(label="step3"))])
        self.assertIsNone(commit_stage(h, 1, 1))
        h.append((1.5, dict(label="step1")))
        self.assertIsNone(commit_stage(h, 1, 1.5))
        h.append((1.9, dict(label="step1")))
        self.assertEqual(commit_stage(h, 1, 1.9)["label"], "step1")
        self.assertIsNone(commit_stage(h, 1, 3))

    def test_slow_model(self):
        item = dict(label="step1", method="model")
        h = deque([(1, item)])
        self.assertIsNone(commit_stage(h, 1, 2.2))
        h.append((2.5, item))
        self.assertEqual(commit_stage(h, 1, 2.5)["label"], "step1")
        self.assertIsNone(commit_stage(h, 1, 6))

    def test_labels(self):
        self.assertEqual(stage_id(0, {0: "complete"}), 4)
        self.assertEqual(stage_id(3, {3: "step_1"}), 1)
        for label in ("complete", "step_3", "step3"):
            self.assertEqual(stage_number(dict(label=label)), 3)
        self.assertEqual(stage_number(None), -1)

    def test_tray(self):
        for name, expected in zip(PARTS, ("unknown", "step0", "step1", "step2")):
            self.assertEqual(check_tray("complete", [part(name, True)], {}, TRAY), expected)
        self.assertEqual(check_tray("step2", [part("compass", True)], {}, TRAY), "step1")
        self.assertEqual(check_tray("step2", [part("compass", True, True)], {}, TRAY), "step2")

    def test_sequence(self):
        counter = PartCounter(PARTS, memory=1)
        def run(t, boxes):
            return counter.update(boxes, {}, ZONE, TRAY, now=t)[0]
        self.assertEqual(run(0, [part(n, True) for n in PARTS]), "unknown")
        self.assertEqual(run(2, []), "unknown")
        self.assertEqual(run(3, [part("base"), part("top", True)]), "step1")
        self.assertEqual(run(4, [part("base"), part("compass", predicted=True)]), "step1")
        self.assertEqual(run(5, [part("base"), part("compass"), part("top", True)]), "step2")
        self.assertEqual(run(7, [part("base"), part("compass")]), "step3")
        counter.reset()
        self.assertEqual(run(9, [part("base")]), "step0")

    def test_remote_expiry(self):
        r = RemoteRunner("http://localhost")
        r.result = dict(hand=dict(cls=3), hand_box=(1, 2, 3, 4))
        r._boxes_time = time.time()
        self.assertEqual(r.hand["cls"], 3)
        r._boxes_time -= 10
        self.assertIsNone(r.hand)
        self.assertIsNone(r.hand_box)

    def test_wire(self):
        hand = dict(cls=3, conf=.91, box=(1, 2, 3, 4))
        old = encode_result_frame(1, hand=hand)
        self.assertNotIn("sample_id", parse_result_frame(old)["hand"])
        hand["sample_id"] = 0x123456
        for seq in (2, 3):
            frame = encode_result_frame(seq, hand=hand)
            self.assertEqual(len(frame), len(old))
            self.assertEqual(parse_result_frame(frame)["hand"]["sample_id"], 0x123456)

    def test_onnx(self):
        r = YoloRunner.__new__(YoloRunner)
        r.names, r.conf, r.iou = PARTS, .3, .5
        pred = np.array([[10, 10, 8, 8, .9, 0, 0, 0],
                         [10, 10, 8, 8, .8, 0, 0, 0],
                         [10, 10, 8, 8, 0, 0, .7, 0]])
        for rows in (pred, pred.T):
            self.assertEqual([b[4] for b in r._decode(rows[None], 0, 0, 1)], [0, 2])
        one = np.array([[[4, 6, 8, 10, .9, 3]]])
        self.assertEqual(r._decode(one, 2, 2, 2)[0][:5], (1, 2, 3, 4, 3))
