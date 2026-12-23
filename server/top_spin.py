#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""装配区顶盖计圈。使用固定轴心，反转扣除，检测中断后重新取角度。"""

from __future__ import annotations

import math
from rotation import TopPlacement, net_turns, sample, stable_axis
import time
from collections import deque

import cv2
import numpy as np

RED_RANGES = (((0, 70, 45), (14, 255, 255)),
              ((160, 70, 45), (179, 255, 255)))


def red_mask(image: np.ndarray) -> np.ndarray:
    """红色像素掩膜（HSV 两段色相，S/V 有下限，抗光照）。"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(RED_RANGES[0][0]), np.array(RED_RANGES[0][1]))
    mask |= cv2.inRange(hsv, np.array(RED_RANGES[1][0]), np.array(RED_RANGES[1][1]))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return mask


class TopSpin:
    """top 零件红点计圈。线程安全：update 只在推理线程调，status 随便读。"""

    def __init__(self, target_turns: float = 2.0, direction: str = "cw",
                 min_radius: float = 3.0, jump_deg: float = 100.0,
                 gap_seconds: float = 0.6, center_follow: float = 0.12,
                 min_red_area: int = 4):
        self.target_turns = float(target_turns)
        self.dir_sign = -1.0 if str(direction).lower().startswith("cc") else 1.0
        self.min_radius = float(min_radius)
        self.jump_rad = math.radians(abs(float(jump_deg)))
        self.gap_seconds = float(gap_seconds)
        self.center_follow = float(center_follow)
        self.min_red_area = int(min_red_area)

        self.center = None
        self.placement = TopPlacement()
        self.epoch = 0
        self.last_seq = None
        self.dot = None               # 最近一次红点位置（图像坐标）
        self.radius = 0.0
        self.last_angle = None
        self.last_time = None
        self.total_rad = 0.0          # 按 direction 累计（带方向）
        self.loose_rad = 0.0          # 反方向累计（调试用）
        self.hits = 0
        self.lost = 0
        self.seen = False
        self.updated = 0.0            # 上次成功更新时间戳

    # ------------------------------------------------------------ 读数
    @property
    def turns(self) -> float:
        return net_turns(self)

    @property
    def turns_abs(self) -> float:
        return (self.total_rad + self.loose_rad) / (2.0 * math.pi)

    @property
    def done(self) -> bool:
        return self.turns + 1e-9 >= self.target_turns

    def status(self) -> dict:
        return {"turns": round(self.turns, 3),
                "turns_abs": round(self.turns_abs, 3),
                "target": self.target_turns,
                "done": bool(self.done),
                "seen": bool(self.seen),
                "dot": ([round(float(self.dot[0]), 1), round(float(self.dot[1]), 1)]
                        if self.dot else None),
                "center": ([round(float(self.center[0]), 1),
                            round(float(self.center[1]), 1)] if self.center else None),
                "radius": round(float(self.radius), 1),
                "hits": self.hits, "lost": self.lost,
                "age": (round(time.time() - self.updated, 2)
                        if self.updated else None)}

    def reset(self) -> None:
        self.placement.reset()
        self.epoch += 1
        self.last_seq = None
        self.center = None
        self.updated = self.last_run = self.radius = self.cost_ms = 0.0
        self.total_rad = 0.0
        self.loose_rad = 0.0
        self.last_angle = None
        self.last_time = None
        self.hits = self.lost = 0
        self.seen = False
        self.dot = None

    # ------------------------------------------------------------ 每帧
    def update_frame(self, image, parts, zone, seq, epoch):
        # 推理工作线程可能乱序完成，复位之前的在途请求也可能晚到。
        if epoch != self.epoch:
            return self.status()
        if self.last_seq is not None and not 0 < (seq-self.last_seq) % (1 << 32) < (1 << 31):
            return self.status()
        self.last_seq = seq
        return self.update(image, self.placement.select(parts, zone))

    def update(self, image, box, now: float | None = None) -> dict:
        """喂一帧 top 的检测框（图像坐标），返回 status()。"""
        now = time.time() if now is None else float(now)
        if image is None or box is None:
            self.last_angle = self.last_time = None
            self.lost += 1
            self.seen = False
            return self.status()
        x1, y1, x2, y2 = (float(v) for v in box)
        width, height = x2 - x1, y2 - y1
        if width < 12 or height < 12:
            self.last_angle = self.last_time = None
            self.lost += 1
            self.seen = False
            return self.status()

        if not stable_axis(self, box):
            return self.status()

        # 红点：只在框内中心 60% 半径范围找红，避免把旁边别的东西算进来
        pad = 0.08
        X1 = max(0, int(round(x1 - width * pad)))
        Y1 = max(0, int(round(y1 - height * pad)))
        X2 = min(image.shape[1], int(round(x2 + width * pad)))
        Y2 = min(image.shape[0], int(round(y2 + height * pad)))
        crop = image[Y1:Y2, X1:X2]
        if crop.size == 0:
            self.last_angle = self.last_time = None
            self.lost += 1
            self.seen = False
            return self.status()

        mask = red_mask(crop)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dot = None
        if contours:
            # 找离转轴最近的红色连通块（红点就在轴上不远处，别的红东西离得远）
            best_dist, best_moment = 1e18, None
            for contour in contours:
                if cv2.contourArea(contour) < self.min_red_area:
                    continue
                moments = cv2.moments(contour)
                if moments["m00"] <= 0:
                    continue
                dx = moments["m10"] / moments["m00"] + X1 - self.center[0]
                dy = moments["m01"] / moments["m00"] + Y1 - self.center[1]
                dist = dx * dx + dy * dy
                if dist < best_dist:
                    best_dist, best_moment = dist, moments
            if best_moment is not None and best_moment["m00"] > 0:
                dot = (best_moment["m10"] / best_moment["m00"] + X1,
                       best_moment["m01"] / best_moment["m00"] + Y1)

        if dot is None:
            self.last_angle = self.last_time = None
            self.lost += 1
            self.seen = False
            self.last_angle = None            # 断开后重新起算，别把遮挡期间的角度瞎算
            return self.status()

        self.seen = True
        self.hits += 1
        self.dot = dot
        self.updated = now
        dx = dot[0] - self.center[0]
        dy = dot[1] - self.center[1]
        self.radius = math.hypot(dx, dy)
        if self.radius < self.min_radius:     # 离轴太近，角度是噪声
            self.last_angle = None
            self.last_time = now
            return self.status()

        angle = math.atan2(dy, dx)            # 图像坐标 y 向下：顺时针 = 角度增大
        sample(self, angle, now)
        return self.status()
