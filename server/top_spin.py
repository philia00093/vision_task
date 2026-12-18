#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""顶部零件（top）上的红点计圈 —— 电脑端算，树莓派暂时不接。

现场口径
--------
· top 零件顶面偏一点有个**红点**；零件绕自己的轴转，红点就画圆。
· 目标：**转满 2 圈**（拧到位）。`done` 为 True 就算到位。

为什么不用"两个零件都检测"来推
------------------------------
转动时 top 的检测框几乎不动（它是个圆盘），框中心就是转轴，够用；
只要红点的角度在变，就能积分出圈数。

做法（和树莓派上那套红点计转同源）
----------------------------------
1. 在 top 的检测框里找红色像素（HSV 两段色相），取最大连通块的质心；
2. 转轴 = 检测框中心的慢速滑动平均（框抖 ±几像素不影响角度）；
3. 质心相对转轴的角度逐帧**解缠**累加（单帧跳变 > jump_deg 视为认错点，不计）；
4. 红点离轴太近（< min_radius）时角度全是噪声，跳过这一帧的角度但保留状态；
5. 累计角 / 360° = 圈数；`turns` 带符号（顺时针为正），`turns_abs` 不看方向。

丢帧/遮挡：找不到红点就停在那里，下次接上继续累加（断开超过一段时间
`gap_seconds`，上一帧角度作废，避免把遮挡期间转过的角度瞎算进去）。
"""

from __future__ import annotations

import math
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

        self.center = None            # 转轴（图像坐标，滑动平均）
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
        return self.total_rad / (2.0 * math.pi)

    @property
    def turns_abs(self) -> float:
        return (self.total_rad + self.loose_rad) / (2.0 * math.pi)

    @property
    def done(self) -> bool:
        return self.turns >= self.target_turns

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
        self.total_rad = 0.0
        self.loose_rad = 0.0
        self.last_angle = None
        self.last_time = None
        self.hits = self.lost = 0
        self.seen = False
        self.dot = None

    # ------------------------------------------------------------ 每帧
    def update(self, image, box, now: float | None = None) -> dict:
        """喂一帧 top 的检测框（图像坐标），返回 status()。"""
        now = time.time() if now is None else float(now)
        if image is None or box is None:
            self.lost += 1
            self.seen = False
            return self.status()
        x1, y1, x2, y2 = (float(v) for v in box)
        width, height = x2 - x1, y2 - y1
        if width < 12 or height < 12:
            self.lost += 1
            self.seen = False
            return self.status()

        # 转轴：检测框中心的慢速滑动平均（框抖 ±几像素不影响角度）
        cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        if self.center is None:
            self.center = (cx, cy)
        else:
            k = self.center_follow
            self.center = (self.center[0] + (cx - self.center[0]) * k,
                           self.center[1] + (cy - self.center[1]) * k)

        # 红点：只在框内中心 60% 半径范围找红，避免把旁边别的东西算进来
        pad = 0.08
        X1 = max(0, int(round(x1 - width * pad)))
        Y1 = max(0, int(round(y1 - height * pad)))
        X2 = min(image.shape[1], int(round(x2 + width * pad)))
        Y2 = min(image.shape[0], int(round(y2 + height * pad)))
        crop = image[Y1:Y2, X1:X2]
        if crop.size == 0:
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
        if self.last_angle is not None and self.last_time is not None:
            delta = angle - self.last_angle
            delta = (delta + math.pi) % (2.0 * math.pi) - math.pi   # 解缠到 (-π, π]
            dt = now - self.last_time
            if (0.0 < dt <= self.gap_seconds) and abs(delta) <= self.jump_rad:
                if delta * self.dir_sign >= 0:
                    self.total_rad += abs(delta)
                else:
                    self.loose_rad += abs(delta)
        self.last_angle = angle
        self.last_time = now
        return self.status()
