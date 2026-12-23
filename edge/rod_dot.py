#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""固定标定轴心的偏心红点跟踪。只累计连续有效观测之间的有向角差。"""
from __future__ import annotations

import math
from rotation import net_turns, sample
import time
from collections import deque

import cv2
import numpy as np

# 阈值放宽一点：小点在转动时会拖影、变暗，S/V 卡太死会一帧都检不到
RED_RANGES = (((0, 70, 45), (14, 255, 255)),
              ((160, 70, 45), (179, 255, 255)))


def red_mask(image: np.ndarray) -> np.ndarray:
    """红色像素掩膜（两种色相区间合起来，抗光照用 S/V 下限）。"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(RED_RANGES[0][0]), np.array(RED_RANGES[0][1]))
    mask |= cv2.inRange(hsv, np.array(RED_RANGES[1][0]), np.array(RED_RANGES[1][1]))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return mask


def circumcenter(p1, p2, p3):
    """三点外接圆圆心；三点共线/太近时返回 None。"""
    ax, ay = float(p1[0]), float(p1[1])
    bx, by = float(p2[0]), float(p2[1])
    cx, cy = float(p3[0]), float(p3[1])
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-6:
        return None
    a2 = ax * ax + ay * ay
    b2 = bx * bx + by * by
    c2 = cx * cx + cy * cy
    ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
    uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
    return (ux, uy)


class RodDot:
    """红点偏心旋转计数。"""

    def __init__(self, min_radius: float = 3.0, max_radius: float = 40.0,
                 jump_deg: float = 120.0, fit_points: int = 40,
                 gate_px: float = 80.0, max_speed_rev: float = 4.0,
                 direction: str = "cw", deadband_deg: float = 2.0,
                 smooth: float = 0.35, log_path: str = "", center_xy=(356.0, 346.0),
                 pll_k: float = 0.2, pll_b: float = 0.05, wmin_dps: float = 25.0):
        self.min_radius = float(min_radius)
        self.max_radius = float(max_radius)
        self.jump_rad = math.radians(abs(float(jump_deg)))
        # 拧紧方向：cw = 画面里顺时针（图像坐标 y 向下，顺时针 = 角度增大）
        self.dir_sign = -1 if str(direction).lower().startswith("cc") else 1
        self.deadband = math.radians(abs(float(deadband_deg)))
        self.smooth = min(1.0, max(0.05, float(smooth)))      # 红点坐标平滑，压住抖
        # 保留旧构造参数兼容已有调用，净角度只来自实测点。
        self.pll_k = float(pll_k)
        self.pll_b = float(pll_b)
        self.wmin = math.radians(abs(float(wmin_dps)))
        self.phi = None                 # 锁相角
        self.omega = 0.0                # 角速度 rad/s
        self.log_path = str(log_path or "")
        self._log_file = None
        # 圆心**固定**（现场标定值）：不再拟合、不再从检测框推、不再自动改
        self.center = (float(center_xy[0]), float(center_xy[1]))
        self.max_speed = abs(float(max_speed_rev)) * 2.0 * math.pi   # rad/s 上限
        self.gate_px = float(gate_px)
        self.points: deque = deque(maxlen=max(8, int(fit_points)))
        # 整段轨迹（本次会话）：轴心一旦拟合得更准，就用新轴心重算总量，
        # 前面用错轴心累计的那一段会自动纠正过来
        self.track = deque(maxlen=6000)
        self.dot = None                 # 上一帧红点（全画面坐标）
        self.last_angle = None
        self.last_time = None
        self.speed = 0.0                # 最近一次的角度速度（deg/s），调试用
        self.angle_deg = 0.0            # 当前角（相对轴心）
        self.total_rad = 0.0            # 拧紧方向的累计角（只增不减）
        self.loose_rad = 0.0            # 结算时扣除反向转角
        self.lost = 0                   # 连续找不到的帧数
        self.hits = 0
        self.skipped = 0                # 因跳变被丢掉的帧数


    # ------------------------------------------------------------ 内部
    def reset(self) -> None:
        self.phi = None
        self.omega = self.angle_deg = 0.0
        self.skipped = 0
        self.points.clear()
        self.track.clear()
        self.dot = None
        self.total_rad = 0.0
        self.loose_rad = 0.0
        self.last_angle = None
        self.last_time = None
        self.speed = 0.0
        self.lost = 0
        self.hits = 0

    @staticmethod
    def _blobs(mask: np.ndarray, min_r: float, max_r: float):
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
        out = []
        for index in range(1, count):
            area = float(stats[index, cv2.CC_STAT_AREA])
            radius = math.sqrt(area / math.pi)
            if min_r <= radius <= max_r:
                out.append((radius, float(centroids[index][0]), float(centroids[index][1])))
        out.sort(key=lambda item: -item[0])
        return out

    # ------------------------------------------------------------ 对外
    def pause(self):
        self.last_time = self.last_angle = self.dot = self.phi = None
        self.speed = self.omega = 0.0
        self.lost += 1
        return {"ok": False, "turns": self.turns, "total_deg": self.total_deg}

    def update(self, image, roi=None, now=None):
        if image is None or not image.size:
            return self.pause()
        now = time.monotonic() if now is None else now
        cx, cy = self.center
        x, y, w, h = map(int, roi or (0, 0, image.shape[1], image.shape[0]))
        x0, y0 = max(0, x), max(0, y)
        if x+w <= x0 or y+h <= y0:
            return self.pause()
        crop = image[y0:y+h, x0:x+w]
        if not crop.size:
            return self.pause()
        blobs = self._blobs(red_mask(crop), self.min_radius, self.max_radius)
        candidates = [(r, (x0+u, y0+v)) for r, u, v in blobs
                      if 3 <= math.hypot(x0+u-cx, y0+v-cy) <= self.gate_px]
        if not candidates:
            return self.pause()
        if self.dot is None and len(candidates) > 1:
            return self.pause()
        radius, dot = min(candidates, key=lambda pair: math.dist(pair[1], self.dot or self.center))
        if self.dot and abs(math.dist(dot, self.center)-math.dist(self.dot, self.center)) > max(
                4, math.dist(self.dot, self.center)*0.35):
            return self.pause()
        angle = math.atan2(dot[1]-cy, dot[0]-cx)
        self.gap_seconds = 0.6
        if self.last_time is not None:
            dt = now-self.last_time
            delta = (angle-self.last_angle+math.pi) % math.tau-math.pi
            if not 0 < dt <= self.gap_seconds or abs(delta) > min(self.jump_rad, self.max_speed*dt+0.1):
                self.skipped += 1
                self.pause()
            else:
                self.speed = math.degrees(delta*self.dir_sign/dt)
        sample(self, angle, now)
        self.angle_deg = math.degrees(angle)
        self.dot = dot
        self.hits += 1
        self.lost = 0
        self._write_log(now, dot, radius)
        return {"ok": True, "dot": dot, "center": self.center, "angle_deg": self.angle_deg,
                "total_deg": self.total_deg, "turns": self.turns, "radius": radius}

    def _write_log(self, now: float, raw_dot, radius: float) -> None:
        """把每帧的原始点/平滑点/轴心写进 jsonl，事后用来拟合真实圆心。"""
        if not self.log_path:
            return
        try:
            if self._log_file is None:
                self._log_file = open(self.log_path, "a", buffering=1, encoding="utf-8")
            cx, cy = self.center
            self._log_file.write(
                "{\"t\": %.3f, \"raw\": [%.1f, %.1f], \"sm\": [%.1f, %.1f], "
                "\"c\": [%.1f, %.1f], \"r\": %.1f, \"ang\": %.1f, \"tot\": %.1f}\n"
                % (now, raw_dot[0], raw_dot[1], self.dot[0], self.dot[1],
                   cx, cy, radius, self.angle_deg, self.total_deg))
        except Exception:
            self.log_path = ""

    @property
    def total_deg(self) -> float:
        return math.degrees(self.total_rad - self.loose_rad)

    @property
    def turns(self) -> float:
        return net_turns(self)

    def describe(self) -> str:
        return (f"红点 {self.hits} 帧 | 拧紧 {math.degrees(self.total_rad):.0f}° "
                f"= {self.turns:.2f} 圈 | 拧松 {math.degrees(self.loose_rad):.0f}°"
                f" | 当前角 {self.angle_deg:+.0f}° | 丢失 {self.lost}")
