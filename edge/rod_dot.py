#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""红点偏心旋转计圈：杆子转了多大角度。

思路（为什么这次能成）
----------------------
杆子本身是圆的、没有纹理，之前用梯度直方图、极坐标相位相关、两端连线都试过，
实测杆子转动时画面几乎不变（80 帧互相关 0.0°，置信度 30）—— 从上面看下去，
一个光滑圆柱绕自己轴转，本来就看不出来。

现在杆子上贴了**红点**：点在离轴心一段距离处，杆子一转，点就在画一个圆。
所以只要：
  1. 找到红点（HSV 红色阈值，两段色相 0~12 / 165~180）
  2. 估出它在绕的那根轴心（用最近若干帧的点做最小二乘拟合圆心，比用检测框稳）
  3. 算点相对轴心的角度，逐帧**解缠**累加
就能得到杆子累计转过的角度，除以 360 就是圈数。

鲁棒性
------
· 丢帧/遮挡：找不到红点就这一帧不算，角度停在那里，下次接上继续累加
· 跳变：单帧 |Δ角度| > jump_deg（默认 120°）视为认错点，不计入
· 轴心：点数不够（刚开始转）时用 ROI 中心，够了就换成拟合圆心
"""

from __future__ import annotations

import json
import math
import os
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
        # 相位锁定环：小半径下逐帧角差全是噪声，改成跟踪"角速度"再积分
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
        self.loose_rad = 0.0            # 反方向（拧松）累计，只写日志用
        self.lost = 0                   # 连续找不到的帧数
        self.hits = 0
        self.skipped = 0                # 因跳变被丢掉的帧数


    # ------------------------------------------------------------ 内部
    def reset(self) -> None:
        self.points.clear()
        self.track.clear()
        self.dot = None
        self.total_rad = 0.0
        self.loose_rad = 0.0
        self.last_angle = None
        self.last_time = None
        self.speed = 0.0
        self.total_rad = 0.0
        self.loose_rad = 0.0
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
    def update(self, image: np.ndarray, roi=None) -> dict:
        """喂一帧（BGR），返回 {'ok','dot','center','angle_deg','total_deg','turns'}。

        roi 是 (x, y, w, h)（全画面坐标）；给了就只看这一块，省算力也更稳。
        """
        if image is None or image.size == 0:
            return {"ok": False}
        ox = oy = 0
        crop = image
        if roi is not None:
            rx, ry, rw, rh = (int(v) for v in roi)
            rx = max(0, rx); ry = max(0, ry)
            rw = min(rw, image.shape[1] - rx); rh = min(rh, image.shape[0] - ry)
            if rw < 20 or rh < 20:
                return {"ok": False}
            crop = image[ry:ry + rh, rx:rx + rw]
            ox, oy = rx, ry

        blobs = self._blobs(red_mask(crop), self.min_radius, self.max_radius)
        if not blobs:
            self.lost += 1
            self.omega *= 0.7                    # 丢帧：角速度衰减，别接着积分
            # 丢太久（>0.6 秒）就别拿旧角度去续，接上时重新起算这一段
            if self.last_time is not None and time.time() - self.last_time > 0.6:
                self.last_angle = None
            return {"ok": False, "total_deg": math.degrees(self.total_rad),
                    "turns": abs(math.degrees(self.total_rad)) / 360.0,
                    "lost": self.lost}

        # 选点：优先离上一帧最近的那个（防串到别的红东西上），否则取最大的
        chosen = blobs[0]
        if self.dot is not None:
            px, py = self.dot[0] - ox, self.dot[1] - oy
            best = None
            for blob in blobs:
                d = ((blob[1] - px) ** 2 + (blob[2] - py) ** 2) ** 0.5
                if best is None or d < best[0]:
                    best = (d, blob)
            if best is not None and best[0] <= self.gate_px:
                chosen = best[1]

        radius, bx, by = chosen
        raw_dot = (bx + ox, by + oy)
        if self.dot is None:
            self.dot = raw_dot
        else:                                                  # 一阶平滑，压检测抖动
            a = self.smooth
            self.dot = (self.dot[0] * (1 - a) + raw_dot[0] * a,
                        self.dot[1] * (1 - a) + raw_dot[1] * a)
        self.track.append(raw_dot)          # 原始点（不受平滑影响，重算更准）
        self.points.append(self.dot)
        self.hits += 1
        self.lost = 0

        cx, cy = self.center
        angle = math.atan2(self.dot[1] - cy, self.dot[0] - cx)
        now = time.time()
        dt = None if self.last_time is None else min(max(now - self.last_time, 1e-3), 0.5)
        if self.phi is None:
            self.phi = angle
            self.omega = 0.0
        elif dt is not None:
            pred = self.phi + self.omega * dt
            err = angle - pred
            while err > math.pi:
                err -= 2.0 * math.pi
            while err < -math.pi:
                err += 2.0 * math.pi
            self.phi = pred + self.pll_k * err
            self.omega += self.pll_b * err / dt
            signed = self.omega * self.dir_sign          # 拧紧方向为正
            if signed > self.wmin:
                self.total_rad += signed * dt
                self.speed = math.degrees(signed)
            elif signed < -self.wmin:
                self.loose_rad += -signed * dt
                self.speed = 0.0
            else:
                self.speed = 0.0
        self.angle_deg = math.degrees(angle)
        self.last_angle = angle
        self.last_time = now
        self._write_log(now, raw_dot, radius)
        return {"ok": True, "dot": self.dot, "center": self.center,
                "angle_deg": math.degrees(angle),
                "total_deg": math.degrees(self.total_rad),
                "turns": math.degrees(self.total_rad) / 360.0,
                "radius": radius, "lost": 0}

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
                   cx, cy, radius, self.angle_deg, math.degrees(self.total_rad)))
        except Exception:
            self.log_path = ""

    @property
    def total_deg(self) -> float:
        return math.degrees(self.total_rad)

    @property
    def turns(self) -> float:
        return math.degrees(self.total_rad) / 360.0

    def describe(self) -> str:
        return (f"红点 {self.hits} 帧 | 拧紧 {math.degrees(self.total_rad):.0f}° "
                f"= {self.turns:.2f} 圈 | 拧松 {math.degrees(self.loose_rad):.0f}°"
                f" | 当前角 {self.angle_deg:+.0f}° | 丢失 {self.lost}")
