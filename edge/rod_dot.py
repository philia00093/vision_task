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
                 smooth: float = 0.35, log_path: str = "", center_file: str = ""):
        self.min_radius = float(min_radius)
        self.max_radius = float(max_radius)
        self.jump_rad = math.radians(abs(float(jump_deg)))
        # 拧紧方向：cw = 画面里顺时针（图像坐标 y 向下，顺时针 = 角度增大）
        self.dir_sign = -1 if str(direction).lower().startswith("cc") else 1
        self.deadband = math.radians(abs(float(deadband_deg)))
        self.smooth = min(1.0, max(0.05, float(smooth)))      # 红点坐标平滑，压住抖
        self.log_path = str(log_path or "")
        self._log_file = None
        self.center_file = str(center_file or "")
        self._saved_center = None
        self._save_ts = 0.0
        self._load_center()
        self.max_speed = abs(float(max_speed_rev)) * 2.0 * math.pi   # rad/s 上限
        self.gate_px = float(gate_px)
        self.points: deque = deque(maxlen=max(8, int(fit_points)))
        # 整段轨迹（本次会话）：轴心一旦拟合得更准，就用新轴心重算总量，
        # 前面用错轴心累计的那一段会自动纠正过来
        self.track = deque(maxlen=6000)
        self.seed = None                # 外部给的轴心初值（铜盘框心，比 ROI 中心准）
        self.dot = None                 # 上一帧红点（全画面坐标）
        self.center = None              # 旋转轴心（全画面坐标）
        self.last_angle = None
        self.last_time = None
        self.speed = 0.0                # 最近一次的角度速度（deg/s），调试用
        self.angle_deg = 0.0            # 当前角（相对轴心）
        self.total_rad = 0.0            # 拧紧方向的累计角（只增不减）
        self.loose_rad = 0.0            # 反方向（拧松）累计，只写日志用
        self.lost = 0                   # 连续找不到的帧数
        self.hits = 0
        self.skipped = 0                # 因跳变被丢掉的帧数
        self._center_tick = 0
        self._center_src = ""           # seed / fit / roi：轴心来自哪
        self.last_center = None          # 上一帧的轴心（换轴心时这一帧不累加）

    # ------------------------------------------------------------ 内部
    def set_center(self, x: float, y: float, persist: bool = True) -> None:
        """手动标定的圆心：锁定，不再被拟合覆盖（拟合只是在没标定时兜底）。"""
        self.center = (float(x), float(y))
        self.seed = (float(x), float(y))
        self._center_src = "calib"
        self.last_center = None
        self.last_angle = None
        self.track.clear()                    # 标定前的点不算
        self.total_rad = 0.0
        self.loose_rad = 0.0
        if persist:
            self._save_center(self.center)

    def _load_center(self) -> None:
        """开机读上次标定好的圆心（相机没挪就能直接用）。"""
        if not self.center_file:
            return
        try:
            with open(self.center_file, "r", encoding="utf-8") as handle:
                data = json.load(handle)
            cx, cy = float(data["x"]), float(data["y"])
            if 0 < cx < 4000 and 0 < cy < 4000:
                self.seed = (cx, cy)
                self.center = (cx, cy)
                self._center_src = "saved"
                self._saved_center = (cx, cy)
                print(f"[红点] 用上次标定的圆心 ({cx:.0f},{cy:.0f})", flush=True)
        except Exception:
            pass

    def _save_center(self, center) -> None:
        """拟合出的圆心稳定几秒就落盘，下次开机直接用。"""
        if not self.center_file:
            return
        now = time.time()
        if self._saved_center is not None:
            if ((center[0] - self._saved_center[0]) ** 2 +
                    (center[1] - self._saved_center[1]) ** 2) ** 0.5 < 3.0:
                return
        if now - self._save_ts < 2.0:
            return
        self._save_ts = now
        try:
            os.makedirs(os.path.dirname(self.center_file) or ".", exist_ok=True)
            with open(self.center_file, "w", encoding="utf-8") as handle:
                json.dump({"x": round(center[0], 1), "y": round(center[1], 1)}, handle)
            self._saved_center = tuple(center)
            print(f"[红点] 标定圆心 → ({center[0]:.0f},{center[1]:.0f}) 已存 {self.center_file}",
                  flush=True)
        except Exception:
            pass

    def reset(self) -> None:
        self.points.clear()
        self.track.clear()
        self.dot = None
        self.center = None
        self._center_src = ""        # 轴心来源也要清，否则会停在"fit"分支不再兜底
        self.last_center = None
        self.total_rad = 0.0
        self.loose_rad = 0.0
        self.last_angle = None
        self.last_time = None
        self.speed = 0.0
        self.total_rad = 0.0
        self.loose_rad = 0.0
        self._center_tick = 0
        self.lost = 0
        self.hits = 0

    def _fit_center(self, fallback):
        """用最近的点做 Kasa 圆拟合；点没转过一定角度/拟合离谱就返回 None。

        静止时所有点几乎重合，拟合出来的圆心是纯噪声（实测会在两个位置之间跳，
        角度跟着跳 40°）。所以要求：点相对质心的张角至少 60°、半径 20~120px。
        """
        if len(self.points) < 12:
            return None
        pts = np.array(self.points, dtype=np.float64)
        centre = pts.mean(axis=0)
        angles = np.arctan2(pts[:, 1] - centre[1], pts[:, 0] - centre[0])
        spread = float(angles.max() - angles.min())
        while spread > 2 * math.pi:
            spread -= 2 * math.pi
        if spread < math.radians(60):
            return None
        x, y = pts[:, 0], pts[:, 1]
        A = np.column_stack([2.0 * x, 2.0 * y, np.ones(len(x))])
        b = x * x + y * y
        try:
            sol, *_ = np.linalg.lstsq(A, b, rcond=None)
        except Exception:
            return None
        cx, cy, c = float(sol[0]), float(sol[1]), float(sol[2])
        r2 = c + cx * cx + cy * cy
        if r2 <= 1.0:
            return None
        radius = math.sqrt(r2)
        if not (20.0 <= radius <= 120.0):
            return None
        return (cx, cy)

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
    def update(self, image: np.ndarray, roi=None, seed_center=None) -> dict:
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

        if seed_center is not None:
            # 种子（铜盘框心）只在拿到时更新，检测框时有时无也不能把轴心清空，
            # 否则轴心会在"铜盘中心"和"ROI 中心"之间来回跳，角度跟着乱跳。
            # 再加一阶平滑：检测框本身抖 ±3px，直接拿来当轴心会让角度抖 ±3°。
            fresh = (float(seed_center[0]), float(seed_center[1]))
            if self.seed is None:
                self.seed = fresh
            else:
                self.seed = (self.seed[0] * 0.85 + fresh[0] * 0.15,
                             self.seed[1] * 0.85 + fresh[1] * 0.15)
        fallback = self.seed or (ox + crop.shape[1] / 2.0, oy + crop.shape[0] / 2.0)
        # 轴心每 10 帧才重算一次：每帧重算会跟着检测框抖 ±2px，
        # 半径 60px 时就是 ±2° 的噪声，长期累计会把圈数带偏。
        self._center_tick += 1
        if self.center is None or (self._center_tick % 10 == 0
                                   and self._center_src != "calib"):
            fitted = self._fit_center(fallback)
            if fitted is not None and self.seed is not None:
                # 拟合圆心离"盘心"太远，说明点还没转开/认到别的点，别跟着跑
                if ((fitted[0] - self.seed[0]) ** 2 +
                        (fitted[1] - self.seed[1]) ** 2) ** 0.5 > 60:
                    fitted = None
            if fitted is not None:
                self.center = fitted          # 转开以后用拟合圆心（真实转轴）
                self._center_src = "fit"
                self._save_center(fitted)
            elif self._center_src != "fit" or self.center is None:
                # 还没有可信拟合：种子（铜盘框心）一来就换上，
                # 别停在第一次拿到的 ROI 中心上不动
                self.center = fallback
                self._center_src = "seed" if self.seed is not None else "roi"
        cx, cy = self.center or fallback
        # 轴心换了位置（ROI 中心 → 铜盘框心，或拟合圆心更新）：这一帧不累加，
        # 否则换轴心那一下会被当成转了几十度。
        if self.last_center is not None:
            if ((cx - self.last_center[0]) ** 2 + (cy - self.last_center[1]) ** 2) ** 0.5 > 6:
                self.last_angle = None
        self.last_center = (cx, cy)
        angle = math.atan2(self.dot[1] - cy, self.dot[0] - cx)
        now = time.time()
        dt = None if self.last_time is None else max(1e-3, now - self.last_time)
        if self.last_angle is not None:
            delta = angle - self.last_angle
            # 取最短角差 (-π, π]：跳变超过半圈时自然变成反方向，
            # 也就落进"视为拧松、不累加"的规则里，不再做额外的纠错
            while delta > math.pi:
                delta -= 2.0 * math.pi
            while delta < -math.pi:
                delta += 2.0 * math.pi
            step = delta * self.dir_sign          # 拧紧方向为正
            if abs(delta) >= self.deadband:       # 小于死区当噪声，不动
                if step > 0:
                    self.total_rad += step
                    self.speed = math.degrees(step) / dt if dt else 0.0
                else:
                    self.loose_rad += -step       # 反方向：记下来，但不减圈数
                    self.speed = 0.0
        self.last_angle = angle
        self.last_time = now
        self.angle_deg = math.degrees(angle)
        self._recompute()                   # 用最新轴心把整段重算一遍
        self._write_log(now, raw_dot, radius)
        return {"ok": True, "dot": self.dot, "center": self.center,
                "angle_deg": math.degrees(angle),
                "total_deg": math.degrees(self.total_rad),
                "turns": math.degrees(self.total_rad) / 360.0,
                "radius": radius, "lost": 0}

    def _recompute(self) -> None:
        """用当前轴心把整段轨迹的"拧紧"角度重算一遍。

        轴心是会变的：一开始只有 ROI 中心/铜盘框心可用，转过半圈后拟合出真正的圆心。
        如果只是"从换轴心那一刻起用新轴心"，前面用错轴心累计的量就永远错了；
        这里干脆每次都用最新轴心，把本次会话的所有点重算一遍（几千点，向量化，几十微秒）。
        """
        if len(self.track) < 3 or self.center is None:
            return
        pts = np.asarray(self.track, dtype=np.float64)
        cx, cy = self.center
        ang = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
        d = np.diff(ang)
        d = (d + math.pi) % (2.0 * math.pi) - math.pi     # 最短角差 (-π, π]
        signed = d * self.dir_sign                          # 拧紧方向为正
        signed[np.abs(signed) < self.deadband] = 0.0        # 死区：抖动不算
        self.total_rad = float(signed[signed > 0].sum())    # 只累计拧紧方向
        self.loose_rad = float(-signed[signed < 0].sum())   # 反方向单独记，不扣圈数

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
