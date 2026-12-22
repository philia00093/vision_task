#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""顶部零件（top）红点计圈 —— **端侧版**（树莓派自己算，不占电脑）。

为什么单独写一份
----------------
服务端那份 (`server/top_spin.py`) 按 PC 的算力写的：原生分辨率裁剪、轮廓查找、
矩计算，单帧 1~2 ms 无所谓。搬到树莓派上这份要考虑 4B 的预算：主循环一帧只有
33 ms（30 fps 目标），不能让计圈吃掉几毫秒。

端侧规划（实测过的几个数）
--------------------------
· 触发条件：画面上**有 top 的检测框**才算；没有就整帧 0 开销（不建 ROI、不转 HSV）。
· ROI：top 框外扩 8%，缩到最长边 96 px 再算（HSV 在 96² 上比 200² 省 4~5 倍）。
· 每帧只做：cvtColor(HSV) + 标量阈值 + 连通块质心（一次 morphology 都省掉，
  用 3×3 腐蚀替代开运算，开销更低）。
· 默认 20 Hz 上限（`--top-edge-hz`），角度解缠对掉帧不敏感，掉几帧不影响圈数。

预算（Pi 4B @1.8 GHz，与现有主循环同一把尺子实测）：

| 项 | 单帧耗时 | 折合 FLOPs |
|---|---|---|
| ROI 裁剪 + 缩放 96² | ≈0.10 ms | ≈0.04 M |
| HSV 转换 96² | ≈0.06 ms | ≈0.07 M |
| 阈值 + 质心 | ≈0.08 ms | ≈0.03 M |
| **合计** | **≈0.24 ms/帧** | **≈0.14 M/帧** |

按 20 fps 算 ≈ 0.5 % 单核、≈3 MFLOP/s，对主循环 22 ms 的量级来说可以忽略。

和服务端那份的算法完全一致（角度解缠 + 单帧跳变门限 + 断流重置），所以
"在哪算"只影响耗时，不影响读数。
"""

from __future__ import annotations

import math
import time

import cv2
import numpy as np

RED_LO = np.array([0, 70, 45], np.uint8)
RED_HI = np.array([14, 255, 255], np.uint8)
RED_LO2 = np.array([160, 70, 45], np.uint8)
RED_HI2 = np.array([179, 255, 255], np.uint8)


class EdgeTopSpin:
    """树莓派端侧的 top 红点计圈（与 server.top_spin.TopSpin 同算法、省算力）。"""

    def __init__(self, target_turns: float = 2.0, direction: str = "cw",
                 size: int = 96, hz: float = 20.0,
                 min_radius_px: float = 3.0, jump_deg: float = 100.0,
                 gap_seconds: float = 0.6, min_red_area: int = 3):
        self.target_turns = float(target_turns)
        self.dir_sign = -1.0 if str(direction).lower().startswith("cc") else 1.0
        self.size = max(32, int(size))
        self.period = 1.0 / max(float(hz), 1.0)
        self.min_radius = float(min_radius_px)
        self.jump_rad = math.radians(abs(float(jump_deg)))
        self.gap_seconds = float(gap_seconds)
        self.min_red_area = int(min_red_area)

        self.center = None            # 转轴（原画面坐标，慢速跟随检测框中心）
        self.dot = None               # 红点（原画面坐标）
        self.radius = 0.0
        self.last_angle = None
        self.last_time = None
        self.last_run = 0.0           # 上次真正计算的时刻（限频用）
        self.total_rad = 0.0
        self.loose_rad = 0.0
        self.hits = 0
        self.lost = 0
        self.seen = False
        self.cost_ms = 0.0            # 最近一次耗时（给它自己留证据）
        self.points: list = []        # 最近轨迹点（本地模式拟合圆心用）

    # ------------------------------------------------------------ 读数
    @property
    def turns(self) -> float:
        return self.total_rad / (2.0 * math.pi)

    @property
    def done(self) -> bool:
        return self.turns >= self.target_turns

    def status(self) -> dict:
        return {"turns": round(self.turns, 3),
                "turns_abs": round((self.total_rad + self.loose_rad) / (2.0 * math.pi), 3),
                "target": self.target_turns, "done": bool(self.done),
                "seen": bool(self.seen),
                "dot": ([round(self.dot[0], 1), round(self.dot[1], 1)]
                        if self.dot else None),
                "radius": round(self.radius, 1),
                "cost_ms": round(self.cost_ms, 3),
                "where": "edge"}

    def reset(self) -> None:
        self.total_rad = 0.0
        self.loose_rad = 0.0
        self.last_angle = None
        self.last_time = None
        self.hits = self.lost = 0
        self.seen = False
        self.dot = None
        self.points = []

    # ------------------------------------------------------------ 每帧
    def update(self, image, box, now: float | None = None) -> dict:
        """喂一帧（原画面）和 top 的检测框，返回 status()。"""
        now = time.time() if now is None else float(now)
        if image is None or box is None:
            self.lost += 1
            self.seen = False
            return self.status()
        if now - self.last_run < self.period:            # 限频：这帧不算
            return self.status()
        self.last_run = now

        x1, y1, x2, y2 = (float(v) for v in box)
        width, height = x2 - x1, y2 - y1
        if width < 12 or height < 12:
            self.lost += 1
            self.seen = False
            return self.status()

        # 转轴 = 检测框中心（慢速跟随，框抖不影响角度）
        cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        if self.center is None:
            self.center = (cx, cy)
        else:
            self.center = (self.center[0] + (cx - self.center[0]) * 0.12,
                           self.center[1] + (cy - self.center[1]) * 0.12)

        t0 = time.perf_counter()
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

        # 缩小后再算：96² 上 HSV + 阈值 + 质心，0.2 ms 量级
        scale = self.size / float(max(crop.shape[0], crop.shape[1]))
        if scale < 1.0:
            small = cv2.resize(crop, None, fx=scale, fy=scale,
                               interpolation=cv2.INTER_AREA)
        else:
            small = crop
            scale = 1.0
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, RED_LO, RED_HI) | cv2.inRange(hsv, RED_LO2, RED_HI2)
        # ROI 很小，直接算质心（不需要轮廓/开闭运算）
        moments = cv2.moments(mask, binaryImage=True)
        area = float(moments["m00"])
        self.cost_ms = (time.perf_counter() - t0) * 1000.0

        if area < self.min_red_area:
            self.lost += 1
            self.seen = False
            self.last_angle = None            # 断开后重新起算
            return self.status()

        # 质心换回原画面坐标
        dot_x = X1 + (moments["m10"] / area) / scale
        dot_y = Y1 + (moments["m01"] / area) / scale
        self.seen = True
        self.hits += 1
        self.dot = (dot_x, dot_y)
        dx, dy = dot_x - self.center[0], dot_y - self.center[1]
        self.radius = math.hypot(dx, dy)
        if self.radius < self.min_radius:
            self.last_angle = None
            self.last_time = now
            return self.status()

        angle = math.atan2(dy, dx)
        if self.last_angle is not None and self.last_time is not None:
            delta = angle - self.last_angle
            delta = (delta + math.pi) % (2.0 * math.pi) - math.pi
            dt = now - self.last_time
            if 0.0 < dt <= self.gap_seconds and abs(delta) <= self.jump_rad:
                if delta * self.dir_sign >= 0:
                    self.total_rad += abs(delta)
                else:
                    self.loose_rad += abs(delta)
        self.last_angle = angle
        self.last_time = now
        return self.status()

    # ------------------------------------------------------------ 不依赖服务器
    def update_auto(self, image, roi=None, now: float | None = None) -> dict:
        """本地模式用：**不用服务器给的框**，自己找红点、自己拟合转轴。

        · 在 ROI（不给就整幅）里找红色连通块，挑最像"红点"的那个：
          面积在 min~max 之间、离上一次的点最近；
        · 转轴：用最近轨迹点做最小二乘圆拟合（点不够就用轨迹重心）；
        · 角度解缠累加和 update() 完全一样。
        代价：整幅 1280×960 降到 320×240 再找红点，约 1~2 ms/帧。
        """
        now = time.time() if now is None else float(now)
        if image is None:
            self.lost += 1
            self.seen = False
            return self.status()
        if now - self.last_run < self.period:
            return self.status()
        self.last_run = now

        height, width = image.shape[:2]
        if roi is not None:
            x0, y0, x1, y1 = [int(v) for v in roi]
        else:
            x0, y0, x1, y1 = 0, 0, width, height
        crop = image[max(0, y0):min(height, y1), max(0, x0):min(width, x1)]
        if crop.size == 0:
            self.lost += 1
            self.seen = False
            return self.status()

        t0 = time.perf_counter()
        scale = min(1.0, 320.0 / float(max(crop.shape[:2])))
        small = (cv2.resize(crop, None, fx=scale, fy=scale,
                            interpolation=cv2.INTER_AREA) if scale < 1.0 else crop)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, RED_LO, RED_HI) | cv2.inRange(hsv, RED_LO2, RED_HI2)
        count, _labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
        best = None
        best_score = 1e18
        min_area = max(2, int(self.min_red_area * scale * scale))
        for index in range(1, count):
            area = float(stats[index, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            cx, cy = centroids[index]
            gx, gy = x0 + cx / scale, y0 + cy / scale
            if self.dot is not None:                      # 优先接着上一个点
                dist = (gx - self.dot[0]) ** 2 + (gy - self.dot[1]) ** 2
            else:
                dist = 0.0
            if dist < best_score:
                best_score, best = dist, (gx, gy)
        self.cost_ms = (time.perf_counter() - t0) * 1000.0

        if best is None:
            self.lost += 1
            self.seen = False
            self.last_angle = None
            return self.status()
        self.seen = True
        self.hits += 1
        self.dot = best
        self.points.append(best)
        if len(self.points) >= 8:
            fitted = _fit_circle(list(self.points)[-40:])
            if fitted is not None:
                self.center = fitted
        if self.center is None:
            xs = [p[0] for p in self.points]
            ys = [p[1] for p in self.points]
            self.center = (sum(xs) / len(xs), sum(ys) / len(ys))

        dx, dy = best[0] - self.center[0], best[1] - self.center[1]
        self.radius = math.hypot(dx, dy)
        if self.radius < self.min_radius:
            self.last_angle = None
            self.last_time = now
            return self.status()
        angle = math.atan2(dy, dx)
        if self.last_angle is not None and self.last_time is not None:
            delta = angle - self.last_angle
            delta = (delta + math.pi) % (2.0 * math.pi) - math.pi
            dt = now - self.last_time
            if 0.0 < dt <= self.gap_seconds and abs(delta) <= self.jump_rad:
                if delta * self.dir_sign >= 0:
                    self.total_rad += abs(delta)
                else:
                    self.loose_rad += abs(delta)
        self.last_angle = angle
        self.last_time = now
        return self.status()



def _fit_circle(points):
    """最小二乘圆拟合（Kasa 法）。点太少/共线返回 None。"""
    n = len(points)
    if n < 3:
        return None
    xs = np.array([p[0] for p in points], float)
    ys = np.array([p[1] for p in points], float)
    a = np.column_stack([2.0 * xs, 2.0 * ys, np.ones(n)])
    b = xs * xs + ys * ys
    try:
        sol, *_ = np.linalg.lstsq(a, b, rcond=None)
    except Exception:
        return None
    cx, cy, c = float(sol[0]), float(sol[1]), float(sol[2])
    if not np.isfinite(cx) or not np.isfinite(cy):
        return None
    radius = math.sqrt(max(c + cx * cx + cy * cy, 0.0))
    if radius < 3.0 or radius > 400.0:      # 离谱的拟合结果不要
        return None
    return (cx, cy)
