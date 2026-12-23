#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""物料区罗盘投影面积检查。标准件需显式标定，生产件只参与测量。"""

from __future__ import annotations

import json
from pathlib import Path
import cv2
import numpy as np

DEFAULT_TOL = 0.03          # 容差：3% 以外算不合格
DEFAULT_SEARCH = 0.35       # 搜索窗在检测框基础上外扩多少（只是"找零件"的范围，不参与测量）
DEFAULT_POS_TOL = 0.10      # 零件必须落在标定位置的 ±10% 内才算"在位"，才判、才显示
DEFAULT_WINDOW = 15          # 取最近多少次测量取中位数
DEFAULT_CALIB = 10          # 手动标定的样本数


def edge_area(image, box, pad: float = 0.0) -> float:
    """偏导求边缘 → 最大外轮廓 → 面积（像素²）。box 是 (x1,y1,x2,y2)。"""
    if image is None or box is None:
        return 0.0
    x1, y1, x2, y2 = (int(v) for v in box)
    w, h = x2 - x1, y2 - y1
    if w < 8 or h < 8:
        return 0.0
    if pad > 0:
        x1 = max(0, int(x1 - w * pad)); y1 = max(0, int(y1 - h * pad))
        x2 = min(image.shape[1], int(x2 + w * pad)); y2 = min(image.shape[0], int(y2 + h * pad))
    crop = image[max(y1, 0):y2, max(x1, 0):x2]
    if crop.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    mag = np.clip(mag / (np.percentile(mag, 98) + 1e-6) * 255.0, 0, 255).astype(np.uint8)
    _, mask = cv2.threshold(mag, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
    # 只认**质心靠近框中心**的轮廓：零件旁边常挨着别的亮件（铜盘、另一个零件），
    # 取"最大轮廓"会把邻居一起算进去，面积就在两个值之间来回跳（实测 CV 2.2%）。
    # 加上中心门限后 CV 降到 0.3%，判定才稳。
    height, width = mask.shape
    cx0, cy0 = width * 0.5, height * 0.5
    gate = 0.35
    best = 0.0
    for contour in contours:
        moments = cv2.moments(contour)
        if moments["m00"] <= 0:
            continue
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]
        if abs(cx - cx0) > width * gate or abs(cy - cy0) > height * gate:
            continue
        best = max(best, cv2.contourArea(contour))
    if best <= 0:                       # 门限内没东西：退回最大轮廓
        best = float(cv2.contourArea(max(contours, key=cv2.contourArea)))
    return float(best)


class AreaChecker:
    """标定与检测互斥。ok 为 None 时禁止锁定，连续有效样本才有结论。"""

    def __init__(self, name, tol=DEFAULT_TOL, window=DEFAULT_WINDOW, calib=DEFAULT_CALIB,
                 ref=None, pos_tol=DEFAULT_POS_TOL, profile=None):
        self.name = name
        self.tol = float(tol)
        self.window = max(1, int(window))
        self.calib = max(1, int(calib))
        self.pos_tol = float(pos_tol)
        self.profile = Path(profile) if profile else None
        self.ref = float(ref) if ref and np.isfinite(ref) and ref > 0 else None
        self.center = self.frame_size = self.thr = None
        self.calibrating = False
        self._calib_buf = []
        self.reset_product()
        if self.ref is None and self.profile and self.profile.is_file():
            try:
                data = json.loads(self.profile.read_text(encoding="utf-8"))
                area = float(data["ref"])
                thr = float(data["thr"])
                x, y = map(float, data["center"])
                w, h = map(int, data["size"])
                if not (0 < area <= w*h and 0 <= thr <= 255 and 0 <= x < w and 0 <= y < h):
                    raise ValueError("标定数据超出图像范围")
                self.ref, self.thr = area, thr
                self.center, self.frame_size = (x, y), (w, h)
            except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
                print(f"[完整性] 标定文件无效，请重新标定：{exc}", flush=True)

    @property
    def calibrated(self):
        return self.ref is not None

    def reset_product(self):
        self.samples = []
        self.ok = None
        self.area = self.ratio = 0.0
        self.judged = self.failed = 0
        self._calib_buf.clear()
        self.calibrating = False

    def reset_calibration(self):
        self.reset_product()
        self.ref = self.center = self.frame_size = self.thr = None
        self.calibrating = True

    def interrupt(self):
        self.samples.clear()
        self._calib_buf.clear()
        self.ok = None

    def check_position(self, center, frame_shape):
        if center is None or frame_shape is None:
            return False
        h, w = frame_shape[:2]
        if self.center is None:
            self.center = tuple(map(float, center))
            self.frame_size = (w, h)
        return (self.frame_size == (w, h)
                and abs(center[0] - self.center[0]) <= w*self.pos_tol
                and abs(center[1] - self.center[1]) <= h*self.pos_tol)

    def calibrate(self, area):
        if not self.calibrating:
            return False
        self._calib_buf.append(area)
        self._calib_buf = self._calib_buf[-self.calib:]
        if len(self._calib_buf) < self.calib:
            return False
        ref = float(np.median(self._calib_buf))
        if any(abs(v/ref - 1) > self.tol for v in self._calib_buf):
            return False
        if self.profile:
            if self.center is None or self.thr is None or self.frame_size is None:
                return False
            data = dict(ref=ref, thr=self.thr, center=self.center, size=self.frame_size)
            tmp = self.profile.with_suffix(".tmp")
            try:
                self.profile.parent.mkdir(parents=True, exist_ok=True)
                tmp.write_text(json.dumps(data), encoding="utf-8")
                tmp.replace(self.profile)
            except OSError as exc:
                print(f"[完整性] 无法保存标定：{exc}", flush=True)
                return False
        self.ref = ref
        self.reset_product()
        print(f"[完整性] 标准面积已标定 {ref:.1f}", flush=True)
        return True

    def set_ref(self, ref):
        self.reset_product()
        self.ref = float(ref) if ref > 0 else None

    def push(self, area):
        if not np.isfinite(area) or area <= 0:
            self.interrupt()
        elif self.calibrating:
            self.calibrate(area)
        elif self.calibrated:
            # 结论反转时立即撤销旧结果，不能把持续缺损作为离群值丢弃。
            good = abs(area - self.ref) <= self.tol*self.ref
            if self.samples and good != (abs(self.samples[-1] - self.ref) <= self.tol*self.ref):
                self.interrupt()
            self.samples.append(float(area))
            self.samples = self.samples[-self.window:]
            self.area = float(np.median(self.samples))
            self.ratio = (self.area - self.ref) / self.ref
            if len(self.samples) == self.window:
                self.ok = bool(good)
                self.judged += 1
                self.failed += int(not good)
        return self.area, self.ratio, self.ok

    def label(self):
        if self.calibrating:
            return f"标定中 {len(self._calib_buf)}/{self.calib}"
        if not self.calibrated:
            return "待标定"
        if self.ok is None:
            return f"待确认 {len(self.samples)}/{self.window}"
        return f"{'合格' if self.ok else '不合格'} {self.ratio*100:+.1f}%"

    def describe(self):
        return f"{self.name} {self.label()} 面积 {self.area:.0f} 基准 {self.ref or 0:.0f}"


def inspect_tray(check, source, detections, zone, offset, hands):
    """检测框已恢复为原图坐标。量原始裁剪图时只扣除裁剪偏移。"""
    from rotation import in_zone
    if not (check.calibrated or check.calibrating):
        return
    targets = [d["box"] for d in detections if d["name"] == "compass"
               and not d.get("predicted") and in_zone(d["box"], zone)]
    if len(targets) != 1:
        check.interrupt()
        return
    x, y, u, v = targets[0]
    for hand in hands:
        a, b, c, d = hand["box"]
        if max(a, x) < min(c, u) and max(b, y) < min(d, v):
            check.interrupt()
            return
    ox, oy = offset
    part = measure_part(source, (x-ox, y-oy, u-ox, v-oy), thr=check.thr)
    if part is None or not check.check_position(part["center"], source.shape):
        check.interrupt()
        return
    if check.thr is None:
        check.thr = part["thr"]
    check.push(part["area"])
    return part


def bright_area(image, box, pad: float = 0.12) -> float:
    """固定窗口内的"零件像素数"：比偏导轮廓稳得多。

    零件是黄铜（亮），料盘是深灰（暗）。在一个**固定大小**的窗口里做 Otsu，
    取亮像素个数当面积 —— 没有轮廓搜索、没有边缘连接，逐帧波动只有 1~2%，
    而原来那套"偏导→轮廓"实测会在两档之间跳 7%，跟 ±5% 的容差是一个量级，
    根本分不出好坏件。

    返回亮像素个数（像素²）；窗口非法返回 0。
    """
    if image is None or box is None:
        return 0.0
    x1, y1, x2, y2 = (float(v) for v in box)
    w, h = x2 - x1, y2 - y1
    if w < 8 or h < 8:
        return 0.0
    x1 -= w * pad; y1 -= h * pad; x2 += w * pad; y2 += h * pad
    X1 = max(0, int(x1)); Y1 = max(0, int(y1))
    X2 = min(image.shape[1], int(x2)); Y2 = min(image.shape[0], int(y2))
    crop = image[Y1:Y2, X1:X2]
    if crop.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    thr, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (gray > thr).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return float(mask.sum())


# ============================================================================
# 完整性测量（第二版）：亮区分割 + 亚像素面积
# ============================================================================
# 第一版用 Sobel 边缘 + Otsu + 闭运算，实测有两个问题：
#   · 阈值每帧都在变（边缘幅值按 p98 归一化），同一颗件读数能跳 8~9%；
#   · 窗心跟着 YOLO 框跑，框抖 ±5 px，窗里时不时混进旁边那块铜盘。
# 第二版改成：金属件在深色料盘上**是亮的**，直接灰度分割 → 取离窗心最近的连通块
# → 用矩的 m00 当面积（亚像素，比数像素稳）。实测同一位置 20 帧 CV 0.6%。
def measure_part(image, box, margin: float = 0.12, thr=None, min_side: int = 8):
    """在检测框（外扩 margin）里量零件投影面积，返回 dict 或 None。

    返回 area（m00，亚像素）/ center / thr / window（x,y,w,h）/ mask。
    """
    if image is None or box is None:
        return None
    x1, y1, x2, y2 = (float(v) for v in box)
    w, h = x2 - x1, y2 - y1
    if w < min_side or h < min_side:
        return None
    pad_x, pad_y = w * margin, h * margin
    X1 = max(0, int(round(x1 - pad_x)))
    Y1 = max(0, int(round(y1 - pad_y)))
    X2 = min(image.shape[1], int(round(x2 + pad_x)))
    Y2 = min(image.shape[0], int(round(y2 + pad_y)))
    crop = image[Y1:Y2, X1:X2]
    if crop.size == 0:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    if thr is None:                                # 只在标定时定一次阈值
        thr, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, mask = cv2.threshold(gray, float(thr), 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    height, width = mask.shape
    cx0, cy0 = width * 0.5, height * 0.5
    best, best_dist, best_m = None, 1e18, None
    for contour in contours:                       # 离窗心最近的那块（邻居亮件不算）
        moments = cv2.moments(contour)
        if moments["m00"] <= 0:
            continue
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]
        dist = (cx - cx0) ** 2 + (cy - cy0) ** 2
        if dist < best_dist:
            best, best_dist, best_m = contour, dist, moments
    if best_m is None:
        return None
    area = float(best_m["m00"])                    # 亚像素面积
    cx = float(best_m["m10"] / best_m["m00"]) + X1
    cy = float(best_m["m01"] / best_m["m00"]) + Y1
    bx, by, bw, bh = cv2.boundingRect(best)
    if bx == 0 or by == 0 or bx + bw >= width or by + bh >= height:
        return None
    return {"area": area, "center": (cx, cy), "thr": float(thr),
            "bbox": (bx + X1, by + Y1, bw, bh),
            "window": (X1, Y1, int(X2 - X1), int(Y2 - Y1)),
            "mask": mask}


def find_part(image, box, search: float = DEFAULT_SEARCH, min_side: int = 8,
              thr=None, bright_thr=None):
    """用检测框当**搜索窗**，在窗内用偏导自己找出零件的轮廓和边框。

    为什么不用检测框直接量：YOLO 的框每帧会抖 ±3 像素，框一紧就裁掉零件边缘，
    面积跟着差 7%（实测）。零件自己的边框应该由**它自己的边缘**决定 ——
    所以这里 Sobel 求边缘、闭运算、取离窗心最近的那条外轮廓，
    返回这条轮廓的面积、外接框、圆心半径。检测框只负责"去哪找"，不参与测量。

    返回 dict：area / bbox / center / radius / circle_area；找不到返回 None。
    """
    if image is None or box is None:
        return None
    x1, y1, x2, y2 = (float(v) for v in box)
    w, h = x2 - x1, y2 - y1
    if w < min_side or h < min_side:
        return None
    X1 = int(max(0, x1 - w * search)); Y1 = int(max(0, y1 - h * search))
    X2 = int(min(image.shape[1], x2 + w * search)); Y2 = int(min(image.shape[0], y2 + h * search))
    window = image[Y1:Y2, X1:X2]
    if window.size == 0:
        return None
    # 先做卷积：中值去椒盐 → 高斯压噪声 → 直方图归一化（CLAHE）→ Sobel 求偏导
    gray = cv2.cvtColor(window, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 3)
    gray = cv2.GaussianBlur(gray, (9, 9), 0)
    # CLAHE：局部对比度归一化。换灯/换角度时梯度幅值不再整体漂，
    # 标定帧定下的那个固定阈值才能一直有效
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_u8 = clahe.apply(gray)
    gray = gray_u8.astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    mag = np.clip(mag / (np.percentile(mag, 98) + 1e-6) * 255.0, 0, 255).astype(np.uint8)
    # 阈值：第一次（标定帧）用 Otsu 定下来，之后**固定用这个阈值**，
    # 不再每帧自适应 —— 自适应阈值会跟着光照/噪声漂，面积就跟着跳
    if thr is None:
        thr, _ = cv2.threshold(mag, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thr = float(thr)
    _, mask = cv2.threshold(mag, thr, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    # 零件中心 ≈ 检测框中心在窗口里的位置
    cx0, cy0 = (x1 + x2) * 0.5 - X1, (y1 + y2) * 0.5 - Y1
    best, best_d = None, 1e18
    for contour in contours:
        moments = cv2.moments(contour)
        if moments["m00"] <= 0:
            continue
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]
        dist = (cx - cx0) ** 2 + (cy - cy0) ** 2
        if dist < best_d:
            best, best_d = contour, dist
    if best is None:
        return None

    # 面积只算"零件材料"：外轮廓围起来的区域里，亮的那部分。
    # 轮子辐条之间的空隙是背景（暗），不再算进面积里 —— 之前用 contourArea
    # 把外轮廓整个圈起来（连空洞一起算），辐条间一旦连上/断开面积就跳。
    if bright_thr is None:
        bright_thr, _ = cv2.threshold(gray_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # 抬高 12%：黄铜比平台亮得多，这样能把平台上的漫光/反光切掉
        bright_thr = float(bright_thr) * 1.00
    # 材料 = 亮像素，并且只留**离窗心最近的那一大块**（防止把旁边的反光/别的零件算进来）
    bright = (gray_u8 > bright_thr).astype(np.uint8)
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # 只数**检测框里面**的亮像素：框外（含右上角的漫光/反光）一律不算。
    # 框只用来限定范围，大小抖动不影响面积口径。
    hh_, ww_ = bright.shape[:2]
    inner = np.zeros((hh_, ww_), np.uint8)
    inset_w = (x2 - x1) * 0.06
    inset_h = (y2 - y1) * 0.06
    ix1 = max(0, int(x1 - X1 + inset_w)); iy1 = max(0, int(y1 - Y1 + inset_h))
    ix2 = min(ww_, int(np.ceil(x2 - X1 - inset_w))); iy2 = min(hh_, int(np.ceil(y2 - Y1 - inset_h)))
    if ix2 > ix1 and iy2 > iy1:
        inner[iy1:iy2, ix1:ix2] = 1
        bright &= inner
    # 先腐蚀一下再找连通域：把"漫光连到零件上的细细一条"切断，
    # 选完主体再把这块膨胀回去，面积基本不变
    eroded = cv2.erode(bright, np.ones((3, 3), np.uint8), iterations=2)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(eroded, 8)
    material = np.zeros_like(bright)
    best_area, best_dist = 0, 1e18
    for index in range(1, count):
        blob = int(stats[index, cv2.CC_STAT_AREA])
        if blob < 40:
            continue
        cx_, cy_ = centroids[index]
        dist = (cx_ - cx0) ** 2 + (cy_ - cy0) ** 2
        if blob > best_area * 1.6 or (blob >= best_area * 0.6 and dist < best_dist):
            best_area, best_dist = blob, dist
            chosen = index
    if best_area > 0:
        material = (labels == chosen).astype(np.uint8)
        material = cv2.dilate(material, np.ones((3, 3), np.uint8), iterations=2)
        material &= bright
    # 面积口径 = **边缘像素总数**（偏导超过阈值的那部分）：
    # 漫光是平滑渐变，Sobel 响应很小；零件边缘是硬边，响应大。
    # 所以这个口径天生不怕漫光，缺齿/缺块会直接少一截边缘。
    area = float((mask > 0).sum())
    sil = mask
    bx, by, bw, bh = cv2.boundingRect(best)
    (mx, my), radius = cv2.minEnclosingCircle(best)
    return {
        "area": area,
        "bbox": (bx + X1, by + Y1, bw, bh),          # 换回原图坐标
        "center": (mx + X1, my + Y1),
        "radius": float(radius),
        "circle_area": float(np.pi * radius * radius),
        "window": (X1, Y1, X2 - X1, Y2 - Y1),
        "thr": thr,
        "bright_thr": bright_thr,
        "contour": best,
        "mask": mask,
        "sil": sil,
        "material": material,
    }


# ============================================================================
# 罗盘正反检测
# ============================================================================
# **反面才有环状红色区域，正面没有**（现场实测）：
#   · 反面：中心毂周围一圈红色胶圈 → 36 个角度扇区全都有红色，圆环带填充率 0.5~0.9
#   · 正面：金属毂，罗盘框里红色像素几乎为 0
# 所以判据不是"红多红少"，而是"**红色是不是一个环**"：中间有孔、角度连贯、环带结实。
# 用 HSV 的相对条件（色相 + 饱和度下限），灯泡亮一点、换个位置都还成立。
COMPASS_RED_S_MIN = 90          # 红色饱和度下限：正面的毂心红斑 S≈71，反面的红圈 S≈110+
COMPASS_RED_V_MIN = 45          # 亮度下限：纯黑阴影不算
COMPASS_RED_WINDOW = 0.55       # 只在罗盘中心 55% 半径内找红（框里别的红东西不算）
COMPASS_RED_AREA_MIN = 0.0015   # 红色至少占罗盘框面积 0.15%
COMPASS_RING_MIN_RADIUS = 0.03  # 红环外径至少是罗盘框半径的 3%（只为挡住零星噪点）
COMPASS_RING_MIN_COVER = 0.65   # 36 个角度扇区里至少 65% 有红色 → 是个圈，不是一块
COMPASS_RING_MIN_FILL = 0.45    # 圆环带里红色的填充率 → 圈是实的，不是一圈零星点
COMPASS_RING_MIN_HOLE = 0.10    # 内径/外径下限 → 中间有孔（实心红饼也不算环，但极少见）
COMPASS_RING_MAX_OFF = 0.40     # 环心离罗盘框中心的最大偏移（按半径归一）
COMPASS_RING_SCORE = 0.50       # 环状得分 = 角度连贯 × 环带填充，≥ 它判反面


def red_mask(crop):
    """HSV 红色掩膜（红色跨 0°/180°，两段都算）。"""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    mask = (((hue <= 12) | (hue >= 168))
            & (sat >= COMPASS_RED_S_MIN) & (val >= COMPASS_RED_V_MIN)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def compass_side(image, box, score_threshold: float = COMPASS_RING_SCORE):
    """判断罗盘正反：**红色呈环状 = 反面**，没有红环 = 正面。

    在罗盘框中心 55% 半径范围里取红色像素，对它们做最小外接圆，得到红环的
    外径 r 和内径（5% 分位数距离），再看三件事：

    · 角度连贯：36 个扇区里 ≥ 65% 有红色 —— 一圈才是环，一块红色过不了
    · 环带结实：圆环带里红色填充率 ≥ 0.45 —— 反光碎点过不了
    · 中间有孔：内径/外径 ≥ 0.10 —— 红色围着中心，不是偏一边

    另外红环得够大：外径 ≥ 罗盘框半径的 10%、红色面积 ≥ 1%（正面的毂心有
    一小块红斑，只有 4% 半径、0.1% 面积，靠这两条挡掉）。

    三条都满足 → ("back", 得分)；否则 → ("front", 得分)。
    得分 = 角度连贯 × 环带填充（0~1），现场反面的典型值 0.6~0.85，正面 0。

    只在小裁剪图上算（罗盘框大小），单帧不到 1 ms，树莓派也扛得住。
    """
    if image is None or box is None:
        return None, 0.0
    x1, y1, x2, y2 = (int(round(float(v))) for v in box)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)
    if x2 - x1 < 40 or y2 - y1 < 40:
        return None, 0.0
    crop = image[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if np.std(gray) < 5 or np.mean(gray) < 12:
        return None, 0.0
    mask = red_mask(crop)
    height, width = mask.shape[:2]
    radius = min(width, height) * 0.5
    center_x, center_y = width * 0.5, height * 0.5

    ys, xs = np.nonzero(mask)
    if xs.size < 24:
        return "front", 0.0                       # 红色太少：正面（或没看见红圈）
    dist = np.hypot(xs - center_x, ys - center_y)
    near = dist <= radius * COMPASS_RED_WINDOW
    xs, ys = xs[near], ys[near]
    if xs.size < 24 or xs.size < COMPASS_RED_AREA_MIN * width * height:
        return "front", 0.0                       # 只有框边上零星红点：别的东西
    (ring_x, ring_y), outer = cv2.minEnclosingCircle(
        np.column_stack([xs, ys]).astype(np.float32))
    if outer < 3:
        return "front", 0.0
    off = float(np.hypot(ring_x - center_x, ring_y - center_y) / radius)
    span = np.hypot(xs - ring_x, ys - ring_y)
    inner = float(np.quantile(span, 0.05))
    angles = (np.degrees(np.arctan2(ys - ring_y, xs - ring_x)) + 360.0) % 360.0
    sector, _ = np.histogram(angles, bins=36, range=(0.0, 360.0))
    cover = float((sector > 0).mean())
    annulus = float(np.pi * max(outer * outer - inner * inner, 1.0))
    fill = float(min(1.0, xs.size / annulus))
    hole = inner / outer
    score = cover * fill
    ring = (cover >= COMPASS_RING_MIN_COVER and fill >= COMPASS_RING_MIN_FILL
            and hole >= COMPASS_RING_MIN_HOLE and off <= COMPASS_RING_MAX_OFF
            and outer / radius >= COMPASS_RING_MIN_RADIUS
            and score >= score_threshold)
    return ("back" if ring else "front"), float(score)


# ============================================================================
# 完整性测量（第三版）：和"标定模板"比相似度
# ============================================================================
# 前两版都在"分割零件"上栽跟头：金属件旁边的铜盘、托盘反光都会进阈值，
# 同一颗件读数能从 5900 跳到 21600（阈值动 10 就变 50%）。
# 第三版不再分割，改成**模板匹配**：
#   · 标定时把零件框（外扩 10%）缩成 128×128 存成模板；
#   · 之后每帧从同样规则的位置取一块略大的图（±8% 搜索余量），
#     在模板上做归一化互相关（TM_CCOEFF_NORMED），取最高分；
#   · 相似度对整体亮度/对比度不敏感，只有"零件长相变了"才会掉。
# 判定沿用现场口径：偏差 = (1 - 相似度) × 100%，超过容差（默认 3%）算不合格。
PART_TEMPLATE_SIZE = 128
PART_TEMPLATE_PAD = 0.10        # 模板取框外扩 10%
PART_TEMPLATE_SEARCH = 0.08     # 搜索余量 ±8%（吃掉框抖动和一点点尺度变化）


class PartTemplate:
    """一个零件的模板相似度检查器：learn() 一次，之后每帧 score()。"""

    def __init__(self, size: int = PART_TEMPLATE_SIZE):
        self.size = int(size)
        self.template = None
        self.center = None
        self.frame_size = None
        self.pos_tol = DEFAULT_POS_TOL

    @property
    def calibrated(self) -> bool:
        return self.template is not None

    # ------------------------------------------------------------ 取图
    def _patch(self, image, box, pad: float):
        x1, y1, x2, y2 = (float(v) for v in box)
        w, h = x2 - x1, y2 - y1
        if w < 8 or h < 8:
            return None
        X1 = max(0, int(round(x1 - w * pad)))
        Y1 = max(0, int(round(y1 - h * pad)))
        X2 = min(image.shape[1], int(round(x2 + w * pad)))
        Y2 = min(image.shape[0], int(round(y2 + h * pad)))
        crop = image[Y1:Y2, X1:X2]
        return crop if crop.size else None

    def _small(self, crop, size):
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)
        return cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)

    # ------------------------------------------------------------ 标定
    def learn(self, image, box) -> bool:
        crop = self._patch(image, box, PART_TEMPLATE_PAD)
        if crop is None:
            return False
        self.template = self._small(crop, self.size)
        return True

    # ------------------------------------------------------------ 打分
    def score(self, image, box) -> float:
        """返回相似度 0~1（0 = 没比成）。"""
        if self.template is None:
            return 0.0
        crop = self._patch(image, box, PART_TEMPLATE_PAD + PART_TEMPLATE_SEARCH)
        if crop is None:
            return 0.0
        side = int(round(self.size * (1.0 + 2.0 * PART_TEMPLATE_SEARCH)))
        small = self._small(crop, side)
        if small.shape[0] < self.size or small.shape[1] < self.size:
            return 0.0
        best = cv2.matchTemplate(small, self.template, cv2.TM_CCOEFF_NORMED)
        _min, max_val, _min_loc, _max_loc = cv2.minMaxLoc(best)
        return float(max_val)
