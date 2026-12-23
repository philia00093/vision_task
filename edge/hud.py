"""装配工位屏幕。坐标使用 1024×600 设计尺寸，绘制与触摸共享布局。"""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from edge.drawing import load_cjk_font


def rgb(value):
    return tuple(bytes.fromhex(value)[::-1])


BG = rgb("0C121B")
PANEL = rgb("161F2C")
KEY = rgb("233144")
LINE = rgb("314055")
WHITE = rgb("F1F6FC")
DIM = rgb("A8B8CC")
CYAN = rgb("52E0C0")
GLOW = rgb("133938")
BLUE = rgb("89BAFF")
AMBER = rgb("FFC675")
RED = rgb("FF8585")
DANGER = rgb("482930")
AA = cv2.LINE_AA
STEPS = ("底座", "支撑杆", "罗盘", "顶盖")
PART_NAMES = dict(zip(("base", "support", "compass", "top"), STEPS))

# 录制和退出与装配操作分开，避免操作中误触。
RECTS = {
    "video": (16, 64, 608, 456),
    "panel": (640, 64, 368, 456),
    "bottom": (16, 536, 992, 52),
    "button_record": (790, 8, 108, 44),
    "button_exit": (910, 8, 98, 44),
    "top_cloud": (835, 167, 76, 42),
    "top_local": (913, 167, 76, 42),
    "button_reset": (16, 536, 129, 52),
    "button_qc": (155, 536, 165, 52),
    "button_start": (338, 536, 169, 52),
    "button_finish": (517, 536, 169, 52),
    "button_judge": (704, 536, 169, 52),
    "button_reset_all": (883, 536, 125, 52),
}


def rect_for(rect, width, height):
    x, y, w, h = rect
    return (
        round(x * width / 1024),
        round(y * height / 600),
        round(w * width / 1024),
        round(h * height / 600),
    )


def layout(width, height):
    result = {k: rect_for(v, width, height) for k, v in RECTS.items()}
    result["button"] = result["button_start"]
    return result


@lru_cache(maxsize=40)
def _font(size, bold):
    if bold:
        for path in (
            "C:/Windows/Fonts/msyhbd.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        ):
            if Path(path).is_file():
                try:
                    from PIL import ImageFont

                    return ImageFont.truetype(path, size)
                except (ImportError, OSError):
                    pass
    return load_cjk_font(size)


@lru_cache(maxsize=320)
def _label(value, size, color, bg, bold):
    """只光栅化变化的字符串，避免每帧重绘整屏中文。"""
    font = _font(size, bold)
    if font is None:
        value = value.encode("ascii", "replace").decode()
        scale = size / 34
        (w, h), base = cv2.getTextSize(value, 0, scale, 1)
        patch = np.full((h + base + 2, w + 2, 3), bg, np.uint8)
        cv2.putText(patch, value, (1, h), 0, scale, color, 1, AA)
        return patch
    from PIL import Image, ImageDraw

    box = font.getbbox(value)
    left, top, right, bottom = box
    tile = Image.new("RGB", (right - left, bottom - top), bg[::-1])
    ImageDraw.Draw(tile).text((-left, -top), value, font=font, fill=color[::-1])
    return cv2.cvtColor(np.asarray(tile), cv2.COLOR_RGB2BGR)


def hit_test(layout_rects, x, y):
    for key, (left, top, width, height) in layout_rects.items():
        if (
            key.startswith(("button_", "top_"))
            and left <= x < left + width
            and top <= y < top + height
        ):
            return key
    return None


class UI:
    def __init__(self, canvas):
        self.a = canvas
        self.h, self.w = canvas.shape[:2]
        self.s = min(self.w / 1024, self.h / 600)

    def pt(self, x, y):
        return round(x * self.w / 1024), round(y * self.h / 600)

    def text(self, value, x, y, size=18, color=WHITE, bg=BG, align="left", bold=False, limit=0):
        if not value:
            return
        tile = _label(str(value), max(10, round(size * self.s)), color, bg, bold)
        h, w = tile.shape[:2]
        max_w = self.pt(limit, 0)[0]
        if max_w and w > max_w:
            h = max(1, round(h * max_w / w))
            tile = cv2.resize(tile, (max_w, h), interpolation=cv2.INTER_AREA)
            w = max_w
        x, y = self.pt(x, y)
        x -= w if align == "right" else w // 2 if align == "center" else 0
        x, y = max(0, min(x, self.w - w)), max(0, min(y - h // 2, self.h - h))
        self.a[y : y + h, x : x + w] = tile

    def line(self, x, y, u, v, color=LINE, weight=1):
        cv2.line(self.a, self.pt(x, y), self.pt(u, v), color, max(1, round(weight * self.s)), AA)

    def dot(self, x, y, r, color, width=-1):
        cv2.circle(self.a, self.pt(x, y), max(1, round(r * self.s)), color, width, AA)

    def box(self, rect, color, radius=9):
        x, y, w, h = rect_for(rect, self.w, self.h)
        r = min(round(self.s * radius), w // 2, h // 2)
        if r <= 1:
            self.a[y : y + h, x : x + w] = color
            return
        u, v = x + w - 1, y + h - 1
        for a in (x + r, u - r):
            for b in (y + r, v - r):
                cv2.circle(self.a, (a, b), r, color, -1, AA)
        self.a[y + r : y + h - r, x : x + w] = color
        self.a[y : y + h, x + r : x + w - r] = color

    def icon(self, name, x, y, color):
        def line(a, b, c, d):
            self.line(x + a, y + b, x + c, y + d, color, 2)

        if name in ("focus", "logo"):
            for i in (-1, 1):
                for j in (-1, 1):
                    line(10 * i, 5 * j, 10 * i, 10 * j)
                    line(10 * i, 10 * j, 5 * i, 10 * j)
            self.dot(x, y, 4, color, 2)
        elif name == "play":
            pts = np.array(
                [self.pt(x - 6, y - 9), self.pt(x + 9, y), self.pt(x - 6, y + 9)], np.int32
            )
            cv2.fillConvexPoly(self.a, pts, color, AA)
        elif name == "stop":
            self.box((x - 8, y - 8, 16, 16), color, 3)
        elif name == "record":
            self.dot(x, y, 9, color, 1)
            self.dot(x, y, 5, color)
        elif name == "exit":
            line(-2, -9, -9, -9)
            line(-9, -9, -9, 9)
            line(-9, 9, -2, 9)
            line(-4, 0, 10, 0)
            line(5, -5, 10, 0)
            line(5, 5, 10, 0)
        elif name == "reset":
            r = max(2, round(9 * self.s))
            cv2.ellipse(self.a, self.pt(x, y), (r, r), 0, 205, 505, color, 2, AA)
            line(-9, -10, -9, -3)
            line(-9, -3, -2, -3)
        elif name == "lock":
            self.dot(x, y - 4, 6, color, 2)
            self.box((x - 9, y - 2, 18, 13), color, 3)
        elif name == "check":
            self.dot(x, y, 10, color, 2)
            line(-5, 0, -1, 4)
            line(-1, 4, 5, -4)
        elif name == "arrow":
            line(-10, 0, 10, 0)
            line(3, -7, 10, 0)
            line(3, 7, 10, 0)

    def button(self, rect, label, icon, bg=KEY, fg=WHITE):
        self.box(rect, bg)
        x, y, w, h = rect
        size = 19 if h >= 48 else 17
        cx, cy = x + w / 2, y + h / 2
        self.icon(icon, cx - size * len(label) / 2 - 6, cy, fg)
        self.text(label, cx + 16, cy, size, fg, bg, "center", limit=w - 39)

    def brand(self, name="装配检测"):
        self.box((16, 12, 36, 36), CYAN, 10)
        self.icon("logo", 34, 30, BG)
        self.text(name, 66, 30, 23, WHITE, BG, bold=True)


def _steps(ui, step):
    key = str(step).lower().replace("_", "")
    active = {f"step{i}": i for i in range(4)}.get(key, -1)
    if key == "complete":
        active = 3
    ui.box((640, 64, 368, 89), PANEL, 12)
    for i, label in enumerate(STEPS):
        x = 692 + i * 88
        if i:
            ui.line(x - 66, 94, x - 22, 94, CYAN if i <= active else LINE, 2)
        fg = CYAN if i <= active else DIM
        if i == active:
            ui.dot(x, 94, 16, CYAN)
            ui.text(str(i), x, 94, 17, BG, CYAN, "center", True)
        elif i < active:
            ui.icon("check", x, 94, CYAN)
        else:
            ui.dot(x, 94, 14, LINE, 2)
            ui.text(str(i), x, 94, 16, DIM, PANEL, "center")
        ui.text(label, x, 131, 17, fg, PANEL, "center")


def _meter(ui, y, name, turns, target, color, hint=""):
    ui.text(name, 660, y, 18, WHITE, PANEL)
    if hint:
        ui.text(hint, 988, y, 18, DIM, PANEL, "right")
    else:
        ui.text(f"{turns:.2f}", 908, y, 29, color, PANEL, "right", True, limit=119)
        ui.text(f"/ {target:g} 圈", 988, y + 2, 16, DIM, PANEL, "right", limit=72)
    ui.box((660, y + 24, 328, 7), LINE, 4)
    length = round(328 * max(0, min(1, turns / max(target, 0.001))))
    if length:
        ui.box((660, y + 24, length, 7), color, 4)


def draw(canvas, info, font_big=None, font_small=None):
    if canvas is None or not canvas.size:
        return
    ui = UI(canvas)
    data = dict(info.get("rows", []))
    ui.brand()
    ui.line(184, 18, 184, 42)
    ui.dot(206, 30, 4, CYAN)
    ui.text(data.get("工位", "待识别"), 219, 30, 17, DIM, limit=205)
    ui.text(info.get("footer", ""), 765, 30, 15, DIM, align="right", limit=303)
    rec = info.get("recording")
    ui.button(
        RECTS["button_record"],
        "停止" if rec else "录制",
        "record",
        DANGER if rec else PANEL,
        RED if rec else WHITE,
    )
    ui.button(RECTS["button_exit"], "退出", "exit", PANEL, DIM)
    _steps(ui, data.get("步骤", info.get("step")))
    ui.box((640, 163, 368, 192), PANEL, 12)
    ui.text("顶盖计圈方式", 660, 188, 16, DIM, PANEL)
    for mode, key, name in [("server", "top_cloud", "云端"), ("edge", "top_local", "本地")]:
        if mode == "server" and not info.get("can_switch", True):
            continue
        on = info.get("top_mode") == mode
        ui.box(RECTS[key], GLOW if on else KEY, 8)
        ui.text(
            name, RECTS[key][0] + 38, 188, 17, CYAN if on else DIM, GLOW if on else KEY, "center"
        )
    state = info.get("btn_state", "idle")
    rod_color = RED if state == "ng" else CYAN
    rod_label = "支撑杆" if "仅参考" not in data else "支撑杆估算"
    _meter(
        ui,
        237,
        rod_label,
        info.get("rod_turns", 0),
        info.get("rod_target", 4.5),
        rod_color,
        "待开始" if state == "idle" else "",
    )
    _meter(
        ui,
        304,
        "顶盖",
        info.get("top_turns") or 0,
        info.get("top_target") or 2,
        BLUE,
        "等待云端" if data.get("顶部计圈") == "等待云端" else "",
    )
    ui.box((640, 365, 368, 155), PANEL, 12)
    for y, key in [(391, "完整性"), (438, "罗盘")]:
        value = data.get(key, "—")
        color = (
            RED
            if ("不合格" in value or value == "装反")
            else (CYAN if ("合格" in value or value == "正面") else AMBER if value != "—" else DIM)
        )
        ui.text("罗盘朝向" if key == "罗盘" else key, 660, y, 18, DIM, PANEL)
        ui.text(value, 988, y, 18, color, PANEL, "right", limit=220)
    ui.line(660, 415, 988, 415)
    verdict = data.get("判定", "待判定")
    fill, color = {"合格": (GLOW, CYAN), "不合格": (DANGER, RED)}.get(verdict, (KEY, DIM))
    ui.box((650, 463, 348, 47), fill, 8)
    ui.text("检测结果", 662, 486, 17, WHITE, fill)
    ui.text(verdict, 986, 486, 21, color, fill, "right", True)
    running = state == "running"
    action = info.get("action")
    if action is None:
        action = "finish" if running else "start" if state != "ok" else "judge"
    if info.get("guide"):
        ui.text(info["guide"], 485, 30, 16, CYAN, align="center", limit=275)
    for key, label, icon in (
        ("reset", "标定", "focus"),
        ("qc", "锁定质检", "lock"),
        ("start", "计圈中" if running else "开始计圈", "play"),
        ("finish", "结束计圈", "stop"),
        ("judge", "判定", "check"),
        ("reset_all", "重置", "reset"),
    ):
        active = key == action
        ui.button(
            RECTS["button_" + key], label, icon, CYAN if active else KEY, BG if active else WHITE
        )


def guidance(check, locked, screw, ready, side, top_done, verdict):
    """只控制提示与高亮，检测判定由 app 负责。"""
    if verdict == "合格":
        return "reset_all", "换件前请重置"
    if screw.running:
        if not ready:
            return "", "计圈暂停，请检查零件位置"
        if screw.turns + 1e-9 >= screw.min_turns:
            return "finish", "已达目标，请结束计圈"
        return "", "正在计圈"
    if check is not None and locked is None:
        if check.calibrating:
            return "", "请保持标准件静止"
        if not check.calibrated:
            return "reset", "放置标准件后标定"
        if check.ok is None:
            return "", "请将罗盘放在物料区"
        return "qc", "请锁定完整性结果"
    if locked is not None and not locked[0]:
        return "reset_all", "完整性异常，请检查零件"
    if screw.state != "ok":
        if ready:
            return "start", "请开始支撑杆计圈"
        return "", "请放好底座并取出支撑杆"
    if not side or side[0] != "front":
        return "", "请检查罗盘朝向"
    if not top_done:
        return "", "请安装并拧紧顶盖"
    return "judge", "请确认装配步骤" if verdict else "请确认装配结果"
