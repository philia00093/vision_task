#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""屏幕级 HUD（画在 1024×600 的 framebuffer 上，不是画在 1280×960 的画面上）。

为什么单独一层
--------------
以前所有叠加都画在 1280×960 的画面上，再由 framebuffer 整体缩到 800×600：
字被缩小 0.62 倍，12px 的中文基本糊成一团。

现在改成：画面缩进左边一块区域，HUD 直接按屏幕分辨率（1024×600）画，
字可以放大到 30px 还清晰，边框也只是一条 1px 的线。

布局（宽 W、高 H，单位屏幕像素）：
    ┌───────────────────────────────┬──────────┐
    │                               │  STATUS  │
    │        画面（缩到 4:3）        │  工位     │
    │                               │  步骤     │
    │                               │  罗盘     │
    │                               │  完整性   │
    ├───────────────────────────────┴──────────┤
    │ 进行步骤  step1   ① ② ③ ④      [按钮]     │
    └──────────────────────────────────────────┘

配色：只用蓝白（青 + 白 + 灰），不用红绿黄，保持"仪表盘"的感觉。
"""

from __future__ import annotations

import cv2

# 纯白底 + 黑字（BGR）
BG = (255, 255, 255)          # 整屏底色：纯白
PANEL = BG
CYAN = (192, 101, 21)         # 深蓝：边框/强调（白底上才看得清）
WHITE = (10, 10, 10)          # 主文字：黑
DIM = (90, 90, 90)            # 次要文字：深灰
LINE = (200, 200, 200)        # 分隔线：浅灰


def layout(width: int, height: int) -> dict:
    """算出画面区、右侧面板、底部条、按钮的矩形（屏幕坐标）。"""
    left = 14
    top = 12
    gap = 12
    panel_w = 236
    bottom_h = 92
    video_w = width - panel_w - gap * 3 - left
    video_h = height - bottom_h - gap * 2 - top
    video = (left, top, video_w, video_h)
    panel = (left + video_w + gap, top, panel_w, video_h)
    bottom = (left, top + video_h + gap, width - left * 2, bottom_h)
    button_h = 58
    # 从右往左排：结束结算 / 重置标定 / 开始装配
    rec_w, judge_w, finish_w, reset_w, start_w = 80, 68, 74, 78, 84
    x_right = bottom[0] + bottom[2] - 8
    y_btn = bottom[1] + (bottom[3] - button_h) // 2
    button_record = (x_right - rec_w, y_btn, rec_w, button_h)
    button_judge = (button_record[0] - judge_w - 6, y_btn, judge_w, button_h)
    button_finish = (button_judge[0] - finish_w - 6, y_btn, finish_w, button_h)
    button_reset = (button_finish[0] - reset_w - 6, y_btn, reset_w, button_h)
    button_start = (button_reset[0] - start_w - 6, y_btn, start_w, button_h)
    button = button_start
    return {"video": video, "panel": panel, "bottom": bottom,
            "button": button, "button_reset": button_reset,
            "button_start": button_start, "button_finish": button_finish,
            "button_judge": button_judge, "button_record": button_record}


def _chip(canvas, text, x, y, color, font, right=False, pad=8, bg=None):
    """深底文字块（直接画在屏幕上）；right=True 时 x 是右边缘。"""
    from edge.drawing import draw_text_box       # 复用带缓存的中文渲染
    return draw_text_box(canvas, text, x, y, color, font=font, right=right,
                         pad=pad, bg=bg if bg is not None else PANEL)


def _bracket(canvas, rect, color=CYAN, size=12, thick=1):
    x, y, w, h = rect
    x2, y2 = x + w, y + h
    for (px, py, dx, dy) in ((x, y, 1, 1), (x2, y, -1, 1), (x, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(canvas, (px, py), (px + dx * size, py), color, thick, cv2.LINE_AA)
        cv2.line(canvas, (px, py), (px, py + dy * size), color, thick, cv2.LINE_AA)


def draw(canvas, info: dict, font_big=None, font_small=None) -> None:
    """在整块屏幕画布上画 HUD。info 里的字段见 app.py 的 hud 字典。"""
    if canvas is None or canvas.size == 0:
        return
    height, width = canvas.shape[:2]
    lay = layout(width, height)
    vx, vy, vw, vh = lay["video"]
    px, py, pw, ph = lay["panel"]
    bx, by, bw, bh = lay["bottom"]
    btn = lay["button"]

    # 画面外框：一条蓝白细线
    cv2.rectangle(canvas, (vx - 1, vy - 1), (vx + vw + 1, vy + vh + 1), CYAN, 1, cv2.LINE_AA)

    # ---------------- 右侧面板 ----------------
    cv2.rectangle(canvas, (px, py), (px + pw, py + ph), PANEL, -1)
    cv2.rectangle(canvas, (px, py), (px + pw, py + ph), LINE, 1, cv2.LINE_AA)
    _bracket(canvas, (px, py, pw, ph))
    cv2.putText(canvas, "STATUS", (px + 12, py + 24), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, CYAN, 1, cv2.LINE_AA)
    cv2.line(canvas, (px + 10, py + 32), (px + pw - 10, py + 32), LINE, 1, cv2.LINE_AA)
    rows = info.get("rows") or []
    row_h = min(66, max(34, (ph - 92) // max(len(rows), 1)))
    ry = py + 42
    for name, value in rows:
        _chip(canvas, name, px + 12, ry + 4, DIM, font_small, bg=PANEL)
        _chip(canvas, value, px + pw - 12, ry + 2, WHITE, font_small, right=True, bg=PANEL)
        ry += row_h

    footer = info.get("footer") or ""
    if footer:
        cv2.line(canvas, (px + 10, py + ph - 34), (px + pw - 10, py + ph - 34),
                 LINE, 1, cv2.LINE_AA)
        cv2.putText(canvas, footer, (px + 12, py + ph - 12), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, DIM, 1, cv2.LINE_AA)

    # ---------------- 底部条 ----------------
    cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), PANEL, -1)
    cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), LINE, 1, cv2.LINE_AA)
    cv2.line(canvas, (bx, by), (bx + bw, by), CYAN, 1, cv2.LINE_AA)
    _chip(canvas, "进行步骤", bx + 12, by + 8, DIM, font_small, bg=PANEL)
    # 完整性判定贴在底部条中间（画面里不再压徽章）
    verdict = info.get("verdict")
    if verdict:
        from edge.drawing import _measure_label as _ml
        text = f"完整性 {verdict}"
        tw = _ml(text, font_small)[0]
        vx0, vy0 = bx + 306, by + 26
        cv2.rectangle(canvas, (vx0 - 6, vy0 - 4), (vx0 + tw + 6, vy0 + 34),
                      PANEL, -1)
        cv2.rectangle(canvas, (vx0 - 6, vy0 - 4), (vx0 + tw + 6, vy0 + 34),
                      CYAN, 1, cv2.LINE_AA)
        _chip(canvas, text, vx0, vy0, WHITE, font_small, bg=PANEL)
    _chip(canvas, info.get("step") or "待识别", bx + 108, by + 30, WHITE,
          font_big, bg=PANEL)
    done = int(info.get("done", 0))
    for index in range(4):
        cx_ = bx + 208 + index * 24
        cy_ = by + bh // 2 + 6
        if index < done:
            cv2.circle(canvas, (cx_, cy_), 8, CYAN, 2, cv2.LINE_AA)
            cv2.circle(canvas, (cx_, cy_), 3, CYAN, -1, cv2.LINE_AA)
        elif index == done:
            cv2.circle(canvas, (cx_, cy_), 8, WHITE, 2, cv2.LINE_AA)
        else:
            cv2.circle(canvas, (cx_, cy_), 8, LINE, 1, cv2.LINE_AA)
        cv2.putText(canvas, str(index), (cx_ - 3, cy_ - 13), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, DIM, 1, cv2.LINE_AA)

    # ---------------- 底部三个按钮 ----------------
    from edge.drawing import _measure_label as _ml2

    def _small_button(rect, label, active):
        x0, y0, w0, h0 = rect
        if w0 <= 0:
            return
        cv2.rectangle(canvas, (x0, y0), (x0 + w0, y0 + h0), PANEL, -1)
        cv2.rectangle(canvas, (x0, y0), (x0 + w0, y0 + h0),
                      CYAN if active else LINE, 2 if active else 1, cv2.LINE_AA)
        lw = _ml2(label, font_small)[0]
        _chip(canvas, label, x0 + (w0 + lw) // 2, y0 + (h0 - 30) // 2,
              WHITE if active else DIM, font_small, right=True, bg=PANEL)

    running = info.get("btn_state") == "running"
    _small_button(info.get("start_rect"), "计圈" if running else "开始", not running)
    _small_button(info.get("reset_rect"), "标定", True)
    _small_button(info.get("finish_rect"), "结束", running)
    _small_button(info.get("judge_rect"), "判定", True)
    recording = bool(info.get("recording"))
    _small_button(info.get("record_rect"), "停止" if recording else "录制", recording)
