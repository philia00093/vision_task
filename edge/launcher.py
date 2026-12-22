#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""开机选择页：树莓派启动的第一个画面，选「云端」还是「本地」，然后跑对应的程序。

为什么要有这一页
----------------
顶部零件红点计圈有两种跑法，现场要能自己选：
  · 云端：红点计圈在电脑端算（原有那套 server/top_spin.py）
  · 本地：红点计圈在树莓派端侧直接算（edge/top_spin_edge.py，0.1 ms/帧）

启动脚本先跑这个页面，用户点一下按钮，再把选到的模式（--top-mode server|edge）
传给真正的识别程序；同时也顺手告诉电脑端（GET /mode?top=…），两边保持一致。

退出码
------
· 0：用户选了（模式写在 /tmp/edge_top_mode）
· 3：没触摸屏/超时，退回默认（云端）

页面画在 framebuffer 上（1024×600），用同一套触摸读取（/dev/input/event0）。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge.drawing import draw_text_box, load_cjk_font          # noqa: E402
from edge.framebuffer import FbWriter                          # noqa: E402
from edge.touch import TouchReader                             # noqa: E402

BG = (255, 255, 255)
CYAN = (192, 101, 21)
BLACK = (10, 10, 10)
DIM = (90, 90, 90)
LINE = (200, 200, 200)
MODE_FILE = "/tmp/edge_top_mode"


def build_page(width: int, height: int):
    """画一页：标题 + 两个大按钮。返回 (BGR图, {模式: 矩形})。"""
    page = np.full((height, width, 3), BG, np.uint8)
    cv2.rectangle(page, (0, 0), (width - 1, height - 1), LINE, 2)
    font_title = load_cjk_font(46)
    font_btn = load_cjk_font(40)
    font_sub = load_cjk_font(24)

    title = "装配工位 · 顶部红点计圈"
    tw = _text_width(title, font_title)
    draw_text_box(page, title, (width + tw) // 2, 74, CYAN, font=font_title,
                  right=True, pad=0, bg=BG)

    w, h = 380, 250
    top = 170
    left = (width - w * 2 - 60) // 2
    rects = {"server": (left, top, w, h), "edge": (left + w + 60, top, w, h)}

    def card(rect, name, desc, mode):
        x, y, cw, ch = rect
        cv2.rectangle(page, (x, y), (x + cw, y + ch), BG, -1)
        cv2.rectangle(page, (x, y), (x + cw, y + ch), CYAN, 3)
        cw_name = _text_width(name, font_btn)
        draw_text_box(page, name, x + (cw + cw_name) // 2, y + 40, BLACK,
                      font=font_btn, right=True, pad=0, bg=BG)
        cw_desc = _text_width(desc, font_sub)
        draw_text_box(page, desc, x + (cw + cw_desc) // 2, y + 130, DIM,
                      font=font_sub, right=True, pad=0, bg=BG)
        tip = "电脑端算（原方式）" if mode == "server" else "树莓派直接算"
        cw_tip = _text_width(tip, font_sub)
        draw_text_box(page, tip, x + (cw + cw_tip) // 2, y + 180, DIM,
                      font=font_sub, right=True, pad=0, bg=BG)

    card(rects["server"], "云端", "识别服务器算", "server")
    card(rects["edge"], "本地", "树莓派端侧算", "edge")

    foot = "点一下按钮开始（触摸屏）"
    fw = _text_width(foot, font_sub)
    draw_text_box(page, foot, (width + fw) // 2, height - 60, DIM,
                  font=font_sub, right=True, pad=0, bg=BG)
    return page, rects


def _text_width(text: str, font) -> int:
    try:
        from PIL import Image, ImageDraw
        probe = Image.new("RGB", (8, 8))
        left, top, right, bottom = ImageDraw.Draw(probe).textbbox((0, 0), text, font=font)
        return max(1, right - left)
    except Exception:
        return len(text) * 20


def _show_starting(fb, width: int, height: int, mode: str) -> None:
    """点完之后先换一屏，告诉用户已经点到了、正在启动哪个程序。"""
    page = np.full((height, width, 3), BG, np.uint8)
    cv2.rectangle(page, (0, 0), (width - 1, height - 1), LINE, 2)
    font_big = load_cjk_font(44)
    font_sub = load_cjk_font(24)
    text = "正在启动 · 云端（电脑端算）" if mode == "server" else "正在启动 · 本地（树莓派算）"
    tw = _text_width(text, font_big)
    draw_text_box(page, text, (width + tw) // 2, height // 2 - 40, CYAN,
                  font=font_big, right=True, pad=0, bg=BG)
    sub = "连接识别服务…" if mode == "server" else "离线运行，不连服务器"
    sw = _text_width(sub, font_sub)
    draw_text_box(page, sub, (width + sw) // 2, height // 2 + 40, DIM,
                  font=font_sub, right=True, pad=0, bg=BG)
    fb.show(page)


def notify_server(server: str, mode: str) -> None:
    """顺手告诉电脑端当前模式（失败无所谓，识别程序还会再同步一次）。"""
    if not server:
        return
    try:
        import urllib.request as _ur
        url = server.rstrip("/") + f"/mode?top={mode}"
        _ur.urlopen(url, timeout=2).read()
    except Exception:
        pass


def main() -> int:
    parser = argparse.ArgumentParser(description="开机选择页：云端 / 本地")
    parser.add_argument("--fb", default="/dev/fb0")
    parser.add_argument("--touch", default="/dev/input/event0")
    parser.add_argument("--server", default="", help="识别服务地址，选完顺手通知 /mode")
    parser.add_argument("--default", choices=("server", "edge"), default="server")
    parser.add_argument("--timeout", type=float, default=0.0, help="0=一直等用户点")
    parser.add_argument("--no-touch", action="store_true", help="不看触摸屏，直接选默认")
    args = parser.parse_args()

    fb = FbWriter(args.fb, mode="fit")
    width, height = fb.width, fb.height
    page, rects = build_page(width, height)
    fb.show(page)

    mode = args.default
    if not args.no_touch:
        touch = TouchReader(args.touch, width, height)
        started = time.time()
        picked = None
        if touch.start():
            print(f"[选择页] 等待点击（触摸屏 {args.touch}）", flush=True)
            while True:
                for tx, ty, pressed in touch.poll():
                    print(f"[选择页] 触摸 {tx},{ty} {'按下' if pressed else '抬起'}",
                          flush=True)
                    if not pressed:
                        continue
                    for name, (x, y, w, h) in rects.items():
                        if x <= tx <= x + w and y <= ty <= y + h:
                            picked = name
                            break
                    if picked:
                        break
                if picked:
                    break
                if args.timeout > 0 and time.time() - started >= args.timeout:
                    break
                time.sleep(0.03)
            touch.close()
        else:
            print(f"[选择页] 没有触摸屏（{touch.error}），用默认 {args.default}", flush=True)
        if picked:
            mode = picked
    Path(MODE_FILE).write_text(mode, encoding="utf-8")
    # 立刻换一屏"正在启动"，别让用户对着原页面等（服务端发现要几秒）
    _show_starting(fb, width, height, mode)
    if mode == "server":              # 选本地就完全不碰服务器（无依赖）
        notify_server(args.server, mode)
    fb.close()
    print(f"[选择页] 已选：{'本地（树莓派算）' if mode == 'edge' else '云端（电脑算）'}"
          f" → {MODE_FILE}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
