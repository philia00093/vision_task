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

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge import hud
from edge.framebuffer import FbWriter, WindowScreen  # noqa: E402
from edge.touch import TouchReader  # noqa: E402

MODE_FILE = "/tmp/edge_top_mode"


def _hardware(ui, x, y, cloud, color):
    """等距线稿。云端为三层服务器，本地为引脚芯片。"""

    def outline(points):
        for a, b in zip(points, points[1:]):
            ui.line(x + a[0], y + a[1], x + b[0], y + b[1], color, 2)

    def tile(d, w):
        h = w / 2
        outline([(-w, d), (0, d - h), (w, d), (0, d + h), (-w, d)])

    if cloud:
        for d in (38, 19, 0):
            outline([(-52, d), (-52, d + 7), (0, d + 33), (52, d + 7), (52, d)])
            ui.dot(x - 39, y + d + 10, 2, color)
            ui.dot(x - 30, y + d + 14, 2, color)
        tile(0, 52)
        outline([(0, 26), (0, 33)])
    else:
        tile(16, 51)
        tile(16, 28)
        outline([(-51, 16), (-51, 27), (0, 53), (51, 27), (51, 16)])
        for i in range(5):
            u = 9 + i * 9
            for sign in (-1, 1):
                outline([(sign * u, 53 - u / 2), (sign * (u + 12), 59 - u / 2)])
                outline([(sign * u, -10 + u / 2), (sign * (u + 12), -16 + u / 2)])
        ui.dot(x - 17, y + 16, 3, color)


def build_page(width, height):
    page = np.full((height, width, 3), hud.BG, np.uint8)
    ui = hud.UI(page)
    ui.brand()
    ui.line(16, 63, 1008, 63)
    ui.text("选择识别模式", 64, 135, 36, hud.WHITE, bold=True)
    ui.text("根据工位网络和设备选择运行方式", 65, 184, 19, hud.DIM)
    rects = {}
    for i, (mode, title, desc, tag, color, fill) in enumerate(
        [
            ("server", "云端识别", "由电脑运行识别模型", "需要连接服务器", hud.CYAN, hud.GLOW),
            ("edge", "本地识别", "由树莓派运行识别模型", "支持离线运行", hud.BLUE, hud.KEY),
        ]
    ):
        x = 64 + 460 * i
        rect = (x, 231, 436, 274)
        rects[mode] = hud.rect_for(rect, width, height)
        ui.box(rect, hud.PANEL, 18)
        ui.box((x + 26, 258, 156, 36), fill, 8)
        ui.text(tag, x + 104, 276, 16, color, fill, "center")
        _hardware(ui, x + 344, 296, mode == "server", color)
        ui.text(title, x + 26, 346, 30, hud.WHITE, hud.PANEL, bold=True)
        ui.text(desc, x + 26, 391, 18, hud.DIM, hud.PANEL)
        ui.line(x + 26, 430, x + 410, 430)
        ui.text("进入工位", x + 26, 467, 20, color, hud.PANEL)
        ui.icon("arrow", x + 395, 467, color)
    exit_rect = (864, 8, 144, 44)
    ui.button(exit_rect, "退出程序", "exit", hud.PANEL, hud.DIM)
    return page, rects, hud.rect_for(exit_rect, width, height)


def _show_starting(fb, width, height, mode):
    page = np.full((height, width, 3), hud.BG, np.uint8)
    ui = hud.UI(page)
    ui.brand()
    cloud = mode == "server"
    color = hud.CYAN if cloud else hud.BLUE
    _hardware(ui, 512, 207, cloud, color)
    ui.text(
        "正在启动云端识别" if cloud else "正在启动本地识别",
        512,
        338,
        30,
        hud.WHITE,
        align="center",
        bold=True,
    )
    ui.text(
        "正在连接识别服务器…" if cloud else "正在加载本地模型…",
        512,
        389,
        19,
        hud.DIM,
        align="center",
    )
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
    parser.add_argument(
        "--window",
        action="store_true",
        help="桌面窗口模式（装了桌面环境时用）：画到窗口里，鼠标/触摸都能点",
    )
    parser.add_argument("--server", default="", help="识别服务地址，选完顺手通知 /mode")
    parser.add_argument("--default", choices=("server", "edge"), default="server")
    parser.add_argument("--timeout", type=float, default=0.0, help="0=一直等用户点")
    parser.add_argument("--no-touch", action="store_true", help="不看触摸屏，直接选默认")
    args = parser.parse_args()

    source = None  # 事件来源：触摸屏（窗口模式和 framebuffer 都用它）
    if args.window:
        screen = WindowScreen(1024, 600, title="装配工位 · 选择模式")
        width, height = screen.width, screen.height
    else:
        screen = FbWriter(args.fb, mode="fit")
        width, height = screen.width, screen.height
    if not args.no_touch:
        touch = TouchReader(args.touch, width, height)
        if touch.start():
            source = touch
            print(f"[选择页] 等待点击（触摸屏 {args.touch}）", flush=True)
        else:
            print(f"[选择页] 未连接触摸屏（{touch.error}）", flush=True)
    if source is None and not args.window:
        print("[选择页] 没有输入设备，直接按默认走", flush=True)

    page, rects, exit_rect = build_page(width, height)
    screen.show(page)

    mode = args.default
    picked = None
    started = time.time()
    while True:
        if args.window:
            screen.show(page)  # 泵一下窗口事件（waitKey）
            if getattr(screen, "closed", False):
                print("[选择页] 窗口被关闭 → 退出程序", flush=True)
                Path(MODE_FILE).write_text("exit", encoding="utf-8")
                screen.close()
                return 0
        events = source.poll() if source is not None else []
        if args.window:
            clicks = screen.poll()
            if not events:
                events = clicks
        if args.window and getattr(screen, "closed", False):
            Path(MODE_FILE).write_text("exit", encoding="utf-8")
            screen.close()
            return 0
        for tx, ty, pressed in events:
            print(f"[选择页] 触摸 {tx},{ty} {'按下' if pressed else '抬起'}", flush=True)
            if not pressed:
                continue
            ex, ey, ew, eh = exit_rect
            if ex <= tx <= ex + ew and ey <= ty <= ey + eh:
                Path(MODE_FILE).write_text("exit", encoding="utf-8")
                print("[选择页] 点了「退出程序」", flush=True)
                screen.close()
                return 0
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
        if not args.window:
            time.sleep(0.03)

    if picked:
        mode = picked
    Path(MODE_FILE).write_text(mode, encoding="utf-8")
    # 立刻换一屏"正在启动"，别让用户对着原页面等（服务端发现要几秒）
    _show_starting(screen, width, height, mode)
    if mode == "server":  # 选本地就完全不碰服务器（无依赖）
        notify_server(args.server, mode)
    screen.close()
    print(
        f"[选择页] 已选：{'本地（树莓派算）' if mode == 'edge' else '云端（电脑算）'}"
        f" → {MODE_FILE}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
