#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本地模式（离线）：树莓派自己找红点、自己计圈，**完全不连服务器**。

开机选择页选「本地」时跑的就是这个程序（云端跑 `edge/run_edge.py`）。
两条路是分开的代码：

| | 云端模式 `run_edge.py` | 本地模式 `run_local.py`（本文件） |
|---|---|---|
| 检测框 | 电脑端 YOLO | 本机找红点（不需要框） |
| 顶部计圈 | 电脑端 `server/top_spin.py` | 本机 `edge/top_spin_edge.py` |
| 网络 | 每帧上传 JPEG | **一个包都不发** |
| 画面 | 完整 HUD（步骤/罗盘/完整性…） | 简版：模式、圈数、红点、帧率 |

本地模式只用相机 + framebuffer，点一下屏幕就退回开机选择页（`systemctl restart`
会自动再跑选择页），不用重启整机。

代价：整幅 1280×960 降到 320×240 找红点，约 1~2 ms/帧；圈数 20 Hz 更新。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edge import hud  # noqa: E402
from edge.camera import open_camera  # noqa: E402
from edge.framebuffer import FbWriter  # noqa: E402
from edge.grabber import FrameGrabber  # noqa: E402
from edge.zone_tracker import load_zones
from edge.top_spin_edge import EdgeTopSpin  # noqa: E402
from edge.touch import TouchReader  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="本地模式：离线跑顶部红点计圈")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--backend", default="auto")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=960)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--fourcc", default="MJPG")
    parser.add_argument("--buffersize", type=int, default=4)
    parser.add_argument("--fb", default="/dev/fb0")
    parser.add_argument("--touch", default="/dev/input/event0")
    parser.add_argument("--top-turns", type=float, default=2.0)
    parser.add_argument("--top-ccw", action="store_true")
    parser.add_argument("--draw-fps", type=float, default=15.0)
    parser.add_argument("--no-touch", action="store_true")
    parser.add_argument("--seconds", type=float, default=0.0, help="调试用：跑多久退出（0=一直）")
    parser.add_argument("--stage-region", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    args = parser.parse_args()
    zones = load_zones(Path(__file__).resolve().parent.parent / "zones.json")
    if args.stage_region:
        x, y, w, h = args.stage_region
        roi = (x, y, x + w, y + h)
    elif zones:
        roi = zones[0]
    else:
        parser.error("请指定 --stage-region X Y W H 或先在主程序中锁定装配区")

    cap, info = open_camera(
        args.camera, args.backend, args.width, args.height, args.fps, args.fourcc, args.buffersize
    )
    grabber = FrameGrabber(cap)
    fb = FbWriter(args.fb, mode="fit")
    width, height = fb.width, fb.height
    print(
        f"[本地] 相机 {info['width']}x{info['height']}@{info['fps']:.1f} {info['fourcc']}"
        f" | 屏幕 {width}x{height} | 不连服务器",
        flush=True,
    )

    spin = EdgeTopSpin(target_turns=args.top_turns, direction="ccw" if args.top_ccw else "cw")
    touch = None
    if not args.no_touch:
        touch = TouchReader(args.touch, width, height)
        if not touch.start():
            print(f"[本地] 没有触摸屏（{touch.error}），只能用 service 重启退出", flush=True)
            touch = None

    period = 1.0 / max(args.draw_fps, 1.0)
    started = time.time()
    last_draw = 0.0
    frames = 0
    last_serial = -1
    try:
        while True:
            frame, last_serial, _stamp, fresh = grabber.read(last_serial, timeout=0.2)
            if frame is None or not fresh:
                time.sleep(0.01)
                continue
            frames += 1
            st = spin.update_auto(frame, roi=roi)

            if touch is not None and time.time() - started >= 1.5:
                for _x, _y, pressed in touch.poll():
                    if pressed and _hit_back(_x, _y, width, height):
                        print("[本地] 点了「返回选择页」", flush=True)
                        return 0

            if time.time() - last_draw < period:
                continue
            last_draw = time.time()

            # 在画面上标出红点和圆心（坐标是相机画面的，缩到屏幕后由 FbWriter 缩放）
            frame = frame.copy()  # grabber 的帧会被复用，画之前拷一份
            if st.get("dot"):
                dx, dy = int(st["dot"][0]), int(st["dot"][1])
                cv2.circle(frame, (dx, dy), 18, (0, 255, 255), 3, cv2.LINE_AA)
                if st.get("center"):
                    cx, cy = int(st["center"][0]), int(st["center"][1])
                    cv2.circle(frame, (cx, cy), 6, (255, 255, 0), -1, cv2.LINE_AA)
                    cv2.line(frame, (cx, cy), (dx, dy), (0, 255, 255), 2, cv2.LINE_AA)

            info_top = {
                "mode": "local",
                "turns": st.get("turns", 0.0),
                "target": st.get("target", args.top_turns),
                "seen": bool(st.get("seen")),
                "cost_ms": st.get("cost_ms", 0.0),
                "fps": frames / max(time.time() - started, 1e-6),
            }

            def overlay(canvas, _i=info_top):
                _draw_local_hud(canvas, _i)

            fb.show(frame, area=hud.layout(width, height)["video"], bg=hud.BG, overlay=overlay)

            if args.seconds > 0 and time.time() - started >= args.seconds:
                return 0
    except KeyboardInterrupt:
        return 0
    finally:
        if touch is not None:
            touch.close()
        grabber.close()
        cap.release()
        fb.close()


def _back_rect(width: int, height: int):
    """「返回选择页」按钮的矩形（屏幕坐标），触摸命中和画图共用。"""
    return hud.rect_for((836, 8, 172, 44), width, height)


def _hit_back(x: int, y: int, width: int, height: int) -> bool:
    bx, by, bw, bh = _back_rect(width, height)
    return bx <= x <= bx + bw and by <= y <= by + bh


def _draw_local_hud(canvas, info):
    ui = hud.UI(canvas)
    ui.brand("顶盖计圈")
    ui.text("本地模式", 195, 30, 18, hud.CYAN)
    ui.button((836, 8, 172, 44), "返回选择页", "exit", hud.KEY)
    ui.box(hud.RECTS["panel"], hud.PANEL, 14)
    turns, target = info["turns"], info["target"]
    color = hud.CYAN if info["seen"] else hud.AMBER
    ui.text("净圈数", 824, 123, 21, hud.DIM, hud.PANEL, "center")
    ui.text(f"{turns:.2f}", 824, 218, 74, hud.WHITE, hud.PANEL, "center", True, 305)
    ui.text(f"目标 {target:g} 圈", 824, 295, 22, hud.DIM, hud.PANEL, "center")
    ui.box((675, 339, 298, 10), hud.LINE, 5)
    length = round(298 * min(1, turns / max(0.001, target)))
    if length:
        ui.box((675, 339, length, 10), color, 5)
    state = "已达目标" if turns >= target else "正在跟踪" if info["seen"] else "等待红点"
    ui.text(state, 824, 438, 26, color, hud.PANEL, "center", True)
    ui.text(f"{info['fps']:.0f} FPS    处理耗时 {info['cost_ms']:.1f} ms", 16, 558, 17, hud.DIM)


if __name__ == "__main__":
    raise SystemExit(main())
