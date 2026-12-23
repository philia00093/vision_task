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

from edge import hud                                             # noqa: E402
from edge.camera import open_camera                              # noqa: E402
from edge.drawing import draw_text_box, load_cjk_font, _measure_label  # noqa: E402
from edge.framebuffer import FbWriter                            # noqa: E402
from edge.grabber import FrameGrabber                            # noqa: E402
from edge.zone_tracker import load_zones
from edge.top_spin_edge import EdgeTopSpin                       # noqa: E402
from edge.touch import TouchReader                               # noqa: E402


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
        roi = (x, y, x+w, y+h)
    elif zones:
        roi = zones[0]
    else:
        parser.error("请指定 --stage-region X Y W H 或先在主程序中锁定装配区")


    cap, info = open_camera(args.camera, args.backend, args.width, args.height,
                            args.fps, args.fourcc, args.buffersize)
    grabber = FrameGrabber(cap)
    fb = FbWriter(args.fb, mode="fit")
    width, height = fb.width, fb.height
    print(f"[本地] 相机 {info['width']}x{info['height']}@{info['fps']:.1f} {info['fourcc']}"
          f" | 屏幕 {width}x{height} | 不连服务器", flush=True)

    spin = EdgeTopSpin(target_turns=args.top_turns,
                       direction="ccw" if args.top_ccw else "cw")
    font_title = load_cjk_font(30)
    font_big = load_cjk_font(52)
    font_small = load_cjk_font(22)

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
            frame = frame.copy()                 # grabber 的帧会被复用，画之前拷一份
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
                _draw_local_hud(canvas, _i, font_title, font_big, font_small)

            fb.show(frame, overlay=overlay)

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
    return (width - 210, height - 62, 180, 40)


def _hit_back(x: int, y: int, width: int, height: int) -> bool:
    bx, by, bw, bh = _back_rect(width, height)
    return bx <= x <= bx + bw and by <= y <= by + bh


def _draw_local_hud(canvas, info, font_title, font_big, font_small) -> None:
    """本地模式的简版 HUD：左上模式、右上圈数、底部提示。"""
    height, width = canvas.shape[:2]
    panel = (28, 22, 430, 86)
    cv2.rectangle(canvas, (panel[0], panel[1]),
                  (panel[0] + panel[2], panel[1] + panel[3]), hud.BG, -1)
    cv2.rectangle(canvas, (panel[0], panel[1]),
                  (panel[0] + panel[2], panel[1] + panel[3]), hud.CYAN, 2)
    draw_text_box(canvas, "顶部红点计圈 · 本地模式（离线）", panel[0] + 16, panel[1] + 12,
                  hud.WHITE, font=font_title, pad=0, bg=hud.BG)
    draw_text_box(canvas, "不连服务器，树莓派自己算", panel[0] + 16, panel[1] + 52,
                  hud.DIM, font=font_small, pad=0, bg=hud.BG)

    turns = float(info.get("turns", 0.0))
    target = float(info.get("target", 2.0))
    done = turns >= target
    txt = f"{turns:.2f} / {target:g}"
    tw = _measure_label(txt, font_big)[0]
    box = (width - tw - 90, 22, tw + 70, 104)
    cv2.rectangle(canvas, (box[0], box[1]), (box[0] + box[2], box[1] + box[3]), hud.BG, -1)
    cv2.rectangle(canvas, (box[0], box[1]), (box[0] + box[2], box[1] + box[3]),
                  hud.CYAN if done else hud.LINE, 2)
    draw_text_box(canvas, txt, box[0] + box[2] // 2 + tw // 2, box[1] + 12,
                  hud.WHITE, font=font_big, right=True, pad=0, bg=hud.BG)
    draw_text_box(canvas, "已到位" if done else "圈数", box[0] + box[2] // 2 + 24,
                  box[1] + 76, hud.DIM, font=font_small, right=True, pad=0, bg=hud.BG)

    foot = f"{info.get('fps', 0):.0f} fps   红点 {'有' if info.get('seen') else '无'}" \
           f"   {info.get('cost_ms', 0):.1f} ms"
    draw_text_box(canvas, foot, 28, height - 46, hud.DIM, font=font_small, pad=0, bg=hud.BG)
    bx, by, bw, bh = _back_rect(width, height)
    cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), hud.BG, -1)
    cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), hud.CYAN, 2)
    draw_text_box(canvas, "返回选择页", bx + bw // 2 + 26, by + 2, hud.WHITE,
                  font=font_small, right=True, pad=0, bg=hud.BG)


if __name__ == "__main__":
    raise SystemExit(main())
