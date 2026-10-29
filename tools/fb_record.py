#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把**屏幕本身**（/dev/fb0，带画面、检测框、右侧面板、按钮）录成 mp4。

为什么单独一个进程
------------------
主循环里每帧已经在赶采集/上传的节拍，再塞一个编码器进去会拖 fps。
这里直接读 framebuffer：屏幕上是什么就录什么，主进程完全不受影响。
慢的时候只会把自己掉帧，不会动识别。

用法
----
    # 录 30 秒，默认 12 fps，输出到 ~/vision_task/output/videos/屏幕_<时间>.mp4
    python3 tools/fb_record.py --seconds 30

    # 录到按 Ctrl+C / touch /tmp/fb_rec_stop 为止
    python3 tools/fb_record.py --seconds 0

换算：16bpp RGB565、小端，每行 stride（这台是 2048 字节 = 1024×2）。
用查表把 5/6/5 位展成 8 位，比逐像素算快一个数量级。
"""

from __future__ import annotations

import argparse
import os
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

DEFAULT_FB = "/dev/fb0"
DEFAULT_OUT = Path.home() / "vision_task" / "output" / "videos"
STOP_FLAG = "/tmp/fb_rec_stop"          # touch 这个文件就停（不用 Ctrl+C）

# 5/6/5 位 → 8 位查表
_LUT5 = (np.arange(32) * 255 // 31).astype(np.uint8)
_LUT6 = (np.arange(64) * 255 // 63).astype(np.uint8)


def read_screen(fd: int, width: int, height: int, stride: int) -> np.ndarray:
    """读一帧屏幕，返回 BGR（height×width×3）。"""
    raw = os.pread(fd, stride * height, 0)
    line = np.frombuffer(raw, np.uint8).reshape(height, stride)
    pixels = line[:, :width * 2].reshape(height, width, 2)     # 两个字节一个像素
    try:                                   # OpenCV 自带的 565 → BGR（最快，约 1~4 ms）
        return cv2.cvtColor(pixels, cv2.COLOR_BGR5652BGR)
    except cv2.error:                     # 老版本 OpenCV 没有这个转换：查表兜底
        word = pixels[:, :, 0].astype(np.uint16) | (pixels[:, :, 1].astype(np.uint16) << 8)
        out = np.empty((height, width, 3), np.uint8)
        np.take(_LUT5, word & 0x1F, out=out[:, :, 0])
        np.take(_LUT6, (word >> 5) & 0x3F, out=out[:, :, 1])
        np.take(_LUT5, (word >> 11) & 0x1F, out=out[:, :, 2])
        return out


def main() -> int:
    parser = argparse.ArgumentParser(description="把屏幕（带 UI 和框）录成 mp4")
    parser.add_argument("--fb", default=DEFAULT_FB)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=600)
    parser.add_argument("--stride", type=int, default=0, help="每行字节数，0=按宽度自动算")
    parser.add_argument("--fps", type=float, default=12.0)
    parser.add_argument("--seconds", type=float, default=30.0, help="0 = 一直录到停止文件/Ctrl+C")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    stride = args.stride or args.width * 2
    out = Path(args.out) if args.out else (
        DEFAULT_OUT / f"屏幕_{datetime.now():%Y%m%d_%H%M%S}.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    if os.path.exists(STOP_FLAG):
        os.remove(STOP_FLAG)

    fd = os.open(args.fb, os.O_RDONLY)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"),
                             args.fps, (args.width, args.height))
    if not writer.isOpened():
        print(f"打不开编码器（mp4v）→ {out}")
        os.close(fd)
        return 1
    ready = Path(str(out) + ".ready")
    try:
        ready.unlink()
    except OSError:
        pass
    ready.write_text("1", encoding="utf-8")     # 告诉父进程：编码器真的就绪了
    print(f"录制屏幕 {args.width}x{args.height} -> {out}", flush=True)
    print(f"停止：Ctrl+C、touch {STOP_FLAG}、或者到 {args.seconds:g} 秒", flush=True)

    print(f"[录制] seconds={args.seconds:g} deadline={args.seconds if args.seconds > 0 else 'inf'}"
          f" out={out}", flush=True)
    period = 1.0 / max(args.fps, 1.0)
    started = time.time()
    deadline = started + args.seconds if args.seconds > 0 else float("inf")
    next_frame = started
    frames = 0
    slow = 0.0
    try:
        while time.time() < deadline:
            now = time.time()
            if now < next_frame:
                time.sleep(min(next_frame - now, 0.05))
                continue
            t0 = time.time()
            screen = read_screen(fd, args.width, args.height, stride)
            writer.write(screen)
            frames += 1
            cost = time.time() - t0
            slow = max(slow, cost)
            next_frame += period
            if now - next_frame > 0.5:          # 落后太多就重新对齐，别追帧
                next_frame = now + period
            if os.path.exists(STOP_FLAG):
                print(f"[录制] 收到停止标记，第 {frames} 帧退出", flush=True)
                break
    except KeyboardInterrupt:
        pass
    finally:
        writer.release()
        os.close(fd)
        try:
            ready.unlink()
        except OSError:
            pass

    size = out.stat().st_size if out.exists() else 0
    span = time.time() - started
    print(f"录制结束：{frames} 帧 / {span:.1f} 秒（{frames / max(span, 0.1):.1f} fps，"
          f"单帧最慢 {slow * 1000:.0f} ms），{size / 1024 / 1024:.1f} MB", flush=True)
    print(f"文件：{out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
