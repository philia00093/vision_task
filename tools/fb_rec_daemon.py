#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""常驻录屏进程：开机就把 cv2 加载好，按按钮才开始录，按下就是立刻录。

为什么不用"按一次起一个进程"
--------------------------
树莓派上 `import cv2` 要 3~4 秒（CPU 热了更慢）。如果按按钮才起进程，
用户按完就动手装配，前几秒全丢了。这里改成常驻：

    /tmp/fb_rec_start   （文件内容 = 输出 mp4 路径）→ 开始录
    /tmp/fb_rec_stop    → 收尾
    <输出路径>.ready    → 编码器已开，开始录了
    <输出路径>.done     → 收完了（父进程看到就能上传了）
    <输出路径>.fail     → 这次没录成（内容是原因）

录的时候读的是 **framebuffer**（/dev/fb0），也就是屏幕上看到的全部：
画面、检测框、右侧面板、底部按钮。
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fb_record import DEFAULT_FB, read_screen          # noqa: E402

START_FLAG = "/tmp/fb_rec_start"
STOP_FLAG = "/tmp/fb_rec_stop"
READY_FLAG = "/tmp/fb_rec_ready"


def _read_path(flag: str) -> str:
    try:
        text = Path(flag).read_text(encoding="utf-8").strip()
        return text
    except OSError:
        return ""


def main() -> int:
    width = int(os.environ.get("FB_WIDTH", "1024"))
    height = int(os.environ.get("FB_HEIGHT", "600"))
    fps = float(os.environ.get("FB_FPS", "12"))
    stride = int(os.environ.get("FB_STRIDE", "0")) or width * 2
    fb = os.environ.get("FB_DEV", DEFAULT_FB)
    period = 1.0 / max(fps, 1.0)
    fd = os.open(fb, os.O_RDONLY)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    Path(READY_FLAG).write_text(str(os.getpid()), encoding="utf-8")   # 已经就绪

    while True:
        # ---- 等开始信号（内容就是这一次的输出路径）----
        if not os.path.exists(START_FLAG):
            time.sleep(0.05)
            continue
        out = _read_path(START_FLAG)
        try:
            os.remove(START_FLAG)
        except OSError:
            pass
        if not out:
            continue
        path = Path(out)
        ready = Path(out + ".ready")
        done = Path(out + ".done")
        fail = Path(out + ".fail")
        for junk in (ready, done, fail):
            try:
                junk.unlink()
            except OSError:
                pass
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
            if not writer.isOpened():
                fail.write_text("mp4v 打不开", encoding="utf-8")
                continue
        except Exception as error:                      # 开不了就告诉父进程，别装死
            fail.write_text(f"{type(error).__name__}: {error}", encoding="utf-8")
            continue

        try:
            os.remove(STOP_FLAG)
        except OSError:
            pass
        ready.write_text("1", encoding="utf-8")

        # ---- 录到 stop 标记出现 ----
        frames = 0
        next_frame = time.time()
        while True:
            if os.path.exists(STOP_FLAG):
                break
            now = time.time()
            if now < next_frame:
                time.sleep(min(next_frame - now, 0.02))
                continue
            try:
                screen = read_screen(fd, width, height, stride)
                writer.write(screen)
                frames += 1
            except Exception as error:
                fail.write_text(f"{type(error).__name__}: {error}", encoding="utf-8")
                break
            next_frame += period
            if now - next_frame > 0.5:
                next_frame = now + period
        writer.release()
        try:
            os.remove(STOP_FLAG)
        except OSError:
            pass
        if not fail.exists():
            done.write_text(str(frames), encoding="utf-8")
        print(f"[录屏] {path.name} 收尾：{frames} 帧", flush=True)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        try:
            os.remove(READY_FLAG)
        except OSError:
            pass
