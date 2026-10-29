#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按"录制"按钮录**屏幕本身**（画面 + 检测框 + 右侧面板 + 按钮），录完自动传到电脑。

三件事的决定，都是踩过坑之后定的
--------------------------------
1. **不在主循环里编码**：树莓派主循环在赶上传节拍（18~27 fps），主循环里再塞
   一个 mp4 编码器会直接拖 fps。改成常驻子进程读 `/dev/fb0`。
2. **常驻，不在按键时才起进程**：`import cv2` 在这台机器上要 3~4 秒，按键才起
   进程的话，用户按完就动手装配，前几秒全丢了。所以开机就 `prewarm()` 起好，
   按键只是写一个 `/tmp/fb_rec_start`，几十毫秒就开始录。
3. **传文件走 HTTP**：电脑没开 sshd（22 端口拒绝），树莓派推不过去；8080 一直
   在服务端手里，所以录完 `POST /video?name=xxx.mp4`，落盘到 `output/videos/`。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
DAEMON = PROJECT / "tools" / "fb_rec_daemon.py"
OUT_DIR = PROJECT / "output" / "videos"
START_FLAG = "/tmp/fb_rec_start"
STOP_FLAG = "/tmp/fb_rec_stop"
READY_FLAG = "/tmp/fb_rec_ready"


class ScreenRecorder:
    """按一次开录、再按一次停录并上传；所有方法都不抛异常（按钮不能把主循环带崩）。"""

    def __init__(self, server_url: str = "", out_dir: Path | str = OUT_DIR,
                 fps: float = 12.0, python: str = ""):
        self.server_url = (server_url or "").rstrip("/")
        self.out_dir = Path(out_dir)
        self.fps = float(fps)
        self.python = python or sys.executable
        self.path = None
        self.error = ""
        self._proc = None
        self._recording = False

    # ------------------------------------------------------------ 状态
    @property
    def running(self) -> bool:
        return self._recording

    # ------------------------------------------------------------ 预热
    def prewarm(self) -> bool:
        """起常驻录屏进程（起过就复用）。返回是否就绪。"""
        if self._proc is not None and self._proc.poll() is None:
            return Path(READY_FLAG).exists()
        self.error = ""
        if not DAEMON.exists():
            self.error = f"找不到 {DAEMON}"
            return False
        env = dict(os.environ, FB_FPS=f"{self.fps:g}")
        try:
            self._proc = subprocess.Popen(
                [self.python, str(DAEMON)], env=env,
                stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        except Exception as error:
            self.error = f"常驻录屏起不来：{type(error).__name__}: {error}"
            self._proc = None
            return False
        deadline = time.time() + 30.0                 # 等它 import cv2 完
        while time.time() < deadline:
            if Path(READY_FLAG).exists():
                return True
            if self._proc.poll() is not None:
                self.error = "常驻录屏启动即退出"
                self._proc = None
                return False
            time.sleep(0.05)
        self.error = "常驻录屏 30 秒还没就绪"
        return False

    # ------------------------------------------------------------ 开录
    def start(self) -> str:
        """开始录屏幕，返回文件路径（出错返回 ""，原因在 self.error）。"""
        self.error = ""
        if self._recording:
            return str(self.path or "")
        if not Path(READY_FLAG).exists() and not self.prewarm():
            return ""
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.out_dir / f"屏幕_{datetime.now():%Y%m%d_%H%M%S}.mp4"
        ready = Path(str(self.path) + ".ready")
        fail = Path(str(self.path) + ".fail")
        for junk in (ready, fail, Path(STOP_FLAG)):
            try:
                junk.unlink()
            except OSError:
                pass
        try:
            Path(START_FLAG).write_text(str(self.path), encoding="utf-8")
        except OSError as error:
            self.error = f"写开始标记失败：{error}"
            return ""
        deadline = time.time() + 15.0
        while time.time() < deadline:
            if ready.exists():
                self._recording = True
                return str(self.path)
            if fail.exists():
                self.error = fail.read_text(encoding="utf-8").strip() or "录屏进程报错"
                try:
                    fail.unlink()
                except OSError:
                    pass
                return ""
            if self._proc is not None and self._proc.poll() is not None:
                self.error = "常驻录屏进程已退出"
                return ""
            time.sleep(0.02)
        self.error = "15 秒还没开始录"
        return ""

    # ------------------------------------------------------------ 停录 + 上传
    def stop(self, upload: bool = True, wait: float = 30.0) -> dict:
        """停止录制，等文件收尾，然后（默认）传给电脑。"""
        result = {"ok": False, "path": str(self.path or ""), "uploaded": False,
                  "message": ""}
        if not self._recording:
            result["message"] = "没在录"
            return result
        self._recording = False
        done = Path(str(self.path) + ".done")
        fail = Path(str(self.path) + ".fail")
        try:
            Path(STOP_FLAG).touch()
        except OSError:
            pass
        deadline = time.time() + wait
        while time.time() < deadline:
            if done.exists():
                break
            if fail.exists():
                result["message"] = fail.read_text(encoding="utf-8").strip()
                break
            if self._proc is not None and self._proc.poll() is not None:
                result["message"] = "常驻录屏进程已退出"
                break
            time.sleep(0.05)
        for junk in (done, fail, Path(STOP_FLAG)):
            try:
                junk.unlink()
            except OSError:
                pass

        path = Path(self.path) if self.path else None
        if path is None or not path.exists():
            result["message"] = result["message"] or "没生成文件"
            return result
        size = path.stat().st_size
        if size < 20000:                     # 几乎没录到东西：丢掉，别往电脑上塞
            try:
                path.unlink()
            except OSError:
                pass
            result["message"] = "录像太短，已丢弃"
            return result
        result.update({"ok": True, "bytes": size})
        if upload and self.server_url:
            ok, message = self._upload(path)
            result["uploaded"] = ok
            result["message"] = message
        return result

    # ------------------------------------------------------------ 上传
    def _upload(self, path: Path) -> tuple[bool, str]:
        name = path.name
        url = f"{self.server_url}/video?name={urllib.parse.quote(name)}"
        try:
            data = path.read_bytes()
            request = urllib.request.Request(url, data=data, method="POST",
                                             headers={"Content-Type": "video/mp4"})
            with urllib.request.urlopen(request, timeout=180) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if payload.get("ok"):
                return True, f"已传到电脑：{payload.get('path')}"
            return False, f"电脑拒收：{payload.get('error')}"
        except Exception as error:
            return False, f"上传失败：{type(error).__name__}: {error}"

    # ------------------------------------------------------------ 收尾
    def close(self) -> None:
        if self._recording:
            self.stop(upload=False)
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except Exception:
                pass
        self._proc = None
