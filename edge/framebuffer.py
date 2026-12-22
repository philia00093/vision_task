"""把一帧 BGR 图像直接写进 framebuffer（外接屏，无图形界面时用）。

树莓派 Lite 没有 X，`cv2.imshow` 不可用；但 `/dev/fb0` 一直存在。
这里做三件事：读屏幕几何（尺寸/色深/跨距）→ 等比缩放 → 转成 RGB565 或 XRGB8888 字节写进去。

用法（`edge/app.py` 里已经接好，命令行 `--fb /dev/fb0` 即可）：

    from edge.framebuffer import FbWriter
    screen = FbWriter("/dev/fb0", mode="fit")
    screen.show(bgr_frame)
    screen.close()

色深按 `/sys/class/graphics/fb*/bits_per_pixel` 自动判断（16=RGB565，32=XRGB8888），
不需要改代码就能适配不同的屏。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np


def _read_int(path: Path, default: int) -> int:
    try:
        return int(path.read_text().strip())
    except Exception:
        return default


def _read_pair(path: Path, default: tuple[int, int]) -> tuple[int, int]:
    try:
        width, height = path.read_text().strip().split(",")
        return int(width), int(height)
    except Exception:
        return default


def compose_screen(frame, width, height, area=None, bg=None, overlay=None):
    """把一帧（任意尺寸）合成到整块屏幕：画面缩进 area，其余留给 HUD。"""
    frame = None if frame is None else frame
    if frame is None or frame.size == 0:
        screen = np.zeros((height, width, 3), np.uint8)
        if bg is not None:
            screen[:] = bg
    elif area is None and overlay is None:
        screen = cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
    else:
        screen = np.zeros((height, width, 3), np.uint8)
        if bg is not None:
            screen[:] = bg
        x, y, w, h = area if area is not None else (0, 0, width, height)
        if bg is not None:
            cv2.rectangle(screen, (x, y), (x + w, y + h), (0, 0, 0), -1)
        fh, fw = frame.shape[:2]
        scale = min(w / fw, h / fh)
        nw, nh = max(1, int(round(fw * scale))), max(1, int(round(fh * scale)))
        view = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x += (w - nw) // 2
        y += (h - nh) // 2
        screen[y:y + nh, x:x + nw] = view
    if overlay is not None:
        try:
            overlay(screen)
        except Exception as error:
            print(f"[HUD] 画失败：{type(error).__name__}: {error}", flush=True)
    return screen


class FbWriter:
    """一个 framebuffer 显示器。`show()` 每帧调用一次。"""

    def __init__(self, device: str = "/dev/fb0", mode: str = "fit", rotate: int = 0,
                 name: str | None = None):
        self.device = str(device)
        sysfs = Path("/sys/class/graphics") / (name or Path(self.device).name)
        self.width, self.height = _read_pair(sysfs / "virtual_size", (1024, 600))
        self.bpp = _read_int(sysfs / "bits_per_pixel", 16)
        stride = _read_int(sysfs / "stride", self.width * self.bpp // 8)
        self.stride = stride if stride > 0 else self.width * self.bpp // 8
        self.mode = mode if mode in ("fit", "crop", "stretch") else "fit"
        self.rotate = int(rotate) if rotate in (0, 90, 180, 270) else 0
        self.frames = 0
        try:
            self.fd = os.open(self.device, os.O_WRONLY)
        except PermissionError as error:
            raise SystemExit(f"没有权限写 {self.device}（把用户加进 video 组："
                             f"sudo usermod -aG video $USER 然后重新登录）") from error
        except OSError as error:
            raise SystemExit(f"打不开 {self.device}：{error}（确认这是 framebuffer 设备）") from error

    def describe(self) -> str:
        return (f"{self.width}x{self.height} {self.bpp}bpp stride={self.stride} "
                f"mode={self.mode}" + (f" rotate={self.rotate}" if self.rotate else ""))

    # ------------------------------------------------------------ 图像变换
    def _rotate(self, frame):
        if not self.rotate:
            return frame
        code = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
                270: cv2.ROTATE_90_COUNTERCLOCKWISE}[self.rotate]
        return cv2.rotate(frame, code)

    def _fit(self, frame):
        """等比缩放：fit 留黑边、crop 裁切铺满、stretch 拉伸。"""
        height, width = frame.shape[:2]
        if self.mode == "stretch":
            return cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        scale = (max(self.width / width, self.height / height) if self.mode == "crop"
                 else min(self.width / width, self.height / height))
        new_w = max(1, int(round(width * scale)))
        new_h = max(1, int(round(height * scale)))
        # INTER_LINEAR 比 INTER_AREA 快 3 倍（10.2ms → 3.3ms），画质差别肉眼几乎看不出
        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        if self.mode == "crop":
            x = max(0, (new_w - self.width) // 2)
            y = max(0, (new_h - self.height) // 2)
            return resized[y:y + self.height, x:x + self.width]
        canvas = np.zeros((self.height, self.width, 3), np.uint8)
        x = (self.width - new_w) // 2
        y = (self.height - new_h) // 2
        canvas[y:y + new_h, x:x + new_w] = resized
        return canvas

    def _encode(self, bgr) -> bytes:
        """BGR → framebuffer 原始字节。"""
        if self.bpp == 16:                        # RGB565 小端
            # 用 OpenCV 的定点转换：0.7ms（手写 numpy 位移要 14.9ms，慢 20 倍）
            data = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGR565).tobytes()
        elif self.bpp == 32:                      # XRGB8888，最高字节没用
            data = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA).tobytes()
        else:
            raise RuntimeError(f"不支持的色深 {self.bpp}bpp（只支持 16/32）")
        line = self.width * self.bpp // 8
        if line != self.stride:                   # 跨距比行宽大：每行右侧补零
            rows = np.frombuffer(data, np.uint8).reshape(self.height, line)
            pad = np.zeros((self.height, self.stride - line), np.uint8)
            data = np.hstack([rows, pad]).tobytes()
        return data

    # ------------------------------------------------------------ 对外
    def show(self, frame, overlay=None, area=None, bg=None) -> None:
        """显示一帧（BGR，任意尺寸）。"""
        if frame is None or frame.size == 0:
            return
        screen = compose_screen(self._rotate(frame), self.width, self.height,
                                area=area, bg=bg, overlay=overlay)
        if area is None and overlay is None:
            screen = self._fit(self._rotate(frame))
        data = self._encode(screen)
        os.pwrite(self.fd, data, 0)
        self.frames += 1

    def close(self) -> None:
        try:
            os.close(self.fd)
        except Exception:
            pass


if __name__ == "__main__":
    # 自检：在屏幕上画彩条，按 Ctrl+C 退出
    writer = FbWriter(sys.argv[1] if len(sys.argv) > 1 else "/dev/fb0")
    print(writer.describe())
    bars = np.zeros((240, 640, 3), np.uint8)
    colors = [(255, 255, 255), (0, 255, 255), (255, 255, 0), (0, 255, 0),
              (255, 0, 255), (0, 0, 255), (255, 0, 0)]
    step = 640 // len(colors)
    for index, color in enumerate(colors):
        bars[:, index * step:(index + 1) * step] = color
    try:
        while True:
            writer.show(bars)
    except KeyboardInterrupt:
        print("退出")
    finally:
        writer.close()


class WindowScreen:
    """桌面窗口版屏幕：接口和 FbWriter 一样（width/height/show/close），
    但画到一个 cv2.imshow 窗口里（有标题栏和关闭按钮），鼠标/触摸事件用 poll() 取。

    树莓派装桌面环境后用它代替 /dev/fb0：窗口可以拖、可以最小化、点 X 关闭。
    """

    def __init__(self, width: int = 1024, height: int = 600,
                 title: str = "装配工位", fullscreen: bool = False):
        self.width = int(width)
        self.height = int(height)
        self.title = str(title)
        self.frames = 0
        self.closed = False
        self._events: list[tuple[int, int, bool]] = []
        flag = cv2.WINDOW_NORMAL
        if hasattr(cv2, "WINDOW_GUI_NORMAL"):
            flag |= cv2.WINDOW_GUI_NORMAL          # 去掉 Qt 自带的缩放工具条
        cv2.namedWindow(self.title, flag)
        # 屏幕只有 1024x600，窗口加上标题栏/桌面顶栏要留点余量，别让内容被顶栏挡住
        cv2.resizeWindow(self.title, int(self.width * 0.88), int(self.height * 0.88))
        if fullscreen:
            cv2.setWindowProperty(self.title, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN)
        self._mouse_hooked = False

    def describe(self) -> str:
        return f"{self.width}x{self.height} 窗口（{self.title}）"

    def _on_mouse(self, event, x, y, flags, param):
        if event not in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_LBUTTONUP):
            return
        # 窗口可能被缩放：把窗口坐标换算回画布坐标
        try:
            _rx, _ry, rw, rh = cv2.getWindowImageRect(self.title)
            if rw > 0 and rh > 0:
                x = int(x * self.width / rw)
                y = int(y * self.height / rh)
        except Exception:
            pass
        self._events.append((int(x), int(y), event == cv2.EVENT_LBUTTONDOWN))
        if len(self._events) > 32:
            del self._events[:len(self._events) - 32]

    def poll(self):
        events, self._events = self._events, []
        return events

    def show(self, frame, overlay=None, area=None, bg=None) -> None:
        screen = compose_screen(frame, self.width, self.height,
                                area=area, bg=bg, overlay=overlay)
        cv2.imshow(self.title, screen)
        if not self._mouse_hooked:      # Qt 后端必须先有窗口才能挂鼠标回调
            try:
                cv2.setMouseCallback(self.title, self._on_mouse)
            except Exception:
                pass
            self._mouse_hooked = True
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            self.closed = True
        try:
            if cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) < 1:
                self.closed = True
        except Exception:
            self.closed = True
        self.frames += 1

    def close(self) -> None:
        try:
            cv2.destroyWindow(self.title)
        except Exception:
            pass
