"""主循环：采集 → 料盘判定 → 零件推理 → 绘制 → 按键/存图。

上游模块都只是"工具"，这里才是把节奏串起来的编排层：两种节流（--zone-interval / --yolo-interval）+ 每帧卡尔曼补框。"""

from __future__ import annotations

import json
import threading

import numpy as np
import cv2
import time
from collections import OrderedDict, deque
from datetime import datetime
from pathlib import Path

from edge.args import build_parser
from edge.camera import fourcc_str, open_camera, probe_modes
from edge.capture import CaptureDeck, on_mouse
from edge.constants import CAPTURE_SPECS, DEFAULT_TRAY_MIN_FILL, DEFAULT_YOLO_WEIGHTS, DEFAULT_ZONES_FILE, GREEN_MIN_FILL_RATIO, HAND_COLOR, IMAGE_SUFFIXES, PART_COLOR, TRAIL_COLOR, WINDOW, ZONE_COLORS
from edge.defects import (AreaChecker, bright_area, compass_side, find_part,
                          measure_part)
from edge.screen_rec import ScreenRecorder
from edge.top_spin_edge import EdgeTopSpin
from edge.drawing import (_measure_label, draw_area_verdict, draw_detection, draw_hint_panel, draw_machine_state,
                          row_y,
                          draw_overlay, draw_stage, draw_trail, draw_zone,
                          draw_text_box, load_cjk_font)
from edge import hud
from edge.framebuffer import FbWriter, WindowScreen
from edge.grabber import FrameGrabber
from edge.hand import HandFeed, draw_keypoints
from edge.imaging import contours_to_boxes, prepare_detect_input, save_image, take_right
from edge.parts import PartTracker
from edge.stage_match import CascadeStageMatcher, SiftStageMatcher, StageMatcher
from edge.stage_parts import UNKNOWN, PartCounter, stage_from_parts, stage_number, check_tray
from edge.rod_dot import RodDot
from edge.screw import NG, OK, RUNNING, ScrewTurns
from edge.stage_worker import StageWorker
from edge.touch import TouchReader
from edge.project import ROOT, ensure_dir
from edge.zone_tracker import ZoneTracker, load_zones, parse_zones
from edge.zones import zone_mask


def _save_step(server_url: str, label: str) -> None:
    """按一下采样按钮：让电脑端把**它刚收到的那一帧**存成训练样本。

    存到 output/snapshots/steps/<label>/ 下，文件名带时间戳。
    训练用的时候按目录取就行（同一张图也会被后面标注工具读）。
    """
    import urllib.parse
    import urllib.request
    # 电脑端存成 output/snapshots/steps/step_<N>_<序号>.jpg
    step_no = label.replace("step", "")
    url = (f"{server_url.rstrip('/')}/save?label=step_{urllib.parse.quote(step_no)}"
           f"&dir=steps")
    try:
        with urllib.request.urlopen(url, timeout=3) as response:
            payload = json.loads(response.read().decode("utf-8"))
        print(f"[采样] {label} → {payload.get('path', '?')}", flush=True)
    except Exception as error:
        print(f"[采样] {label} 失败：{error}", flush=True)


def commit_stage(history, window, now):
    """把最近 `window` 秒的阶段判定做多数表决，返回要显示的结论（可能 None）。

    "连续 1 秒识别"就是这里：单帧认出来不算数，窗口里同样的标签要占够数才采纳；
    票数不够就沿用上一次的结论（不改 stage_result），标签不会一闪一闪。
    """
    horizon = now - max(window, 0.1)
    while history and history[0][0] < horizon:
        # 低帧率下保留最近一次独立推理，最长沿用模型的 3 秒遮挡宽限期。
        if (len(history) <= 2 and all(item.get("method") == "model" for _, item in history)
                and (len(history) == 1 or history[-1][0] >= horizon)
                and now - history[0][0] < 3.0):
            break
        history.popleft()
    if not history:
        return None
    votes = {}
    for _ts, item in history:
        votes.setdefault(item.get("label") or "", []).append(item)
    def _score(item):
        """投票并列时用来比第二关键字；score 可能来自不同分支，统一转成 float。"""
        try:
            return float(item.get("score", 0.0) or 0.0)
        except (TypeError, ValueError):
            return 0.0

    label, items = max(votes.items(), key=lambda kv: (len(kv[1]), _score(kv[1][-1])))
    need = max(2, int(len(history) * 0.6 + 0.999))
    if len(items) < need:
        return None
    winner = dict(items[-1])
    scores = [_score(item) for item in items]
    bad = [(item.get("method"), type(item.get("score")).__name__, repr(item.get("score")))
           for item in items
           if not isinstance(item.get("score", 0.0), (int, float))]
    if bad:
        print(f"[阶段] 警告：score 类型异常 {bad[:2]}", flush=True)
    winner["score"] = sum(scores) / len(scores)
    winner["votes"] = f"{len(items)}/{len(history)}"
    return winner


class _NullStageWorker:
    """本地阶段匹配器没启用时的占位：不产结果，电脑端阶段模型仍然生效。"""

    def drain(self):
        return []

    def submit(self, *args, **kwargs):
        return None


def _follow(base: list, pred: list, limit: float = 1.2) -> list:
    """用本帧的预测框替换上一帧的实测框，但只限"离得不远"的那几个。

    帧↔框对齐命中不了的时候（链路抖动、结果没回来），如果死守上一帧的框，
    零件一动框就掉队；直接换成预测又会偶发跑飞。这里取中间：预测位置离上帧
    实测位置在 1.2 个框对角线以内就用预测（平滑跟住），超了就还守上帧。
    """
    by_name = {item.get("name"): item for item in pred if item.get("name")}
    out = []
    for item in base:
        other = by_name.get(item.get("name"))
        if other is None:
            out.append(item)
            continue
        bx1, by1, bx2, by2 = item["box"]
        px1, py1, px2, py2 = other["box"]
        diag = (((bx2 - bx1) ** 2 + (by2 - by1) ** 2) ** 0.5) or 1.0
        dx = (px1 + px2 - bx1 - bx2) / 2.0
        dy = (py1 + py2 - by1 - by2) / 2.0
        if (dx * dx + dy * dy) ** 0.5 <= diag * limit:
            out.append(other)
        else:
            out.append(item)
    return out


def main():
    args = build_parser().parse_args()
    detect = not args.no_detect

    if args.probe:
        probe_modes(args.camera, args.backend, args.fourcc)
        return

    if args.width and args.height:
        width, height = args.width, args.height
    else:
        try:
            width, height = (int(v) for v in args.mode.lower().split("x"))
        except ValueError:
            raise SystemExit(f"--mode 格式应为 宽x高，例如 2560x960，收到 {args.mode!r}")

    # 视频源：--source 给的是视频/图片文件时走离线路径，否则开相机
    source_path = Path(args.source).expanduser() if args.source else None
    if source_path is not None:
        # 相对路径按"当前工作目录"解析；找不到再试项目根目录，并打印解析结果
        if not source_path.is_absolute() and not source_path.is_file():
            source_path = ROOT / source_path
        source_path = source_path.resolve()
    is_image = bool(source_path and source_path.suffix.lower() in IMAGE_SUFFIXES)
    is_video = bool(source_path and not is_image)
    if source_path and not source_path.is_file():
        raise SystemExit(f"找不到文件：{source_path}\n"
                         f"  已按「当前目录」和「项目根 {ROOT}」查找过；"
                         f"请检查路径或改用绝对路径")

    if is_image:
        frame0 = cv2.imdecode(np.fromfile(str(source_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame0 is None:
            raise SystemExit(f"图片读取失败：{source_path}")
        info = {"width": frame0.shape[1], "height": frame0.shape[0], "fps": 0.0,
                "fourcc": "IMG"}
        cap = None
        print(f"图片源 {source_path.name} {info['width']}x{info['height']}")
    elif is_video:
        cap = cv2.VideoCapture(str(source_path))
        if not cap.isOpened():
            raise SystemExit(f"视频打不开：{source_path}")
        info = {"width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                "fps": cap.get(cv2.CAP_PROP_FPS) or 0.0,
                "fourcc": fourcc_str(cap.get(cv2.CAP_PROP_FOURCC))}
        print(f"视频源 {source_path.name} {info['width']}x{info['height']} @{info['fps']:.1f}")
    else:
        cap, info = open_camera(args.camera, args.backend, width, height, args.fps,
                                args.fourcc, args.buffersize)
        print(f"请求 {width}x{height}@{args.fps} {args.fourcc} → "
              f"实际 {info['width']}x{info['height']} "
              f"@{info['fps']:.1f} {info['fourcc']}")
        if info["fourcc"].upper() != args.fourcc.upper():
            print(f"警告：相机未按 {args.fourcc} 协商（当前 {info['fourcc']}）；"
                  "YUY2 在 2560x960 下仅 5 FPS，会非常卡。可试 --backend msmf 或降分辨率。")
        if (info["width"], info["height"]) != (width, height):
            print(f"警告：实际分辨率与请求不一致，驱动可能回退到了默认模式")

    if args.fps_test and cap is not None:
        for _ in range(args.warmup):                      # 预热
            cap.read()
        count, start, shape = 0, time.time(), None
        for _ in range(args.fps_test):
            ok, frame = cap.read()
            if not ok:
                break
            view = take_right(frame, args.layout)          # 与实时流程相同的处理量
            if args.resize and args.resize != view.shape[1]:
                scale = args.resize / float(view.shape[1])
                view = cv2.resize(view, (args.resize, int(round(view.shape[0] * scale))),
                                  interpolation=cv2.INTER_AREA)
            _ = draw_overlay(view.copy(), "fps-test")     # 计入与实时流程相同的绘制开销
            count += 1
            shape = frame.shape
        elapsed = max(time.time() - start, 1e-6)
        print(f"端到端实测：{count} 帧 / {elapsed:.2f} s = {count / elapsed:.1f} FPS"
              f"（{info['width']}x{info['height']} {info['fourcc']}）")
        cap.release()
        return

    # 识别准备：料盘分割方式 + 零件模型，参数全部来自命令行
    green_lo = tuple(args.green_lo)
    green_hi = tuple(args.green_hi)
    zone_mode = args.zone_mode
    label_font = load_cjk_font(args.label_size) if detect else None
    # 阶段标签单独大一号：屏上最要紧的就是"装到第几步"，小了根本看不清
    stage_font = load_cjk_font(args.stage_label_size) if detect else None
    # 结论类文字（零件完整性、装配到第几步）单独用大一号字体，屏上更醒目
    verdict_font = load_cjk_font(args.verdict_size) if detect else None
    # 屏幕层 HUD 用的字号（直接按屏幕分辨率渲染，比缩小的画面文字清楚）
    hud_small = load_cjk_font(24) if detect else None
    hud_big = load_cjk_font(34) if detect else None
    # 区域来源：--zones 手工指定 → zones.json（上次锁定的结果）→ 都没有就自动识别
    zone_file = Path(args.zones_file).expanduser() if args.zones_file else \
        ROOT / DEFAULT_ZONES_FILE
    if not zone_file.is_absolute():
        zone_file = ROOT / zone_file
    preset_zones = parse_zones(args.zones) if args.zones else load_zones(zone_file)
    zone_source = ("命令行 --zones" if args.zones else
                   (f"{zone_file.name}（上次锁定的）" if preset_zones else "自动识别中"))
    # 零件模型：--no-yolo 或加载失败都不报错退出，只是降级成"只识别料盘"
    tracker_parts = None
    stage = None
    if detect and not args.no_yolo:
        # ONNX 后端默认找同名 .onnx；其余用 .pt
        default_weights = ROOT / DEFAULT_YOLO_WEIGHTS
        if args.infer_backend == "onnx":
            default_weights = default_weights.with_suffix(".onnx")
        weights = Path(args.yolo_weights).expanduser() if args.yolo_weights else default_weights
        if not weights.is_absolute():
            weights = ROOT / weights
        tracker_parts = PartTracker(weights.resolve(), backend=args.infer_backend,
                                    conf=args.yolo_conf, iou=args.yolo_iou,
                                    imgsz=args.yolo_imgsz, device=args.yolo_device,
                                    trail_len=args.trail_len,
                                    track_max_age=args.track_max_age,
                                    kf_acc=args.kf_acc, kf_meas=args.kf_meas,
                                    server_url=args.server_url,
                                    server_token=args.server_token,
                                    jpeg_quality=args.jpeg_quality,
                                    server_timeout=args.server_timeout,
                                    wire=args.wire, window=args.http_window,
                                    result_hold=args.result_hold,
                                    track=not args.no_track)
    if detect:
        if zone_mode == "green":
            print(f"料盘识别：绿色 HSV {green_lo}~{green_hi}（--zone-mode green）")
        else:
            print(f"料盘识别：黑色料盘 V<{args.dark_v_max}，只看画面下 "
                  f"{(1.0 - args.zone_scan_top) * 100:.0f}%（顶部黑色机器臂已排除）")
        print(f"          最小面积 {args.min_area:.1%} | 区域面积门槛 {args.zone_min_area:.1%}"
              f" | 料盘判定每 {args.zone_interval} 帧"
              f"（宽 {args.zone_width or '原分辨率'}）"
              f" | YOLO 每 {args.yolo_interval} 帧"
              f"（输入宽 {args.detect_width or '原分辨率'}）")
        print(f"区域来源：{zone_source}；左→蓝框「装配区」，右→红框「物料区」"
              f"，中文字体 {'已载入' if label_font else '未找到（标签用拼音代替）'}")
        if not preset_zones:
            print(f"          自动识别：连续 {args.zone_lock_frames} 帧都认出两个料盘就锁定"
                  + (f"并写入 {zone_file.name}" if not args.no_zone_save else ""))
            print("          锁不准就用手工指定：--zones \"x1,y1,x2,y2;x1,y1,x2,y2\""
                  "（前=左=装配区，后=右=物料区）")
        if tracker_parts is not None:
            print(tracker_parts.describe())
            if not tracker_parts.enabled:
                print(f"  → 已降级为「只识别料盘」：{tracker_parts.runner.error}")
                if args.infer_backend == "http":
                    print("     先在电脑上起服务：")
                    print("       D:\\anaconda3\\envs\\yolo26\\python.exe server\\run_server.py "
                          "--host 0.0.0.0")
                    print(f"     再确认树莓派能访问 {args.server_url}"
                          "（防火墙放行 / 同一网段）")
                else:
                    print("     用 yolo26 环境跑可启用本机零件跟踪："
                          "D:\\anaconda3\\envs\\yolo26\\python.exe edge\\run_edge.py")
        else:
            print("零件跟踪：已用 --no-yolo 关闭")

        # ---- 阶段识别：基础视觉（旋转遍历 + 模板匹配），只吃装配区裁剪图 ----
        # 和上面零件跟踪并列共存：一个管"每件零件在哪"，一个管"装到第几步"，互不等待。
        stage_worker = None          # 后台识别线程（stage 没启用就是 None）
        part_counter = None          # 数零件定阶段（4 类零件少几个 = 第几步）
        hand_feed = None             # 电脑端 21 关键点（MediaPipe）低速拉取
        touch = None                 # 触摸屏（屏幕右下角的按钮用）
        screw = None                 # 支撑杆拧紧计转
        screw_rect = None            # 按钮在 view 坐标里的位置
        area_check = None            # 零件面积检查（缺陷识别 1）
        side_result = None           # 罗盘正反（缺陷识别 2）
        if args.no_stage:
            print("阶段识别：已用 --no-stage 关闭")
        else:
            stage_dir = Path(args.stage_dir).expanduser()
            if not stage_dir.is_absolute():
                stage_dir = ROOT / stage_dir
            if args.stage_method == "cascade":
                stage = CascadeStageMatcher.from_directory(
                    stage_dir, ref_size=max(args.stage_size * 4, 128),
                    min_score=args.stage_min_score,
                    kp_gate=args.stage_kp_gate,
                    min_inliers=args.stage_min_inliers,
                    edges=args.stage_edges,
                    nn_max_dist=args.stage_nn_max_dist,
                    nn_kwargs={"margin": args.stage_nn_margin})
            elif args.stage_method == "sift":
                stage = SiftStageMatcher.from_directory(
                    stage_dir, ref_size=max(args.stage_size * 4, 128),
                    min_score=args.stage_min_score, edges=args.stage_edges)
            else:
                stage = StageMatcher.from_directory(
                    stage_dir, size=args.stage_size, angle_step=args.angle_step,
                    angle_range=(args.angle_min, args.angle_max),
                    refine_step=args.refine_step, margin=args.stage_margin,
                    rotate=not args.no_rotate, min_score=args.stage_min_score)
            print(stage.describe())
            if not stage.ready:
                print(f"         参考图目录：{stage_dir}")
                print("         平铺 4 张（文件名=阶段名）或每阶段建子目录放多张样本即可启用")
                stage = None
                stage_worker = _NullStageWorker()   # 本地匹配器不启用，但电脑端阶段模型还在
            else:
                window = (f"--stage-region {' '.join(str(v) for v in args.stage_region)}"
                          if args.stage_region else "锁定后的装配区框")
                print(f"         裁剪窗口：{window} | 每 {args.stage_period:.1f}s 认一次"
                      f" | 判定窗口 {args.stage_window:.1f}s（多数一致才采纳）"
                      f" | 相似度 <{args.stage_min_score:.2f} 记为 unknown")
                if args.stage_region is None:
                    print("         区域锁定前不输出阶段（没有装配区框就不知道裁哪）"
                          "；也可用 --stage-region 固定窗口")
                # 识别放后台线程：主循环到点丢一帧就走，不等那 130ms
                stage_worker = StageWorker(stage)
                print(f"         匹配在后台线程跑（主循环不被卡）；"
                      f"识别异常会打在状态栏 stage error 上")
            # 数零件定阶段：4 类零件里物料区少了几个就是第几步（比图像比对稳）
            if tracker_parts is not None:
                part_counter = PartCounter(tracker_parts.names.values(),
                                           memory=args.part_memory)
                if not args.no_part_check:
                    # 缺陷识别 1：compass 的面积（偏导求轮廓）跟基准比，超 4% 判 NG
                    area_check = AreaChecker("compass", tol=args.part_tol,
                                             window=args.part_window,
                                             calib=args.part_calib,
                                             ref=args.part_area_ref,
                                             pos_tol=args.part_pos_tol)
        # 阶段模型最近一次出结果的时间：模型和"数零件"不要混在同一票里
        last_model_ts = 0.0

    save_dir = Path(args.save_dir).expanduser()
    if not save_dir.is_absolute():
        save_dir = ROOT / save_dir
    save_dir = ensure_dir(save_dir.resolve(), "输出目录")
    print(f"项目根目录：{ROOT}")
    print(f"输出目录  ：{save_dir}")
    show_window = ((not args.snapshot) and (not args.no_window)
                   and not is_image and hasattr(cv2, "imshow") and not args.fb
                   and not getattr(args, "window", False))
    if show_window:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    elif args.fb:
        print(f"framebuffer 输出：{args.fb}")
    else:
        print("无 GUI 或使用 --snapshot/图片源：只保存图像，不显示窗口")

    # 外接屏（framebuffer）：树莓派 Lite 没装 X，cv2.imshow 不可用，直接把画面写 /dev/fb0
    fb_screen = FbWriter(args.fb, mode=args.fb_mode, rotate=args.fb_rotate) if args.fb else None
    win_screen = None
    if fb_screen is None and getattr(args, "window", False):
        win_screen = WindowScreen(1024, 600, title="装配工位")
        print(f"          屏幕 {win_screen.describe()}")
    if fb_screen is not None:
        print(f"          屏幕 {fb_screen.describe()}")
    screen_out = fb_screen if fb_screen is not None else win_screen

    # ---- 手部关键点：优先用电脑端 MediaPipe 的 21 点（5Hz 拉取，不影响主链路）----
    if not args.no_hand and args.infer_backend == "http" and args.server_url:
        hand_feed = HandFeed(args.server_url, hz=args.hand_hz)
        print(f"手部关键点：GET {args.server_url.rstrip('/')}/hand（{args.hand_hz:g}Hz）")

    # ---- 手部跟踪（本机算，不占网络带宽）----

    # ---- 触摸屏 + 支撑杆计转（都在树莓派本地跑，不依赖电脑）----
    # 色标颜色的 HSV 区间（订书机红色最稳；绿色/蓝色给备选）
    MARKER_HSV = {
        "red":   ((0, 120, 90), (12, 255, 255)),
        "green": ((40, 90, 90), (85, 255, 255)),
        "blue":  ((95, 110, 90), (130, 255, 255)),
    }
    marker_hsv = MARKER_HSV.get(args.marker) if args.marker != "off" else None
    # 红点计圈的圆心是**固定值**（现场标定：红点绕 (356,346) 转），不再自动求
    rod_xy = tuple(args.rod_xy) if args.rod_xy else (356, 346)
    rod_dot = (RodDot(direction=args.rod_dir, log_path=args.rod_log or "",
                      center_xy=rod_xy)
               if args.screw_mode == "dot" else None)
    rod_dot_ts = 0.0
    rod_dot_last = None
    screw = ScrewTurns(min_turns=args.screw_min_turns, target_max=args.screw_max_turns,
                       stop_seconds=args.screw_stop, marker_hsv=marker_hsv)
    if marker_hsv:
        print(f"支撑杆计转：色标模式（{args.marker}）")
    else:
        print("支撑杆计转：**偏心运动模式**（帧间差 + 半径加权，不用任何标记）")
    if not args.no_touch:
        scr_w = screen_out.width if screen_out is not None else 1024
        scr_h = screen_out.height if screen_out is not None else 600
        touch = TouchReader(device=args.touch_dev, width=scr_w, height=scr_h)
        if touch.start():
            print(f"触摸屏：{args.touch_dev} | 原始 x{touch.raw_x_range} y{touch.raw_y_range}"
                  f" → 屏幕 {scr_w}x{scr_h}")
        else:
            print(f"触摸屏不可用：{touch.error}（按钮照画，但点不了）")
            touch = None

    # 相机取帧放进独立线程：解码 20.8ms 不再阻塞主循环（只对实时相机，视频文件要顺序读）
    grabber = FrameGrabber(cap, timeout=args.server_timeout) if (cap is not None and not is_video) else None
    last_serial = -1
    frame_stamp = 0.0
    # ---- 画面跟着结果走 ----
    # sync_ring：seq -> (那一帧, 那一帧时刻的框, 采集时刻)。结果回来时按 ref_seq 取对应帧，
    # 这样"屏幕上看到的画面"和"画在上面的框"永远是同一时刻的，代价是整屏慢约一个网络往返。
    sync_display = not args.no_sync_display
    # 环形缓冲：seq -> (那一帧, 那一帧时刻的框, 采集时刻)。按"时间"淘汰，
    # 不是按帧数——网络往返 500ms 时，8 帧（0.27s）根本盖不住，结果永远找不到对应帧，
    # 只能退回实时帧，看起来就"框和画面对不上 + 跳"。
    sync_ring: "OrderedDict[int, tuple]" = OrderedDict()
    assembled_step = 0               # 已经确认完成的装配步数（手离开物料区时锁定）
    material_occluded = False        # 上一帧物料区是否被遮
    sync_hits = sync_misses = 0
    sync_matched = sync_fallback = 0   # 帧↔框对齐命中 / 退回外推
    sync_noseq = sync_nohit = 0        # 这帧没提交 / 结果还没回来
    dbg_dropped = dbg_sent = 0
    display_stamp = 0.0
    display_seq = -1                 # 已经显示到哪一帧：只许往前，不许倒退
    play_seq = 0                     # 入队用的本地帧号（不依赖网络是否发出去）
    last_display = None              # 上一帧显示内容，乱序时复用它而不是跳回实时帧
    last_matched = None              # 上一帧对齐到的检测（水位不足时复用）
    last_area_log = 0.0
    area_ng_streak = 0          # 完整性当前连续不合格帧数
    side_ng_streak = 0          # 罗盘当前连续装反帧数
    area_ng_max = 0             # 本次会话里最长的一段连续不合格
    side_ng_max = 0             # 本次会话里最长的一段连续装反
    # 顶部零件红点计圈：默认服务端算（老代码），监视台切到「端侧」才在树莓派算
    top_edge = EdgeTopSpin()
    top_mode = {"where": str(getattr(args, "top_mode", None) or "server")}
    top_log_at = 0.0

    def _mode_poll():
        """每 3 秒问一次电脑端：顶部计圈现在放哪算（/mode）。"""
        last = None
        while True:
            try:
                import urllib.request as _ur
                url = (args.server_url or "").rstrip("/") + "/mode"
                with _ur.urlopen(url, timeout=3) as _resp:
                    _data = json.loads(_resp.read().decode("utf-8"))
                _tt = _data.get("top_turns") or {}
                top_mode["turns"] = float(_tt.get("turns") or 0.0)
                top_mode["target"] = float(_tt.get("target") or 2.0)
                where = str(_data.get("top_mode") or "server")
                if where != last:
                    last = where
                    top_mode["where"] = where
                    label = "端侧（树莓派算）" if where == "edge" else "服务端（电脑算）"
                    print(f"[模式] 顶部计圈 → {label}", flush=True)
            except Exception:
                pass
            time.sleep(3.0)

    threading.Thread(target=_mode_poll, name="mode", daemon=True).start()

    def _power_watch():
        """供电不足/过热降频时提醒一句（树莓派会从 1.8GHz 掉到 600MHz，画面立刻卡）。"""
        last_low = None
        while True:
            freq = mhz = 0
            try:
                freq = int(Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
                           .read_text().strip())
                mhz = freq // 1000
            except Exception:
                pass
            low = 0 < mhz < 1000
            if last_low is None:
                last_low = low
            elif low != last_low:
                last_low = low
                if low:
                    print(f"[电源] CPU 被压到 {mhz} MHz（欠压/过热降频），画面会变卡；"
                          f"检查 5V/3A 电源和线", flush=True)
                else:
                    print(f"[电源] CPU 恢复 {mhz} MHz", flush=True)
            time.sleep(20.0)

    threading.Thread(target=_power_watch, name="power", daemon=True).start()

    def _push_mode(which):
        """把本端选的模式告诉电脑端（/mode）。启动时和点按钮时都走这里。"""
        def _req():
            try:
                import urllib.request as _ur
                url = (args.server_url or "").rstrip("/") + f"/mode?top={which}"
                _ur.urlopen(url, timeout=3).read()
            except Exception:
                pass
        threading.Thread(target=_req, daemon=True).start()

    if getattr(args, "top_mode", None):      # 开机选择页选了模式：先告诉服务端
        _push_mode(top_mode["where"])

    def _set_mode(which):
        """树莓派屏幕上点「云端」「本地」：立刻生效，再异步通知电脑端。"""
        top_mode["where"] = which
        label = "本地（树莓派算）" if which == "edge" else "云端（电脑算）"
        print(f"[模式] 顶部计圈 → {label}", flush=True)
        _push_mode(which)

    last_reconnect = 0.0        # 上次尝试重连识别服务的时间
    prof_body = prof_draw = 0.0  # 主循环体 / 画屏 累计耗时（定位帧率瓶颈用）
    draw_interval = (1.0 / float(args.draw_fps)) if float(args.draw_fps) > 0 else 0.0
    last_draw_ts = 0.0          # 上次真正画屏的时间（画屏节流用）
    prof_n = 0                   # 这 5 秒跑了几轮
    screen_rec = ScreenRecorder(
        server_url=(args.server_url or ""),
        fps=float(getattr(args, "rec_fps", 12.0) or 12.0))

    # 开机就把常驻录屏进程备好（import cv2 要 3~4 秒，按键时才起会吞掉开头几秒）
    import threading as _thr
    _thr.Thread(target=screen_rec.prewarm, daemon=True).start()

    def _rec_start():
        """开录并等编码器就绪，跑在后台线程里，不卡主循环。"""
        nonlocal recording
        path = screen_rec.start()
        if path:
            print(f"[录像] 开始录屏幕（带框和 UI）→ {path}", flush=True)
        else:
            recording = False
            print(f"[录像] 开不了：{screen_rec.error}", flush=True)

    def _rec_stop():
        """停止录屏并把文件传到电脑（跑在后台线程里，不卡主循环）。"""
        result = screen_rec.stop()
        if result.get("ok"):
            mb = result.get("bytes", 0) / 1048576.0
            print(f"[录像] 已保存 {result.get('path')}（{mb:.1f} MB）", flush=True)
            print(f"[录像] {result.get('message') or '没上传'}", flush=True)
        else:
            print(f"[录像] 没录成：{result.get('message')}", flush=True)

    side_log_at = 0.0           # 上次打印罗盘环状得分的时间
    side_log_label = None       # 上次打印的判定（变化时立刻打）
    overall_verdict = None      # 总判定结果（点"判定"按钮后才有值）
    recording = False           # 电脑端是否正在录像
    force_initial_until = 0.0   # 重置后这几秒内强制按 step0 处理（让完整性重新测）
    integrity_locked = None     # 按"质检结束"后锁定的完整性结论 (ok, ratio)
    # ---- 接收缓冲的"一次性预充" ----
    # 启动阶段先攒够 --preroll 帧（约 0.1~0.3 秒）再开始出图，避免开局抖动/空跳；
    # 攒够之后这个判断就永久关掉，不再影响后续显示。
    preroll_done = args.preroll <= 0
    preroll_deadline = time.time() + max(args.preroll_timeout, 0.1)

    frame_count, last_time, last_count, fps_now = 0, time.time(), 0, 0.0
    last_report = 0.0
    tick_period = (1.0 / args.loop_fps) if args.loop_fps and args.loop_fps > 0 else 0.0
    next_tick = time.time()                                 # 固定节拍的下一个时间点
    sharpness, brightness = 0.0, 0.0
    keys_pressed = 255                                        # 上一帧的按键（255 = 无）
    tracker_zones = ZoneTracker(hand_cover=args.hand_cover, occlude_ratio=args.occlude_ratio, zones=preset_zones,
                                zones_file=(None if (args.no_zone_save or args.zones)
                                            else zone_file),
                                lock_frames=args.zone_lock_frames,
                                cover_margin=args.cover_margin, cover_delta=args.cover_delta,
                                cover_window=args.cover_window)
    detections: list[dict] = []      # 零件检测结果；识别间隔之间沿用上一帧
    stage_result = None              # 阶段识别结果；间隔之间沿用上一次（标签不闪）
    stage_cost = 0.0                 # 上一次阶段识别的耗时（ms，Pi 上调参数看这个数）
    last_infer_ts = 0.0              # 上一次提交推理的时间（--infer-fps 用）
    last_source = None               # 最近一次提交给模型的裁剪图（面积检查在它上面量）
    last_scale, last_offset = 1.0, (0.0, 0.0)
    stage_history = deque()          # 最近 --stage-window 秒的判定：(ts, 结果)
    last_sample = None
    last_confirmed = 0.0
    stage_last_ts = 0.0              # 上一次跑阶段识别的时间（0 = 立刻跑第一次）

    # ---- 数据采集按钮：图片落到 vision_yolo_train/images/parts/ ----
    capture_enabled = not args.no_capture
    capture_root = Path(args.capture_root).expanduser().resolve() if args.capture_root else ROOT
    deck = CaptureDeck(capture_root, font=label_font, enabled=capture_enabled)
    if capture_enabled:
        # 用画面尺寸先排一次版。注意 view 在循环里才产生，这里不能引用它，
        # 所以按已知的输出尺寸造一个临时占位数组（布局只看尺寸）。
        layout_size = (frame0 if is_image
                       else np.empty((max(info["height"], 1), max(info["width"], 1), 3),
                                     dtype=np.uint8))
        deck.layout(layout_size)
        print("采集按钮（点按钮或按数字键）：")
        for name, prefix, rel, hotkey in CAPTURE_SPECS:
            folder = capture_root / rel
            start = CaptureDeck.scan_highest(folder, prefix) + 1
            print(f"   [{hotkey}] {name:10} -> {rel}\\{prefix}_N.png   从 {prefix}_{start} 续起")
        if not show_window:
            print("   提示：当前没有窗口，按钮不可用（需相机/视频源且非 --snapshot）")
        else:
            cv2.setMouseCallback(WINDOW, on_mouse, deck)
    try:
        while True:
            try:
                _t_iter = time.perf_counter()
                if is_image:                                  # 图片源只处理一帧
                    if frame_count:
                        break
                    frame, frame_count = frame0, frame_count + 1
                elif grabber is not None:
                    # 相机：从后台线程拿"最新一帧"（解码与主循环并行）
                    frame, last_serial, frame_stamp, fresh = grabber.read(last_serial)
                    if frame is None:
                        print(f"读取画面失败（{grabber.error or '相机没有输出'}）")
                        break
                    frame_count += 1
                    if frame_count <= args.warmup or float(frame[::8, ::8].mean()) < 12:
                        continue
                else:
                    ok, frame = cap.read()
                    if not ok:
                        # 视频文件读完是正常结束；相机读不到才是真故障
                        print(f"视频结束，共处理 {frame_count} 帧" if is_video else "读取画面失败")
                        break
                    frame_count += 1
                    if frame_count <= args.warmup or float(frame[::8, ::8].mean()) < 12:
                        continue                              # 抽样亮度：比整帧 mean 快一个量级

                view = take_right(frame, args.layout)
                if args.resize and args.resize != view.shape[1]:
                    scale = args.resize / float(view.shape[1])
                    view = cv2.resize(view, (args.resize, int(round(view.shape[0] * scale))),
                                      interpolation=cv2.INTER_AREA)
                # 采集用的干净帧：在画任何东西（ROI/区域框/零件框/状态栏/按钮）之前留一份。
                # 采集时默认存这一份，免得把误识别的框烧进训练数据。
                clean_view = view.copy() if capture_enabled else None
                if args.roi_px:
                    x, y, w, h = args.roi_px
                    cv2.rectangle(view, (x, y), (x + w, y + h), (0, 255, 0), 2)

                # ---------------- 料盘区域：每 --zone-interval 帧量一次 ----------------
                # 掩码可以在缩小图上算（--zone-width），Pi 上省 CPU；框会换算回原分辨率。
                now = time.time()
                # 第 1 帧强制跑一次：图片源只有一帧，否则永远轮不到；视频源也能立刻出框
                if detect and (frame_count == 1
                               or frame_count % max(args.zone_interval, 1) == 0):
                    zone_input, zone_scale = prepare_detect_input(view, args.zone_width)
                    mask = zone_mask(zone_input, zone_mode, green_lo=green_lo,
                                     green_hi=green_hi, v_max=args.dark_v_max,
                                     scan_top=args.zone_scan_top)
                    # 填充率门槛按模式给：黑料盘中间有大圆凹槽，填充率天然偏低，
                    # 沿用绿料盘时代的 0.55 会把料盘整个滤掉。
                    fill_floor = (GREEN_MIN_FILL_RATIO if zone_mode == "green"
                                  else DEFAULT_TRAY_MIN_FILL)
                    # 注意：这里用**原始**暗色掩膜。料盘顶部的反光会把掩膜挖掉一块，
                    # 但那是"开口"不是"洞"，闭运算补不回来；框的尺寸由后面的
                    # normalize_tray_boxes（两个同型号方盘的先验）修正。
                    boxes = contours_to_boxes(mask, zone_input.shape[1], zone_input.shape[0],
                                              min_area_ratio=args.min_area,
                                              min_fill_ratio=fill_floor,
                                              merge_gap=args.merge_gap)
                    # 桌面上的小杂物按面积滤掉，否则它会抢走"物料区"的框
                    zone_area = float(zone_input.shape[0] * zone_input.shape[1])
                    zone_floor = args.zone_min_area * zone_area
                    boxes = [b for b in boxes if b[4] >= zone_floor]
                    # 遮挡判据二要用 V 通道（绿料盘模式用不到，省一次转换）
                    v_channel = (cv2.cvtColor(zone_input, cv2.COLOR_BGR2HSV)[:, :, 2]
                                 if zone_mode != "green" else None)
                    tracker_zones.update(boxes, mask, zone_area, v_channel, zone_scale)
                    # 装配区框内的零件不跟踪（放进去就装好了，静态的）
                    if tracker_parts is not None:
                        r = tracker_zones.region("装配区")
                        tracker_parts.exclude_rect = ((r[0], r[1], r[0] + r[2], r[1] + r[3])
                                                      if r else None)

                # ---------------- 零件：每 --yolo-interval 帧跑一次 YOLO + 每帧卡尔曼预测 ----
                submitted_now = False
                hands_kp = []
                stage_num = stage_number(stage_result, assembled_step)
                tray_names = set()
                area_gate = screw_gate = False
                _zone_mat = tracker_zones.region("物料区")
                hud_rows = []
                hud_step = "待识别"
                hud_done = 0
                hud_btn_state, hud_btn_text, hud_ratio = "idle", "", 0.0
                hud_verdict = None
                submit_seq = 0                     # 这一帧在电脑端的帧号（没提交就是 0）
                if detect and tracker_parts is not None:
                    # 两种节流：按帧数（--yolo-interval）或按时间（--infer-fps）。
                    # 链路差的时候按帧数塞会把 TCP 窗口灌满，帧就变成"一阵一阵到"，
                    # 识别看起来就是断断续续；按秒限速能让到达变平整。
                    if args.infer_fps > 0:
                        due = (time.time() - last_infer_ts) >= (1.0 / args.infer_fps)
                    else:
                        due = frame_count == 1 or frame_count % max(args.yolo_interval, 1) == 0
                    if due:
                        last_infer_ts = time.time()
                        # 只上传"工作区"（--upload-crop）：面积小 → JPEG 小、编码快，
                        # 而且模型在同样 imgsz 下看到的零件更大更准。
                        crop = args.upload_crop
                        if crop:
                            cx, cy, cw, ch = crop
                            # 注意：行是 y 方向（高 ch），列是 x 方向（宽 cw）；原来写反了
                            x0, y0 = max(0, cx), max(0, cy)
                            source = view[y0:y0 + ch, x0:x0 + cw]
                            if source.size == 0:            # 裁到画面外了，退回整幅
                                source, offset = view, (0.0, 0.0)
                            else:
                                offset = (float(x0), float(y0))
                        else:
                            source, offset = view, (0.0, 0.0)
                        detect_input, detect_scale = prepare_detect_input(source, args.detect_width)
                        last_source, last_scale, last_offset = source, detect_scale, offset
                        tracker_parts.detect(detect_input, detect_scale, offset,
                                             view_size=(view.shape[1], view.shape[0]))
                        submitted_now = True
                        submit_seq = getattr(tracker_parts, "last_seq", 0) or 0
                        # --snapshot + http 后端：结果要一个来回才到，单帧抓图会存出"没框"的图。
                        # 这里再提交几次直到拿到结果（只影响一次性抓图，实时预览不受影响）。
                        if args.snapshot and tracker_parts.runner.remote is not None:
                            deadline = time.time() + max(args.server_timeout, 1.0)
                            while time.time() < deadline and not tracker_parts.tracks:
                                time.sleep(0.03)
                                tracker_parts.detect(detect_input, detect_scale, offset,
                                                     view_size=(view.shape[1], view.shape[0]))
                    detections = tracker_parts.tick()      # 每帧都跑：预测补框，显示才连贯
                    # 料盘（物料区）上还剩哪些件 —— 门控全部改成看这个
                    if _zone_mat is not None:
                        mx_, my_, mw_, mh_ = _zone_mat
                        for _d in detections:
                            if _d.get("predicted"):
                                continue
                            _b = _d["box"]
                            _cx = (_b[0] + _b[2]) * 0.5
                            _cy = (_b[1] + _b[3]) * 0.5
                            if mx_ <= _cx <= mx_ + mw_ and my_ <= _cy <= my_ + mh_:
                                tray_names.add(_d["name"])
                    # 完整性：罗盘还在料盘上时才测
                    area_gate = "compass" in tray_names
                    # 计圈：支撑杆已经从料盘拿走、罗盘还在料盘上（正在装支撑杆）
                    screw_gate = ("compass" in tray_names and "support" not in tray_names)
                    # ---- 手部：肤色分割 + 卡尔曼跟踪，并把"手在各区域的占比"写回区域状态 ----
                    hands = []
                    keypoints = []
                    hands_kp = []                     # 每只手的 21 点（view 坐标）
                    if hand_feed is not None:
                        ox_, oy_ = last_offset
                        sc_ = last_scale or 1.0
                        for pts_crop, _conf_k in hand_feed.latest_hands():
                            pts = [(p[0] / sc_ + ox_, p[1] / sc_ + oy_) for p in pts_crop]
                            if pts:
                                hands_kp.append(pts)
                        keypoints = list(hands_kp[0]) if hands_kp else []
                    # ① 电脑端 MediaPipe（21 点 → 手框）优先
                    #    两个来源：检测槽里的 cls=4，或者尾部 6 字节压缩手框（槽被零件占满时）
                    model_hand = getattr(tracker_parts, "hand_box", None)
                    if model_hand is None and tracker_parts is not None:
                        remote_hand = tracker_parts.runner.remote
                        if remote_hand is not None:
                            raw_box = remote_hand.hand_box
                            if raw_box:
                                ox_, oy_ = last_offset
                                sc_ = last_scale or 1.0
                                model_hand = (raw_box[0] / sc_ + ox_, raw_box[1] / sc_ + oy_,
                                              raw_box[2] / sc_ + ox_, raw_box[3] / sc_ + oy_)
                    if model_hand is not None:
                        hands = [{"box": model_hand, "conf": 1.0, "track_id": -1,
                                  "trail": [], "predicted": False, "from": "mediapipe"}]
                    # 有 21 关键点时，用关键点外接框算区域占比（比肤色框准，且不画框）
                    # 关键点覆盖率每帧先清掉：手离开时必须能回到 0，
                    # 否则状态会停在"取料中"不动（之前就是这个 bug）
                    for zone in tracker_zones.zones:
                        zone["kp_ratio"] = None
                    if hands_kp:
                        hands = []
                        for pts in hands_kp:
                            kx = [p[0] for p in pts]; ky = [p[1] for p in pts]
                            hands.append({"box": (min(kx), min(ky), max(kx), max(ky)),
                                          "conf": 1.0, "track_id": -1, "trail": [],
                                          "predicted": False, "from": "mediapipe"})
                        for zone in tracker_zones.zones:
                            box = zone.get("box")
                            if box is None:
                                continue
                            zx1, zy1, zx2, zy2 = box
                            best = 0.0
                            for hand in hands:
                                hx1, hy1, hx2, hy2 = hand["box"]
                                ix1, iy1 = max(hx1, zx1), max(hy1, zy1)
                                ix2, iy2 = min(hx2, zx2), min(hy2, zy2)
                                area = max(1e-6, (hx2 - hx1) * (hy2 - hy1))
                                if ix2 > ix1 and iy2 > iy1:
                                    best = max(best, (ix2 - ix1) * (iy2 - iy1) / area)
                            zone["kp_ratio"] = best
                    # ---- 罗盘正反：有 compass 检测就判一次（相对亮度比，抗光照）----
                if screw is not None:
                    # 只看**装配区里**的罗盘：物料区那颗还没装，判它没意义
                    zone_asm = (tuple(args.stage_region) if args.stage_region
                                else tracker_zones.region("装配区"))

                    def _in_asm(box):
                        if zone_asm is None:
                            return False
                        ax_, ay_, aw_, ah_ = zone_asm
                        cx_ = (box[0] + box[2]) * 0.5
                        cy_ = (box[1] + box[3]) * 0.5
                        return ax_ <= cx_ <= ax_ + aw_ and ay_ <= cy_ <= ay_ + ah_

                    asm_parts = [d for d in detections
                                 if not d.get("predicted") and _in_asm(d["box"])]
                    top_on = any(d["name"] == "top" for d in asm_parts)
                    asm_compass = next((d for d in asm_parts if d["name"] == "compass"), None)
                    # 料盘上的罗盘也判（装之前看最清楚），装配区里优先
                    if asm_compass is None and _zone_mat is not None:
                        mx_, my_, mw_, mh_ = _zone_mat
                        for _d in detections:
                            if _d.get("predicted") or _d["name"] != "compass":
                                continue
                            _b = _d["box"]
                            _cx = (_b[0] + _b[2]) * 0.5
                            _cy = (_b[1] + _b[3]) * 0.5
                            if mx_ <= _cx <= mx_ + mw_ and my_ <= _cy <= my_ + mh_:
                                asm_compass = _d
                                break
                    # 顶盖还没盖上的时候判一次，判出来就**锁住**：
                    # 顶盖一盖上罗盘看不见了，提示不能跟着消失
                    if not top_on and asm_compass is not None:
                        label, ratio = compass_side(view, asm_compass["box"])
                        if label is not None:
                            side_result = (label, ratio)
                            side_ng_streak = side_ng_streak + 1 if label != "front" else 0
                            side_ng_max = max(side_ng_max, side_ng_streak)
                            now_s = time.time()
                            if label != side_log_label or now_s - side_log_at >= 2.0:
                                side_log_at, side_log_label = now_s, label
                                print(f"[罗盘] {'正面' if label == 'front' else '反面'}"
                                      f"（环状得分 {ratio:.2f}）", flush=True)

                # ---- 顶部零件红点计圈（端侧模式才算；服务端模式由电脑算）----
                if top_mode["where"] == "edge":
                    top_box = next((d["box"] for d in detections
                                    if d["name"] == "top" and not d.get("predicted")),
                                   None)
                    if top_box is not None:
                        st_top = top_edge.update(view, top_box)
                        now_top = time.time()
                        if st_top["seen"] and now_top - top_log_at >= 2.0:
                            top_log_at = now_top
                            print(f"[顶部计圈]（端侧）{st_top['turns']:.2f}/"
                                  f"{st_top['target']:g} 圈（红点 r={st_top['radius']:.0f}px，"
                                  f"耗时 {st_top['cost_ms']:.2f} ms）", flush=True)

                # ---- 触摸按钮 + 支撑杆计转（本机逻辑，不走网络）----
                    if touch is not None and screw is not None:
                        # 按钮画在屏幕的 HUD 上，直接用屏幕坐标判定
                        _lay = hud.layout(scr_w, scr_h)
                        bx1, by1, bw_, bh_ = _lay["button"]
                        bx2, by2 = bx1 + bw_, by1 + bh_
                        rx1, ry1, rw_, rh_ = _lay["button_reset"]
                        rx2, ry2 = rx1 + rw_, ry1 + rh_
                        sx1, sy1, sw_, sh_ = _lay["button_start"]
                        sx2, sy2 = sx1 + sw_, sy1 + sh_
                        fx1, fy1, fw_, fh_ = _lay["button_finish"]
                        fx2, fy2 = fx1 + fw_, fy1 + fh_
                        jx1, jy1, jw_, jh_ = _lay["button_judge"]
                        jx2, jy2 = jx1 + jw_, jy1 + jh_
                        vx_r, vy_r, vw_r, vh_r = _lay["button_record"]
                        vx_r2, vy_r2 = vx_r + vw_r, vy_r + vh_r
                        ax_r, ay_r, aw_r, ah_r = _lay["button_reset_all"]
                        ax_r2, ay_r2 = ax_r + aw_r, ay_r + ah_r
                        qx_r, qy_r, qw_r, qh_r = _lay["button_qc"]
                        qx_r2, qy_r2 = qx_r + qw_r, qy_r + qh_r
                        ex1, ey1, ew_, eh_ = _lay["button_exit"]
                        ex2, ey2 = ex1 + ew_, ey1 + eh_
                        cx1, cy1, cw_, ch_ = _lay["top_cloud"]
                        lx1, ly1, lw_, lh_ = _lay["top_local"]
                        cx2, cy2 = cx1 + cw_, cy1 + ch_
                        lx2, ly2 = lx1 + lw_, ly1 + lh_
                        screw_rect = (bx1, by1, bx2, by2)  # 兼容旧变量
                        for tx, ty, pressed in touch.poll():
                            if not pressed:
                                continue
                            if (ex1 <= tx <= ex2 and ey1 <= ty <= ey2):
                                print("[退出] 点了「退出」", flush=True)
                                raise SystemExit(0)
                            if cx1 <= tx <= cx2 and cy1 <= ty <= cy2:
                                _set_mode("server")
                                continue
                            if lx1 <= tx <= lx2 and ly1 <= ty <= ly2:
                                _set_mode("edge")
                                continue
                            if rx1 <= tx <= rx2 and ry1 <= ty <= ry2:
                                if area_check is not None:
                                    area_check.reset_calibration()
                                    print("[缺陷] 手动重置标定：接下来 10 帧重新取基准",
                                          flush=True)
                                continue
                            if sx1 <= tx <= sx2 and sy1 <= ty <= sy2:
                                if not screw_gate:
                                    print(f"[螺丝] 料盘上：{sorted(tray_names) or '空'}，"
                                          f"计圈条件：支撑杆已拿走、罗盘还在料盘",
                                          flush=True)
                                elif not screw.running:
                                    screw.start()
                                    if rod_dot is not None:
                                        rod_dot.reset()
                                    print("[螺丝] 开始装配：统计圈数，目标 ≥ "
                                          f"{screw.min_turns:g} 圈", flush=True)
                                continue
                            if qx_r <= tx <= qx_r2 and qy_r <= ty <= qy_r2:
                                # 完整性检验结束：把当前结论锁下来（一按就出结果）
                                if (area_check is not None and area_check.calibrated
                                        and area_check.judged > 0):
                                    integrity_locked = (bool(area_check.ok),
                                                        float(area_check.ratio))
                                    print(f"[质检] 完整性 {area_check.describe()} → 已锁定",
                                          flush=True)
                                else:
                                    integrity_locked = None
                                    print("[质检] 还没测到完整性（罗盘不在料盘或刚重置）",
                                          flush=True)
                                continue
                            if ax_r <= tx <= ax_r2 and ay_r <= ty <= ay_r2:
                                # 一键回到初始状态
                                assembled_step = 0
                                stage_history.clear()
                                last_model_ts = 0.0
                                if part_counter is not None:
                                    part_counter.reset()
                                stage_result = None
                                side_result = None
                                overall_verdict = None
                                integrity_locked = None
                                area_ng_streak = side_ng_streak = 0
                                area_ng_max = side_ng_max = 0
                                if area_check is not None:
                                    area_check.reset_calibration()
                                if screw is not None:
                                    screw.reset()
                                if rod_dot is not None:
                                    rod_dot.reset()
                                force_initial_until = time.time() + 4.0
                                if screen_rec.running:
                                    recording = False
                                    import threading as _th2
                                    _th2.Thread(target=_rec_stop, daemon=True).start()
                                print("[重置] 已回到初始状态（步骤 0、重新标定完整性、"
                                      "计圈清零）", flush=True)
                                continue
                            if vx_r <= tx <= vx_r2 and vy_r <= ty <= vy_r2:
                                # 录的是**屏幕本身**：画面 + 检测框 + 面板 + 按钮
                                if recording or screen_rec.running:
                                    recording = False
                                    import threading as _th
                                    _th.Thread(target=_rec_stop, daemon=True).start()
                                    print("[录像] 停止录制，正在传到电脑…", flush=True)
                                else:
                                    recording = True      # 先亮起来，后台等编码器就绪
                                    import threading as _th
                                    _th.Thread(target=_rec_start, daemon=True).start()
                                continue
                            if jx1 <= tx <= jx2 and jy1 <= ty <= jy2:
                                stage_num = stage_number(stage_result)
                                if tracker_parts is not None and stage_num >= 3:
                                    label = check_tray("step3", detections, tracker_parts.names, _zone_mat)
                                    stage_num = stage_number({"label": label})
                                # 只看**按下这一刻**的最终状态：完整性合格、罗盘正面、步骤到 step3
                                bad = []
                                if integrity_locked is not None:
                                    if not integrity_locked[0]:
                                        bad.append(f"完整性不合格 "
                                                   f"{integrity_locked[1]*100:+.1f}%")
                                elif (area_check is None or not area_check.calibrated
                                        or area_check.judged <= 0):
                                    bad.append("完整性还没测到")
                                elif not area_check.ok:
                                    bad.append(f"完整性不合格 {area_check.ratio*100:+.1f}%")
                                if side_result is None:
                                    bad.append("没看到罗盘")
                                elif side_result[0] != "front":
                                    bad.append("罗盘装反")
                                if stage_num < 3:
                                    bad.append("当前步骤未确认" if stage_num < 0 else f"步骤只到 step{stage_num}")
                                if bad:
                                    overall_verdict = "不合格"
                                    print(f"[判定] 不合格：{'；'.join(bad)}", flush=True)
                                else:
                                    overall_verdict = "合格"
                                    print("[判定] 合格：完整性/罗盘/步骤 step3 都对",
                                          flush=True)
                                continue
                            if fx1 <= tx <= fx2 and fy1 <= ty <= fy2:
                                if screw.running:
                                    screw.finish()
                                    print(f"[螺丝] 结束结算：{screw.describe()}",
                                          flush=True)
                                continue
                    # 把"盘心/杆心"喂给计转（只在装配区里找；region 可能还没算，自己取一次）
                if screw is not None:
                    screw.pivot = screw.rod_point = None
                    zone_rect = (tuple(args.stage_region) if args.stage_region
                                 else tracker_zones.region("装配区"))
                    if zone_rect is not None:
                        ax_, ay_, aw_, ah_ = zone_rect
                        for det in detections:
                            if det.get("predicted"):
                                continue
                            bx1, by1, bx2, by2 = det["box"]
                            cx_, cy_ = (bx1 + bx2) * 0.5, (by1 + by2) * 0.5
                            if not (ax_ <= cx_ <= ax_ + aw_ and ay_ <= cy_ <= ay_ + ah_):
                                continue
                            if det["name"] == "base" and screw.pivot is None:
                                screw.pivot = (cx_, cy_)
                            elif det["name"] == "support":
                                screw.rod_point = (cx_, cy_)
                # 计转交给手部关键点：手掌方向跟着手转，比找杆/框心稳
                if screw is not None and screw.running and hands_kp:
                    screw.update_hand(hands_kp[0], now=time.time())
                if False and screw is not None and screw.running:
                    # ROI 选择顺序（这是之前圈数一直 0 的根因：support 常常检不到）：
                    #   ① 命令行固定的 --screw-roi
                    #   ② 装配区里的 base（杆是拧在盘上的，盘框稳定得多）
                    #   ③ support 框
                    # 默认只用**装配区中心**那一块：杆就拧在那里，位置固定，
                    # 不依赖任何检测框（实测 support 经常检不到，框一丢圈数就停）。
                    target = None
                    # 会话开始后 ROI **定死**：检测框每帧都抖，ROI 跟着抖会被当成"转动"，
                    # 这正是"有时候准有时候不准"的原因。第一次算出来就锁住。
                    if screw_roi_lock is not None:
                        target = {"box": screw_roi_lock}
                    elif args.screw_roi:
                        rx, ry, rw, rh = args.screw_roi
                        target = {"box": (rx, ry, rx + rw, ry + rh)}
                    elif region is not None:
                        # 优先用**装配区里的 base 框**：杆就拧在盘上，这块平均只有 110px，
                        # 里面几乎只有杆在动 —— 整个装配区做 ROI 会被静止的托盘稀释，
                        # 实测整区置信度只有 1.15，转起来也测不到。
                        ax, ay, aw, ah = region
                        for det in detections:
                            if det["name"] not in ("base", "support"):
                                continue
                            bx1, by1, bx2, by2 = det["box"]
                            cx_, cy_ = (bx1 + bx2) / 2, (by1 + by2) / 2
                            if ax <= cx_ <= ax + aw and ay <= cy_ <= ay + ah:
                                # 用检测框尺寸，但**以装配台中心对齐**：ROI 中心必须
                                # 正好是转轴，否则算出来的角度会跟着摆动
                                half = max(bx2 - bx1, by2 - by1) * 0.5 / args.screw_roi_ratio
                                tcx, tcy = ax + aw / 2, ay + ah / 2
                                target = {"box": (tcx - half, tcy - half,
                                                  tcx + half, tcy + half)}
                                break
                        if target is None:
                            # 兜底：以**装配台中心**为质心裁一个 1:1 方框（ROI 中心=转轴）
                            side = int(min(aw, ah) * args.screw_roi_ratio)
                            cx_, cy_ = ax + aw // 2, ay + ah // 2
                            target = {"box": (cx_ - side // 2, cy_ - side // 2,
                                              cx_ + side // 2, cy_ + side // 2)}
                    if target is not None and screw_roi_lock is None:
                        screw_roi_lock = tuple(target["box"])
                    if target is not None:
                        sx1, sy1, sx2, sy2 = target["box"]
                        pad = int(max(sx2 - sx1, sy2 - sy1) * 0.15)
                        roi = view[max(0, int(sy1) - pad):int(sy2) + pad,
                                   max(0, int(sx1) - pad):int(sx2) + pad]
                        before = screw.state
                        screw.update(roi)
                        # 每 0.5 秒打一行诊断：这一帧转了多少、置信度多少、累计多少
                        if now_stage - getattr(args, "_dbg", 0) > 0.5:
                            try:
                                args._dbg = now_stage
                            except Exception:
                                pass
                            delta_now = screw.angle if screw.angle is not None else 0.0
                            tip = getattr(screw, "_tip", None)
                            center = getattr(screw, "center", None)
                            tip_txt = (f"tip({tip[0]:.0f},{tip[1]:.0f})" if tip else "tip(-)")
                            c_txt = (f"c({center[0]:.0f},{center[1]:.0f})" if center else "c(roi)")
                            print(f"[螺丝] {tip_txt} {c_txt} Δ{delta_now:+.1f}° "
                                  f"turns {screw.turns:.2f}", flush=True)
                        if screw.state != before and screw.state in (OK, NG):
                            print(f"[螺丝] 停手：{screw.describe()}", flush=True)
                # ---- 缺陷识别 1：compass 面积（偏导 → 轮廓 → 面积 → 和基准比）----
                # 什么时候测：只看**料盘上还有没有 compass**（area_gate），
                # 不再看阶段号；手挡住零件时不量（实测会偏小 9.7%）。
                # 手在不在画面里：看 MediaPipe 的手框（cls=4 或尾部 6 字节），
                # 不能用 remote.hand —— 那个是**阶段模型**的结果，只要有阶段就一直为真，
                # 结果面积检测全被跳过（"完整性一直不显示"就是这个原因）
                hand_present = bool(
                    tracker_parts is not None
                    and (getattr(tracker_parts, "hand_box", None) is not None
                         or (tracker_parts.runner.remote is not None
                             and tracker_parts.runner.remote.hand_box is not None)))
                if hand_present:
                    area_visible = False
                if (area_check is not None and submitted_now and last_source is not None
                        and not hand_present and area_gate):
                    # 只量**料盘上**那颗罗盘：手拿的、装配区那颗都不参与。
                    # 之前取"第一个 compass 检测"，两个罗盘轮换着量，读数就跳 9%。
                    target = None
                    _tcands = [d for d in detections
                               if d["name"] == "compass" and not d.get("predicted")]
                    if _tcands:
                        if _zone_mat is not None:
                            mx_, my_, mw_, mh_ = _zone_mat

                            def _in_tray(_d):
                                _b = _d["box"]
                                return (mx_ <= (_b[0] + _b[2]) * 0.5 <= mx_ + mw_
                                        and my_ <= (_b[1] + _b[3]) * 0.5 <= my_ + mh_)

                            _tray = [d for d in _tcands if _in_tray(d)]
                            target = _tray[0] if _tray else _tcands[0]
                        else:
                            target = _tcands[0]
                    area_visible = False
                    part = None
                    if target is not None:
                        # 框是 view 坐标，先换回"模型看到的那张裁剪图"的坐标再量
                        ox, oy = last_offset
                        bx1, by1, bx2, by2 = target["box"]
                        box_crop = ((bx1 - ox) / last_scale, (by1 - oy) / last_scale,
                                    (bx2 - ox) / last_scale, (by2 - oy) / last_scale)
                        # 第二版量法：亮区分割 + 亚像素面积 m00。
                        # 阈值只在第一次量到时定死，之后不跟光照/EXIF 变，读数才不跳。
                        part = measure_part(last_source, box_crop,
                                            thr=getattr(area_check, "thr", None))
                        if part is not None:
                            # 只在零件摆到"标定位置 ±10%"时才判、才显示；
                            # 拿在手上/路过画面的那些帧既不量也不显示。
                            in_pos = area_check.check_position(part["center"],
                                                               last_source.shape)
                            if in_pos is False:
                                part = None
                            elif getattr(area_check, "thr", None) is None:
                                area_check.thr = part["thr"]        # 阈值定死
                    if part is not None:
                        if True:
                            was_ok = area_check.ok
                            area_check.push(part["area"])
                            area_visible = True
                            if area_check.calibrated and area_check.judged > 0:
                                area_ng_streak = (0 if area_check.ok
                                                  else area_ng_streak + 1)
                                area_ng_max = max(area_ng_max, area_ng_streak)
                            # 每 2 秒打一行实测值：判定不动时也能看到到底量到了什么
                            now_area = time.time()
                            if now_area - last_area_log >= 2.0 and area_check.calibrated:
                                try:
                                    # 调试图：左边原窗口+轮廓，右边边缘二值图，方便人眼挑错
                                    wx, wy, ww, wh = part["window"]
                                    win = last_source[wy:wy + wh, wx:wx + ww].copy()
                                    # 画"材料掩膜"的轮廓（就是实际参与面积的那块），
                                    # 不再画边缘带的外沿（会整体偏外 2~3px）
                                    mat = part.get("mask")
                                    if mat is not None:
                                        cnts, _ = cv2.findContours(mat, cv2.RETR_EXTERNAL,
                                                                   cv2.CHAIN_APPROX_SIMPLE)
                                        cv2.drawContours(win, cnts, -1, (0, 255, 0), 2)
                                    cv2.putText(win, f"area {part['area']:.0f}",
                                                (6, 20), cv2.FONT_HERSHEY_SIMPLEX,
                                                0.55, (0, 255, 0), 1, cv2.LINE_AA)
                                    mask = part.get("mask")
                                    if mask is not None:
                                        mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
                                        hh = max(win.shape[0], mask_bgr.shape[0])
                                        ww2 = win.shape[1] + mask_bgr.shape[1] + 8
                                        canvas = np.zeros((hh, ww2, 3), np.uint8)
                                        canvas[:win.shape[0], :win.shape[1]] = win
                                        canvas[:mask_bgr.shape[0],
                                               win.shape[1] + 8:] = mask_bgr
                                    else:
                                        canvas = win
                                    cv2.imwrite("/tmp/area_debug.jpg", canvas,
                                                [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                                except Exception:
                                    pass
                                last_area_log = now_area
                                print(f"[缺陷] 实测面积 {area_check.area:.0f}"
                                      f"（基准 {area_check.ref:.0f}，"
                                      f"Δ {area_check.ratio*100:+.1f}%，"
                                      f"{'合格' if area_check.ok else '不合格'}）",
                                      flush=True)
                            if (area_check.calibrated and area_check.ok != was_ok
                                    and area_check.judged > 0):
                                tag = "合格" if area_check.ok else "不合格"
                                print(f"[缺陷] compass 轮廓面积 {area_check.area:.0f}"
                                      f"（基准 {area_check.ref:.0f}，"
                                      f"误差 {area_check.ratio*100:+.1f}%）→ {tag}", flush=True)
                # 每一帧都入队（包括因为窗口满被背压丢掉、没发给电脑的那些）。
                # 之前只存"发出去的帧"，链路一旦掉速，队列就被抽干 → 水位不足 → 画面卡住。
                if sync_display:
                    play_seq += 1
                    if True:
                        now_t = frame_stamp or time.time()
                        sync_ring[play_seq] = (view.copy(), detections, now_t,
                                               submit_seq, last_scale, last_offset)
                        # 按时间淘汰（留够覆盖 RTT 的历史），再按帧数兜底防爆内存
                        limit = now_t - max(args.sync_seconds, 0.2)
                        while sync_ring and next(iter(sync_ring.values()))[2] < limit:
                            sync_ring.popitem(last=False)
                        while len(sync_ring) > max(args.sync_max_frames, 4):
                            sync_ring.popitem(last=False)

                # ---------------- 阶段：每 --stage-period 秒认一次「装配区」 ----------------
                # 只裁装配区那一块图，跟零件框无关；用时间而不是帧数当间隔，
                # 帧率高低都不会让识别变得忽快忽慢。
                # 「连续 1 秒识别」：窗口内的判定要**多数一致**才采纳，单帧抖一下不会翻牌。
                if detect and stage_worker is not None and time.time() >= force_initial_until:
                    now_stage = time.time()
                    # 后台线程算完的结果先收进来（不阻塞主循环）
                    for _stamp, _fresh in stage_worker.drain():
                        if _stamp < force_initial_until or _stamp <= last_model_ts:
                            continue
                        stage_history.append((_stamp, _fresh))
                        stage_cost = _fresh.get("cost_ms", stage_cost)
                    if now_stage - stage_last_ts >= max(args.stage_period, 0.05):
                        stage_last_ts = now_stage
                        region = (tuple(args.stage_region) if args.stage_region
                                  else tracker_zones.region("装配区"))
                        # 先用零件类别走规则（2/3 步能直接定，还省掉 130ms 图像匹配）；
                        # 规则说"0/1 分不出"（返回 None）时才落到图像分支。
                        rule_stage, rule_reason, rule_score = (UNKNOWN, "", 0.0)
                        material_rect = tracker_zones.region("物料区")
                        # ① 先看阶段模型（电脑端 best(2).pt，类别 step_0..step_3/complete）：
                        #    结果由服务端放在下行帧的预留槽里回来，cls=阶段号。
                        counted = None
                        if part_counter is not None and region is not None:
                            counted = part_counter.update(
                                detections, tracker_parts.names, region, material_rect)
                        model_hit = None
                        remote = (tracker_parts.runner.remote
                                  if tracker_parts is not None else None)
                        hit = remote.hand if remote is not None else None
                        sample = hit.get("sample_id") if hit else None
                        if hit and (sample is None or sample != last_sample):
                            last_sample = sample
                            cls = int(hit.get("cls", -1))
                            step_names = {0: "step0", 1: "step1", 2: "step2",
                                          3: "step3", 4: "complete"}
                            if cls in step_names:
                                try:      # conf 从二进制槽里来，保险起见转成数字
                                    conf = float(hit.get("conf", 0.0) or 0.0)
                                except (TypeError, ValueError):
                                    conf = 0.0
                                # 注意顺序要和下面 `rule_stage, rule_reason, rule_score = model_hit`
                                # 一致：(标签, 说明, 分数)。之前写成 (标签, 分数, 说明)，
                                # 结果 score 拿到的是说明字符串，投票求均值就崩了。
                                model_hit = (step_names[cls],
                                             f"阶段模型 conf={conf:.2f}", conf)
                                last_model_ts = now_stage
                        if model_hit is not None:
                            rule_stage, rule_reason, rule_score = model_hit
                            checked = check_tray(rule_stage, detections, tracker_parts.names, material_rect)
                            if checked != rule_stage:
                                rule_reason += f" / tray: {rule_stage} -> {checked}"
                                rule_stage = checked
                            if stage_history and stage_history[-1][1].get("method") != "model":
                                stage_history.clear()
                        elif now_stage - last_model_ts < 3.0:
                            # 阶段模型刚才还在出结果，这会儿没框（可能被挡一下）：
                            # 保持上次结论，别让"数零件"插进来把标签打回 unknown
                            rule_stage = None
                        elif counted is not None:
                            rule_stage, rule_reason, rule_score = counted
                            if rule_stage == UNKNOWN and stage is not None and not hand_present:
                                rule_stage = None
                        elif tracker_parts is not None and region is not None:
                            rule_stage, rule_reason, rule_score = stage_from_parts(
                                detections, tracker_parts.names, region, material_rect)
                        elif stage is not None and region is not None:
                            rule_stage = None
                        if rule_stage is not None:
                            stage_history.append((now_stage, {
                                "label": rule_stage, "raw_label": rule_stage,
                                "score": rule_score, "angle": 0.0,
                                "method": ("model" if model_hit is not None else "parts"),
                                "kp": 0, "note": rule_reason}))
                            stage_cost = 0.0
                        elif region is not None and now_stage - last_model_ts >= 3:
                            # 参考图是 /save 存下来的"上传裁剪图"（900x500），
                            # 所以现场也要用同一块做匹配，否则坐标系对不上。
                            crop = args.upload_crop
                            if crop:
                                cx, cy, cw, ch = crop
                                src = view[cy:cy + ch, cx:cx + cw]
                                region_c = (region[0] - cx, region[1] - cy, region[2], region[3])
                            else:
                                src, region_c = view, region
                            # 只丢帧、不等结果：识别在后台线程里跑（cv2 计算时会放开 GIL）
                            stage_worker.submit(src.copy(), region_c, now_stage)
                    # 窗口内多数表决：票数不够就沿用上一次结论（不翻牌）
                    committed = (commit_stage(stage_history, args.stage_window, now_stage)
                                 if stage_history else None)
                    if committed is not None:
                        if committed.get("label") != (stage_result or {}).get("label"):
                            method = committed.get("method")
                            if method == "nn":
                                extra = f"距离 {committed.get('dist', 0.0):.3f}"
                            elif method in ("parts", "model"):
                                extra = committed.get("note", "")
                            else:
                                extra = f"内点 {committed.get('inliers', 0)}"
                            print(f"[阶段] {(stage_result or {}).get('label', '-')} → "
                                  f"{committed.get('label')}"
                                  f"（{committed.get('method')} 相似度"
                                  f" {committed.get('score', 0.0):.3f}，{extra}，"
                                  f"票 {committed.get('votes', '?')}，"
                                  f"关键点 {committed.get('kp', 0)}，"
                                  f"{stage_cost:.0f}ms）", flush=True)
                        stage_result = committed
                        last_confirmed = now_stage
                    elif now_stage - last_confirmed >= max(3.0, args.stage_window):
                        stage_result = None

                # ---- 手遮住物料区 = 这一次装配完成，锁定当前阶段 ----
                if detect and tracker_parts is not None:
                    material = next((z for z in tracker_zones.zones if z["name"] == "物料区"), None)
                    covered = bool(material and material.get("box") is not None
                                   and material.get("occluded"))
                    if covered and not material_occluded and stage_result is not None:
                        number = stage_number(stage_result)
                        if number > assembled_step:
                            assembled_step = number
                    material_occluded = covered

                # ---- 选要显示的帧：有同步结果就用"结果对应的那一帧"，否则用最新帧 ----
                display_stamp = frame_stamp
                # ---- 播放缓冲：攒够 dequeue_at 帧才出队，之后每帧弹最老的一帧（FIFO） ----
                # 这样屏上是"按采集顺序、平滑播放"的画面，代价是固定滞后约 dequeue_at 帧。
                # 队列低于水位就保持上一帧，等重新攒够（不跳帧、不乱序）。
                if detect and tracker_parts is not None and sync_display and sync_ring:
                    if not preroll_done:
                        if len(sync_ring) >= args.dequeue_at or time.time() >= preroll_deadline:
                            preroll_done = True
                            print(f"[sync] 缓冲就绪：{len(sync_ring)} 帧，开始出队", flush=True)
                    if len(sync_ring) >= args.dequeue_at:
                        seq_key, entry = sync_ring.popitem(last=False)   # 最老的一帧
                        view, detections, display_stamp = entry[0], entry[1], entry[2]
                        display_seq = seq_key
                        # ---- 帧↔框对齐：这一帧是几号，就用几号那一帧的检测 ----
                        # 只有结果还没回来（往返比缓冲慢）时才用卡尔曼外推补。
                        frame_seq = entry[3] if len(entry) > 3 else 0
                        matched = (tracker_parts.frame_detections(frame_seq, entry[4], entry[5])
                                   if frame_seq else None)
                        if matched is not None:
                            detections = matched
                            last_matched = matched
                            sync_matched += 1
                        elif last_matched is not None:
                            # 这帧没提交/结果没回：用这一帧的卡尔曼预测（会跟着零件走），
                            # 但不能离上一帧的实测位置太远（防外推跑飞）
                            detections = _follow(last_matched, detections)
                            sync_fallback += 1
                        else:
                            sync_fallback += 1
                        if not frame_seq:
                            sync_noseq += 1
                        elif matched is None:
                            sync_nohit += 1
                        last_display = entry
                        sync_hits += 1
                    elif last_display is not None:
                        view, detections, display_stamp = last_display[0], last_display[1], last_display[2]
                        if last_matched is not None:
                            detections = last_matched
                        sync_misses += 1

                # ---- 红点偏心计圈：杆子上贴了红点，点绕轴心画圆，角度累加就是圈数 ----
                if rod_dot is not None and screw is not None and screw_gate:
                    now_dot = time.time()
                    if now_dot - rod_dot_ts >= 1.0 / max(1.0, args.rod_fps):
                        rod_dot_ts = now_dot
                        rod_roi = tuple(args.rod_roi) if args.rod_roi else None
                        res = rod_dot.update(view, rod_roi)
                        rod_dot_last = res
                        screw._accum = rod_dot.total_deg
                        screw.turns = rod_dot.turns
                        if screw.turns >= screw.min_turns and screw.state == RUNNING:
                            screw.state = OK
                            print(f"[红点] 够圈数：{rod_dot.describe()}", flush=True)
                        if now_dot - getattr(rod_dot, "_last_log", 0.0) >= 2.0:
                            rod_dot._last_log = now_dot
                            dot_pos = (f" 点({int(rod_dot.dot[0])},{int(rod_dot.dot[1])})"
                                       f" r{rod_dot_last.get('radius', 0):.0f}"
                                       f" 轴心({int(rod_dot.center[0])},{int(rod_dot.center[1])})"
                                       if rod_dot.dot and rod_dot.center else "")
                            print(f"[红点] {rod_dot.describe()}{dot_pos}", flush=True)

                if detect:
                    # 先占住状态栏区域拿到高度，区域标签与右上角提示据此避开顶部
                    status_height = 6
                    for index, zone in enumerate(tracker_zones.drawable()):
                        x1, y1, x2, y2 = zone["box"]
                        color = ZONE_COLORS[index % len(ZONE_COLORS)]
                        draw_zone(view, x1, y1, x2, y2, zone["name"], color, font=label_font,
                                  top_margin=status_height, thickness=args.line_width)

                    # 零件：**一个零件只画一个框，线细**；检出的和卡尔曼补的画法完全一样，
                    # 不再区分"预测/实际"，也不写"预测"标签。
                    if not args.no_trail:
                        for det in detections:
                            if det["trail"]:
                                draw_trail(view, det["trail"], TRAIL_COLOR,
                                           thickness=args.trail_width)
                    # 手：每只手画 21 个关键点，**不画任何手框**
                    for pts in hands_kp:
                        draw_keypoints(view, pts, HAND_COLOR,
                                       radius=max(3, args.line_width + 1))

                    # 装配区里的零件**完全不画**：不跟踪、也不显示静态框和标签。
                    # （框还能用于阶段计数，只是不上屏）
                    assembly_rect = (tuple(args.stage_region) if args.stage_region
                                     else tracker_zones.region("装配区"))
                    for det in detections:
                        if assembly_rect is not None:
                            bx1, by1, bx2, by2 = det["box"]
                            cx_, cy_ = (bx1 + bx2) * 0.5, (by1 + by2) * 0.5
                            ax, ay, aw, ah = assembly_rect
                            if ax <= cx_ <= ax + aw and ay <= cy_ <= ay + ah:
                                continue
                        draw_detection(view, det["box"],
                                       f"{det['name']} {det['conf']:.2f}", PART_COLOR,
                                       font=label_font, thickness=args.line_width,
                                       top_margin=status_height)
                    # 面积判定写在右上角（不画框，不挡零件）
                    # ---- 红点：画出来给现场看，顺便标轴心 ----
                    if rod_dot is not None and rod_dot.dot is not None \
                            and rod_dot.center is not None:
                        dx_, dy_ = (int(rod_dot.dot[0]), int(rod_dot.dot[1]))
                        ccx, ccy = (int(rod_dot.center[0]), int(rod_dot.center[1]))
                        cv2.circle(view, (dx_, dy_), max(6, args.line_width * 3), (0, 255, 255), 2)
                        cv2.circle(view, (ccx, ccy), 4, (255, 255, 0), -1)
                        cv2.line(view, (ccx, ccy), (dx_, dy_), (0, 255, 255), 1)
                        draw_text_box(view,
                                      f"{rod_dot.turns:.2f} / {screw.min_turns:g} 圈",
                                      dx_ + 12, dy_ - 34,
                                      (0, 220, 0) if rod_dot.turns >= screw.min_turns
                                      else (0, 200, 255), font=label_font,
                                      bg=(38, 44, 54))

                    # 手部框：帧格式里预留的槽位。电脑端将来接了手部识别，这里自动就画出来；
                    # 现在服务端一般发 valid=0，也就是不画。
                now = time.time()
                if now - last_time >= 0.5:                      # 滑动窗口瞬时帧率（不含启动预热）
                    fps_now = (frame_count - last_count) / max(now - last_time, 1e-6)
                    last_time, last_count = now, frame_count
                    if now - last_report >= 5.0:                 # 远程调试要看主循环真实帧率
                        last_report = now
                        lag_ms = (now - display_stamp) * 1000.0 if display_stamp else 0.0
                        net = ""
                        if tracker_parts is not None and tracker_parts.runner.remote is not None:
                            remote_now = tracker_parts.runner.remote
                            net = (f" | 网络往返 {remote_now.round_trip_ms:.0f}ms"
                                   f" 在飞 {remote_now.inflight}"
                                   f" 迟到 {remote_now.stale_results}")
                        hit = (sync_hits / max(sync_hits + sync_misses, 1) * 100.0
                               if (sync_hits + sync_misses) else 0.0)
                        align = (sync_matched / max(sync_matched + sync_fallback, 1) * 100.0
                                 if (sync_matched + sync_fallback) else 0.0)
                        dbg = ""
                        if tracker_parts is not None and tracker_parts.runner.remote is not None:
                            rr = tracker_parts.runner.remote
                            dn = rr.dropped - dbg_dropped
                            sn = rr.sent - dbg_sent
                            dbg = f" | 这5秒 发 {sn} 丢 {dn} | last_seq {tracker_parts.last_seq}"
                            dbg_dropped, dbg_sent = rr.dropped, rr.sent
                        print(f"[对齐] 命中 {sync_matched} 无seq {sync_noseq} 无结果 {sync_nohit}{dbg}",
                              flush=True)
                        _n = max(prof_n, 1)
                        _body_ms = prof_body / _n * 1000.0
                        _draw_ms = prof_draw / _n * 1000.0
                        print(f"[fps] 主循环 {fps_now:.1f} fps"
                              f"（循环体 {_body_ms:.1f} ms + 画屏 {_draw_ms:.1f} ms）"
                              f" | 画面滞后 {lag_ms:.0f}ms"
                              f"（含网络往返）{net} | 同步命中 {hit:.0f}%"
                              f" | 帧框对齐 {align:.0f}%"
                              f" | 队列 {len(sync_ring)}帧"
                              f" | 已处理 {frame_count} 帧", flush=True)
                        sync_matched = sync_fallback = sync_noseq = sync_nohit = 0
                        prof_body = prof_draw = 0.0
                        prof_n = 0
                gray = None
                # 清晰度统计：1280x960 的 Laplacian 要 ~50ms，是主循环最尖的尖峰。
                # 改成每 60 帧、在半分辨率上算（~12ms），数值仍能反映"糊没糊"。
                if frame_count % 60 == 0 or sharpness is None:
                    small = view[::2, ::2]
                    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                    brightness = float(small.mean())
                status = (f"{view.shape[1]}x{view.shape[0]} {info['fourcc']} | "
                          f"fps {fps_now:.1f}")
                status_right = f"mean {brightness:.0f} | sharp {sharpness:.1f}"
                if detect:
                    # 状态栏用 cv2.putText（画不了中文），只放 ASCII 调试量；
                    # 左段是"画面/识别"，右段是"网络/服务"，右边右对齐不会被裁掉。
                    if area_check is not None and area_check.calibrated:
                        status += (f" | cmp {area_check.ratio*100:+.1f}%"
                                   f" {'OK' if area_check.ok else 'NG'}")
                    if stage_result is not None:
                        status += (f" | st {stage_result['label'].replace('step', '')}"
                                   f" {stage_result['score']:.2f}")
                    status += f" | parts {len(detections)}"
                    if tracker_parts is not None and tracker_parts.enabled:
                        remote = tracker_parts.runner.remote
                        if remote is not None:
                            status_right = (f"net {remote.round_trip_ms:.0f}ms"
                                            f" fly{remote.inflight}"
                                            f" drop{remote.dropped}")
                            if remote.wire_format == "binary":
                                status_right += (f" | srv step{remote.step}"
                                                 f" b{''.join(str(v) for v in remote.flags)}"
                                                 f" {remote.last_cost_ms:.0f}ms")
                        else:
                            status_right = f"yolo {tracker_parts.last_cost_ms:.0f}ms"
                # 状态栏就地画在 view 上并盖掉刚才的占位黑条
                annotate = view

                if detect:
                    hud_rows = [("工位", tracker_zones.machine_state())]
                    hud_rows.append(("步骤", "—" if (stage_result is None
                                                   or stage_result.get("label") == "unknown")
                                     else stage_result["label"]))
                    hud_rows.append(("罗盘", "—" if side_result is None
                                     else ("正面" if side_result[0] == "front" else "装反")))
                    if (area_check is not None and area_check.judged > 0 and area_visible):
                        hud_verdict = (f"{'合格' if area_check.ok else '不合格'} "
                                       f"{area_check.ratio*100:+.1f}%")
                    elif area_check is not None and area_check.calibrated:
                        hud_verdict = "—"
                    # 面板里固定一行"完整性"：锁定了就显示锁定值，否则显示实时值
                    if integrity_locked is not None:
                        hud_verdict = (f"{'合格' if integrity_locked[0] else '不合格'} "
                                       f"{integrity_locked[1]*100:+.1f}%")
                    hud_rows.append(("完整性", hud_verdict or "—"))
                    if screw is not None:
                        # 圈数固定显示在右侧（没开始就写 —），不再时有时无
                        hud_rows.append(("圈数",
                                         (f"{screw.turns:.2f} / {screw.min_turns:g}"
                                          if screw.state != "idle" else "—")))
                    top_now = (top_edge.turns if top_mode["where"] == "edge"
                               else float(top_mode.get("turns") or 0.0))
                    top_target = (top_edge.target_turns if top_mode["where"] == "edge"
                                  else float(top_mode.get("target") or 2.0))
                    hud_rows.append(("顶部计圈", f"{top_now:.2f} / {top_target:g}"))
                    if overall_verdict:
                        hud_rows.append(("判定", overall_verdict))
                    hud_step = ("待识别" if stage_result is None
                                or stage_result.get("label") == "unknown"
                                else stage_result["label"])
                    if hud_step == "待识别" and assembled_step > 0:
                        hud_step = f"第 {assembled_step} 步"
                    hud_done = max(assembled_step, stage_num if stage_num > 0 else 0)
                    if screw is not None:
                        hud_btn_state = screw.state
                        hud_btn_text = {
                            "idle": "开始装配支撑杆",
                            "running": "结束并结算",
                            "ok": "已合格",
                            "ng": "不合格",
                        }.get(screw.state, "开始")
                        hud_ratio = min(1.0, max(0.0, screw.turns / max(screw.min_turns, 1e-6)))
                    else:
                        hud_btn_state, hud_btn_text, hud_ratio = "idle", "", 0.0

                # ---- 数据采集：数字键或按钮点击 ----                # ---- 数据采集：数字键或按钮点击 ----
                # 默认存**干净帧**（没有区域框/零件框/状态栏/按钮），这样误识别的框不会被
                # 烧进训练图；要看带识别的版本就加 --capture-overlay。
                if capture_enabled:
                    hit_index = deck.hotkey_index(keys_pressed)   # 数字键 1~5
                    if hit_index is None and deck.pending is not None:
                        hit_index, deck.pending = deck.pending, None   # 鼠标点击
                    if hit_index is not None:
                        shot = view if args.capture_overlay else clean_view
                        saved = deck.capture(shot, hit_index)
                        if saved is not None:
                            print(f"已采集：{saved}")
                    deck.layout(view)                     # 画面尺寸变了会重排按钮
                    deck.draw(view)

                if args.save:                                     # 存带识别结果的这一帧
                    if is_image:
                        out = save_dir / f"识别结果_{source_path.stem}.png"
                    else:
                        out = save_dir / f"结果_{datetime.now():%Y%m%d_%H%M%S}.jpg"
                    save_image(out, annotate)
                    if is_image or frame_count % 100 == 0:         # 视频源每 100 帧存一张
                        print(f"已保存：{out}")

                if args.snapshot:
                    gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
                    out = save_dir / "右目画面.jpg"
                    save_image(out, annotate)
                    print(f"已保存：{out}")
                    print(f"右目画面：{view.shape[1]} × {view.shape[0]}，格式 {info['fourcc']}，"
                          f"亮度均值 {float(gray.mean()):.1f}，"
                          f"清晰度 {float(cv2.Laplacian(gray, cv2.CV_64F).var()):.1f}")
                    if detect:
                        print(f"识别结果：料盘区域 {len(tracker_zones.drawable())} 个，"
                              f"零件 {len(detections)} 个")
                        if stage is not None:
                            if stage_result is None:
                                print("阶段识别：这一帧没认出来（装配区框未锁定或裁剪非法）")
                            else:
                                pretty = (f"近邻 距离 {stage_result.get('dist', 0.0):.3f}"
                                          if stage_result.get("method") == "nn"
                                          else f"内点 {stage_result.get('inliers', 0)}")
                                print(f"阶段识别：{stage_result['label']}"
                                      f"（{stage_result.get('method', '?')} 相似度"
                                      f" {stage_result['score']:.3f}，{pretty}，"
                                      f"关键点 {stage_result.get('kp', 0)}，"
                                      f"耗时 {stage_cost:.0f} ms）")
                        if tracker_parts is not None and not tracker_parts.enabled:
                            print(f"零件跟踪未启用：{tracker_parts.error}")
                    break

                # ---- 识别服务掉了/晚起来：每 10 秒重连一次（别永久降级）----
                if (tracker_parts is not None and not tracker_parts.enabled
                        and time.time() - last_reconnect >= 10.0):
                    last_reconnect = time.time()
                    try:
                        if tracker_parts.runner.reconnect():
                            print(f"零件跟踪：已连上识别服务（{args.server_url}）",
                                  flush=True)
                        else:
                            print(f"零件跟踪：还没连上，10 秒后再试"
                                  f"（{tracker_parts.runner.error}）", flush=True)
                    except Exception as _re:
                        print(f"零件跟踪：重连出错 {type(_re).__name__}: {_re}",
                              flush=True)

                prof_body += time.perf_counter() - _t_iter
                prof_n += 1
                # ---- 固定节拍：采集/入队/出队同一个频率，帧率不再忽快忽慢 ----
                if tick_period > 0:
                    next_tick += tick_period
                    sleep_for = next_tick - time.time()
                    if sleep_for > 0:
                        time.sleep(sleep_for)
                    else:
                        next_tick = time.time()               # 落后太多就重新对齐，不追帧

                draw_due = (draw_interval <= 0.0
                            or time.time() - last_draw_ts >= draw_interval)
                if screen_out is not None and draw_due:
                    last_draw_ts = time.time()
                    lay = hud.layout(scr_w, scr_h)
                    _rtt = (tracker_parts.runner.remote.round_trip_ms
                            if tracker_parts is not None
                            and tracker_parts.runner.remote is not None else 0.0)
                    hud_info = {"rows": hud_rows, "step": hud_step, "done": hud_done,
                                "btn_state": hud_btn_state, "btn_text": hud_btn_text,
                                "ratio": hud_ratio, "verdict": hud_verdict,
                                "reset_rect": lay["button_reset"],
                                "start_rect": lay["button_start"],
                                "finish_rect": lay["button_finish"],
                                "judge_rect": lay["button_judge"],
                                "record_rect": lay["button_record"],
                                "recording": recording,
                                "reset_all_rect": lay["button_reset_all"],
                                "qc_rect": lay["button_qc"],
                                "exit_rect": lay["button_exit"],
                                "top_mode": top_mode["where"],
                                "top_turns": (top_edge.turns
                                              if top_mode["where"] == "edge"
                                              else top_mode.get("turns")),
                                "top_target": (top_edge.target_turns
                                               if top_mode["where"] == "edge"
                                               else top_mode.get("target", 2.0)),
                                "footer": f"{fps_now:.0f} fps   net {_rtt:.0f} ms"}
                    _t_draw = time.perf_counter()
                    screen_out.show(annotate, area=lay["video"], bg=hud.BG,
                                   overlay=lambda canvas, _i=hud_info: hud.draw(
                                       canvas, _i, hud_big, hud_small))
                    prof_draw += time.perf_counter() - _t_draw
                    keys_pressed = 255
                elif screen_out is not None:
                    keys_pressed = 255
                if screen_out is not None and getattr(screen_out, "closed", False):
                    print("[退出] 窗口已关闭", flush=True)
                    break
                if screen_out is None and show_window:
                    cv2.imshow(WINDOW, annotate)
                    key = cv2.waitKey(1) & 0xFF
                    keys_pressed = key                        # 下一帧开头消费，用于采集/退出
                    if key in (ord("q"), 27):
                        break
                    if key == ord("s"):
                        out = save_dir / f"右目_{datetime.now():%Y%m%d_%H%M%S}.jpg"
                        save_image(out, annotate)              # 存带识别结果的那一帧
                        print(f"已保存：{out}")
                else:
                    keys_pressed = 255                        # 无窗口：视为没有按键
            except Exception as _loop_err:
                # 单帧异常不再整机退出：打日志、跳过这一帧继续跑。
                # 之前一个小 bug（比如 None 格式化）就会让进程退出、systemd 重启，
                # 表现出来就是"卡住/闪断"。
                import traceback as _tb
                print(f"[主循环] 异常已捕获，继续运行：{type(_loop_err).__name__}: {_loop_err}",
                      flush=True)
                _tb.print_exc()
                continue
    finally:
        if screen_rec.running:                     # 退出前收尾，别留坏文件
            _rec_stop()
        if grabber is not None:
            grabber.close()
        if cap is not None:                               # 图片源没有 VideoCapture
            cap.release()
        if tracker_parts is not None:
            tracker_parts.runner.close()                  # http 后端的后台线程要收干净
        if show_window:
            cv2.destroyAllWindows()
        if fb_screen is not None:
            fb_screen.close()                             # framebuffer 用完要还回去
        if win_screen is not None:
            win_screen.close()
        if capture_enabled:
            print(deck.summary())
