# vision_task — 装配工位视觉识别

树莓派拍画面、显示界面；推理可以选择**在电脑上算（云端）**或**在树莓派本地算（本地）**。
屏幕上显示装配区/物料区、零件框、当前步骤、罗盘正反、完整性、支撑杆圈数、顶部零件红点圈数。

```
                     ┌───────── 树莓派 4B（有桌面环境）─────────┐
                     │  开机 → 选择页窗口（云端 / 本地 / 退出程序）    │
  相机(1280x960 MJPG)─▶│                                              │
                     │  ┌─ 云端：上传裁剪帧(900x500, q70) ──┐        │
                     │  └─ 本地：onnxruntime 本机跑 YOLO 320   │        │
                     │  分区 / 跟踪 / 完整性 / 罗盘 / 圈数 / HUD      │
                     └───────────────┬──────────────────────────────┘
                                     │ 上行 JPEG(约30KB) / 下行160B 结果帧
                     ┌───────────────┴──────────────────────────────┐
                     │ 电脑（RTX 5060）                               │
                     │  YOLO 零件检测(960) + 阶段模型(每10帧)          │
                     │  MediaPipe 手部 + 罗盘正反 + 顶部红点计圈        │
                     │  监控台 2000  ←  最近一帧 + 状态 + 曲线          │
                     └──────────────────────────────────────────────┘
```

## 快速使用

### 1) 电脑端

```bash
cd ~/study/vision_task
# 识别服务（8080）
python -u server/run_server.py --host 0.0.0.0 --port 8080 --imgsz 960 --device 0 \
  --window 16 \
  --weights vision_yolo_train/runs/wersion_parts/weights/best_v2.pt \
  --stage-weights vision_yolo_train/runs/steps_stage_best.pt \
  --stage-zone 60 62 344 344 --stage-every 10 \
  --hand-model vision_yolo_train/weights/hand_landmarker.task --hand-every 1
# 监控台（2000）
python -u server/monitor.py --host 0.0.0.0 --port 2000 --upstream http://127.0.0.1:8080
```

| 用途 | 电脑本机 | 局域网 |
|---|---|---|
| 监控台（实时画面 + 面板 + 曲线 + 采集样本） | http://127.0.0.1:2000/ | http://<电脑IP>:2000/ |
| 识别服务（简易页 + API） | http://127.0.0.1:8080/ | http://<电脑IP>:8080/ |

监控台 `/` 是**模式选择页**（服务端 / 端侧），选完跳到 `/monitor`；
监控台快捷键：空格暂停、`B` 开关框、`F` 全屏、`S` 保存。

### 2) 树莓派

树莓派已装**桌面环境（LXDE + lightdm 自动登录）**，开机后会自动弹出「选择页」窗口：

```
装配工位 · 顶部红点计圈
┌─────────────┐   ┌─────────────┐
│    云端      │   │    本地      │
│ 识别服务器算  │   │ 树莓派端侧算  │
└─────────────┘   └─────────────┘
        [ 退出程序 ]
```

- 点「**云端**」→ 连电脑端识别服务（老代码：YOLO/阶段/手部/罗盘/顶部计圈都在电脑）
- 点「**本地**」→ 树莓派自己用 onnxruntime 跑 YOLO（`models/best_v2_320.onnx`），
  不连服务器、不发包，逻辑和界面与云端完全一样，只是推理在本地
- 点「**退出程序**」→ 关闭程序回到桌面；桌面上有「装配工位」图标，双击重新启动
- 进了主界面之后：底部最左是「**退出**」（退出当前模式，回到选择页），窗口右上角 X 也会退出

主界面顶部提供录制和退出。底部依次为「标定」「锁定质检」「开始计圈」「结束计圈」「判定」「重置」。亮色按钮提示下一步操作。
右侧显示装配步骤、顶盖计圈模式、支撑杆和顶盖净圈数、完整性、罗盘朝向及检测结果。窗口模式可用鼠标操作。

### 完整性和计圈操作

1. **标定**。首次使用时把已确认完好的罗盘放在物料区固定位置，移开手，点「标定」。默认连续 10 个稳定样本后写入 `output/compass-reference.json`，保存面积、亮度阈值、中心和裁剪图尺寸。相机、光照、裁剪或摆放位置变化后重新标定。可用 `--part-profile` 指定文件，或用 `--part-area-ref` 指定已知基准面积。
2. **质检**。放入待检罗盘，默认连续 15 次有效测量结论一致才显示结果，面积容差为 ±3%。手遮挡、位置异常、缺帧超时或结论改变会撤销尚未锁定的结果。罗盘取走前点「质检」锁定。换件时先点「重置」，保留标准件标定。
3. **支撑杆**。先让相机看到料盘上的支撑杆。底座就位，取出支撑杆，罗盘留在料盘。等状态稳定后点「开始」，转完点「结束」。默认顺时针拧紧，净圈数至少 4.5。核对红点与画面中的轴心标记，必要时设置 `--rod-xy X Y`、`--rod-roi X Y W H` 和 `--rod-dir ccw`。只有 `--screw-mode dot` 提供自动判定所需的实测值。手部估算和人工确认仅供参考。
4. **罗盘和顶盖**。先让装配区内的罗盘露出至少两次有效检测，确认正反后盖上顶盖。只计入罗盘安装位置附近的顶盖红点，默认目标 2 圈。反转扣除，遮挡期间不推算转角。切换计圈端会清零顶部数据，应在装罗盘前选择模式。
5. **判定**。完整性已锁定且合格、装配区罗盘正面、当前已达 Step3、支撑杆已结束且达标、顶盖达标才通过。云端复位未确认或轮询超时，不能使用旧圈数。每件完成后点「重置」。

云端启动需指定上传图坐标下的 `--stage-zone X Y W H`。本仓库部署示例使用 `60 62 344 344`，应根据现场校准。端侧使用原画面装配区。独立离线计圈工具 `edge/run_local.py` 使用 `zones.json` 或显式的 `--stage-region X Y W H`。请将根目录 `rotation.py` 与两端代码一起更新。

验证命令为 `python -m unittest test_recognition test_inspection`。模拟轨迹用于逻辑回归，现场还需用已知圈数、标准件和缺损样件复核。


界面显示在 **1024×600 窗口**里（截图/录屏都带 HUD）。
如果树莓派没有桌面环境（Lite），启动脚本会退回直接写 `/dev/fb0`（`--fb /dev/fb0`），逻辑不变。

**手动重启程序**：

```bash
# 桌面已登录（DISPLAY=:0）时
DISPLAY=:0 /usr/local/sbin/vision-edge-start.sh
```

**日志**（桌面自启动方式）：`~/.cache/lxsession/LXDE-pi/run.log`
（手动启动的写到你重定向的文件，例如 `/tmp/edge_start.log`）

## 目录结构

```
vision_task/
├─ edge/              树莓派末端（采集、推理/上传、跟踪、判定、HUD、显示）
├─ server/            电脑端（8080 识别服务、2000 监控台、流水线、模型）
├─ deploy/            启动脚本、部署脚本、systemd 单元
├─ tools/             调试工具（录屏、看罗盘、看阶段样本）
├─ protocol.py        两端共用的二进制帧格式（python protocol.py 自检）
├─ METRICS.md         实测数据（检测稳定性、准确率、算力分布、调优记录）
├─ zones.json         锁定后的两个料盘区域框
└─ vision_yolo_train/
   ├─ runs/wersion_parts/weights/best_v2.pt      零件模型 base/support/compass/top
   ├─ runs/steps_stage_best.pt                   阶段模型 step_0..step_3/complete
   └─ weights/hand_landmarker.task               MediaPipe 手部 21 点
```

## 树莓派系统文件与代码逻辑（`edge/`）

### 启动链路
1. `lightdm` 自动登录桌面 → LXDE
2. `~/.config/autostart/vision-edge.desktop` 启动 `/usr/local/sbin/vision-edge-start.sh`
3. 启动脚本（仓库里是 `deploy/vision-edge-start.sh`）循环：
   - 跑 `edge/launcher.py --window`（选择页）→ 结果写在 `/tmp/edge_top_mode`
   - `edge` → `~/ortenv/bin/python edge/run_edge.py --infer-backend ort ...`
   - `server` → 先找服务端（mDNS 名 → 上次 IP → 固定 IP → 扫本网段 8080）→ `edge/run_edge.py --infer-backend http ...`
   - `exit` → 退出脚本（回到桌面）
4. 主程序退出（点了「退出」或窗口关闭）→ 循环回到选择页

### 逐文件

| 文件 | 作用 / 关键逻辑 |
|---|---|
| `run_edge.py` | 入口：调 `edge/app.py main()`（cloud 和 local 用的是同一个入口、同一套逻辑） |
| `app.py` | **主编排层**（~1700 行）。主循环：取帧 → 料盘区域 → 检测（YOLO/上传）→ 卡尔曼补框 → 手部/分区状态 → 罗盘正反 → 完整性 → 圈数 → HUD 合成 → 显示。含触摸按钮处理、录制、重置、判定、`_mode_poll`（每 0.4 秒读 `/mode`）、`_power_watch`（监测降频/欠压并打日志） |
| `args.py` | 所有命令行参数（相机、料盘、模型、节流、HUD、模式等） |
| `constants.py` | 常量：区域判定阈值、颜色、模型默认路径、`BACKENDS`（含 `v4l2`，有 X 时避开 GStreamer） |
| `camera.py` | 相机协商：先分辨率再 FOURCC=MJPG，避免回退 YUY2 掉到 5 fps |
| `grabber.py` | 后台线程持续 `cap.read()`，主循环只取最新帧（解码不阻塞主循环） |
| `imaging.py` | `take_right` 取右目、`prepare_detect_input` 缩放等 |
| `zones.py` | 暗色料盘掩膜 → 找缝切开 → 挑左右两个料盘框 |
| `zone_tracker.py` | 连续稳定认出两个料盘后锁进 `zones.json`；判断手遮挡 → 取料中/装配中/待机 |
| `detection.py` | `YoloRunner`（本机 `ultralytics` / `cv2.dnn(onnx)` / `onnxruntime(ort)`）和 `RemoteRunner`（http 后端：**独立发送进程** + 共享内存环 + 滑动窗口 + 结果按 seq 入库）；`reconnect()` 用于服务端晚启动时重连 |
| `sender_proc.py` | 独立发送子进程：JPEG 编码 + HTTP 收发都在这里，主循环不再跟它抢 GIL |
| `parts.py` | 检测↔轨迹关联（按预测中心距离贪心配对）、卡尔曼补帧、同类去重、帧↔框对齐的 `frame_detections(seq)`、装配区排除 |
| `tracking.py` | 卡尔曼滤波（尺寸不参与滤波，只做轻量平滑） |
| `hand.py` | 本机肤色手部检测 + 卡尔曼；`HandFeed` 以 5Hz 从服务端 `/hand` 拉 21 关键点 |
| `stage_parts.py` | 用零件类别判阶段的兜底规则 |
| `stage_match.py` / `stage_worker.py` | 本地阶段匹配（SIFT/近邻模板，后台线程），服务端阶段模型不可用时的兜底 |
| `defects.py` | **完整性**：`measure_part()` 亮区分割 + 连通块 + 亚像素面积 `m00`（阈值标定时定死，只量料盘上那颗罗盘）；**罗盘正反**：`compass_side()` HSV 红环判据（反面有环状红色区域） |
| `rod_dot.py` / `screw.py` | 支撑杆红点偏心计圈（固定轴心 356,346、角度解缠、反向扣除）；`screw` 负责目标圈数/停止/结算 |
| `top_spin_edge.py` | **顶部零件（top）红点计圈（端侧）**：在 top 框里找红点，角度解缠累加，满 2 圈 `done=True`；`update_auto()` 还能不依赖检测框自己找红点 |
| `hud.py` | 屏幕级 HUD 布局与绘制（1024×600）：右侧面板、底部按钮、`计圈 [云端][本地]` 两个模式按钮、退出按钮 |
| `drawing.py` | 中文渲染（PIL，带缓存）、检测框/标签/状态栏绘制 |
| `framebuffer.py` | `FbWriter`（写 `/dev/fb0`，RGB565/XRGB8888）、`WindowScreen`（桌面窗口显示，带标题栏/关闭按钮）、共用 `compose_screen()` |
| `launcher.py` | 开机选择页：画云端/本地/退出程序，触摸或窗口点击；把选择写入 `/tmp/edge_top_mode` |
| `touch.py` | 直接读 `/dev/input/event*`（evdev 24B 结构），支持单点 ABS_X/Y+BTN_TOUCH 与多点 B 协议，换算成屏幕坐标 |
| `screen_rec.py` + `tools/fb_record.py` + `tools/fb_rec_daemon.py` | 按「录制」录制**屏幕本身**（带 HUD 的 1024×600 mp4），常驻子进程读 `/dev/fb0`，录完通过 `POST /video` 传到电脑 |
| `run_local.py` | 早期离线简版（只算顶部红点）。现在本地模式走 `run_edge.py + ort`，这个文件保留备用 |
| `capture.py` / `project.py` | 样本采集（存干净帧）、项目根路径解析 |

### 帧率相关（实测见 METRICS.md）
- 画屏在主循环里每帧约 26ms → `--draw-fps 12` 节流后主循环 20→27 fps
- `--http-window 24`、`--server-timeout 2.5`：高 RTT 链路上不压死流水线
- 本地模式（Pi 上 ONNX 320）单次推理约 0.1~0.3s，用 `--yolo-interval 6` 维持 12~16 fps
- 树莓派欠压会降到 600MHz（主循环掉到 13~17 fps），日志出现 `[电源] CPU 被压到 …MHz`

## 服务端文件与代码逻辑（`server/`）

| 文件 | 作用 / 关键逻辑 |
|---|---|
| `run_server.py` | 入口：解析参数 → 加载模型 → 起 `ThreadingHTTPServer`（8080） |
| `service.py` | **HTTP 服务与业务**：`GET /`（页面）、`/health`、`/state`（最近一帧结果 JSON）、`/frame.jpg`、`/hand`（21 点）、`/record`（旧版裸帧录像开/关）、`/save`（存干净帧）、`/video`（接收树莓派上传的屏幕录像）、`/mode`（`top_mode=server|edge`）、`/turns`（顶部圈数查询/归零）；`POST /detect`（二进制帧/JPEG 推理）。二进制请求走 `_handle_binary`：解码 → 流水线推理 → **串行锁 `POST_LOCK`** 内算手部、罗盘、顶部计圈 → 组装 160B 结果帧回包 |
| `pipeline.py` | 有界 FIFO + 固定 worker + 丢过期帧，保证并发下的推理顺序和延迟 |
| `model.py` | 模型加载与推理（YOLO `best_v2.pt`）；`STATE`（类别名等）、`LAST`（最近结果给监控台）、`MODEL_LOCK` 串行化、`infer_stage()` |
| `hand_mp.py` | MediaPipe HandLandmarker（21 点 → 手框），单帧约 10ms |
| `top_spin.py` | **顶部零件红点计圈（服务端）**：top 框里红色连通块 → 锁定转轴 → 角度解缠累加 → `turns`/`done`（默认目标 2 圈） |
| `monitor.py` | 2000 端口监控台：后台采样线程拉 `/state` + `/frame.jpg`，网页显示实时画面+面板+曲线；`/` 是模式选择页、`/monitor` 是监控台；`/mode`、`/save` 代理到上游 |
| `web.py` | 8080 端口的简易调试页（上传图片测 `/detect`、看状态） |

### 服务端一次请求的流程（二进制帧）
1. `_handle_binary`：校验帧头/CRC → 解 JPEG
2. `pipeline.run()`：进有界队列 → 推理线程执行 YOLO（`best_v2.pt`，imgsz 960）→ 结果按 seq 回填
3. `POST_LOCK` 内依次：MediaPipe 手部（每 `--hand-every` 帧）→ 罗盘正反（`compass_side`）→ 顶部计圈（`TOP_SPIN.update_frame`）→ 阶段模型（每 `--stage-every` 帧，缓存结果）
4. `_remember` 更新 `LAST`（给 `/state` 和监控台）
5. `wire.encode_result_frame` 组装 160 字节定长结果帧回包

## 两端协议（`protocol.py`）

| 帧 | 长度 | 内容 |
|---|---|---|
| 通用帧头 | 16 B | magic `"VP"` + 版本 + 类型 + 标志 + 保留 + seq(u32) + 载荷长(u32) |
| 上行图像帧 | 16+12+JPEG+4 | 宽高(u16×2) + 格式 + 质量 + 时间戳 + JPEG + CRC32 |
| 下行结果帧 | **恒 160 B** | `ref_seq` + 4 个检测槽 + 预留槽(阶段) + 步数 + 3 布尔 + 16 B 尾部 |
| 尾部 16 B | — | ack_seq + rcv_nxt + win + 4×u8 压缩手框 + 2 预留 |

结果按 `ref_seq` 入库，显示只用最新且**只弹对应帧的框**（`edge/parts.py frame_detections`）。

## 关键机制与调优

| 机制 | 说明 | 位置 |
|---|---|---|
| 帧↔框对齐 | 屏幕画面来自播放缓冲（`--dequeue-at 22`），框按 seq 取那一帧自己的结果；没结果才用卡尔曼预测（限 1.2 个框对角以内） | `edge/parts.py` `frame_detections()` |
| 独立发送进程 | JPEG 编码+HTTP 收发在子进程，主循环不被抢 GIL | `edge/sender_proc.py` |
| 完整性（第二版） | 只量料盘上的罗盘；亮区分割 + 连通块 + `m00` 亚像素面积；阈值标定定死；连续确认 + 中位数 | `edge/defects.py` `measure_part()` |
| 罗盘正反 | 反面有环状红色区域：HSV 红掩膜 → 最小外接圆 → 角度连贯/环带填充/孔/环心差/饱和度 S≥90 | `edge/defects.py` `compass_side()` |
| 顶部红点计圈 | top 框内红点 → 绕框中心角度解缠累加，满 2 圈 done；端侧版同算法 | `server/top_spin.py`、`edge/top_spin_edge.py` |
| 云端/本地切换 | 选择页决定；主界面 `计圈 [云端][本地]` 也能切；两端通过 `/mode` 同步（3 秒内） | `edge/launcher.py`、`server/service.py` |
| 料盘状态机 | 暗色掩膜找两个盘 → 锁定写 `zones.json` → 手遮挡判 取料中/装配中 | `edge/zones.py`、`zone_tracker.py` |
| 阶段识别 | 服务端阶段模型每 10 帧一次（结果走下 行帧预留槽）；本地模式 / 兜底用 `stage_parts` 规则和 `stage_match` | `server/service.py`、`edge/stage_parts.py` |
| 屏幕录制 | 「录制」→ 常驻子进程读 `/dev/fb0` 写 mp4 → `POST /video` 传到电脑 `output/videos/` | `edge/screen_rec.py`、`server/service.py` |

## 常见问题排查

| 现象 | 原因 / 处理 |
|---|---|
| 树莓派找不到电脑（热点换网段） | 启动脚本按 mDNS → 上次成功 IP → 固定 IP → 扫描本网段自愈；也可在树莓派手动 `ip a` 看状态 |
| 识别帧少 | 看树莓派日志 `[fps]` 行：主循环/画屏耗时、网络往返、在飞数；调 `--draw-fps`、`--http-window`、`--server-timeout` |
| 画面/帧率突然卡 | `vcgencmd get_throttled` 看是否欠压降频（换 5V/3A 电源/线）；日志有 `[电源] CPU 被压到 …MHz` |
| 有桌面时相机打不开（“读取画面失败”） | OpenCV 在有 X 时默认走 GStreamer；启动脚本用 `--backend v4l2` 固定 V4L2 |
| 窗口里点按钮没反应 | 树莓派 OpenCV 4.6 Qt 窗口的鼠标回调不工作 → 触摸输入走 `/dev/input/event0`（`TouchReader`） |
| 本地模式慢 | 树莓派本地跑 YOLO 只有 12~16 fps；要更快就换小模型/降 imgsz/加大 `--yolo-interval` |
| 完整性/罗盘不显示 | 检查是否连上了服务端（`/state` 里 boxes 为空 → 服务端没连上）；主界面右侧面板是否显示“计圈 云端/本地”当前模式 |
| 树莓派上服务管理 | 现在由桌面自启动脚本管理（systemd `vision-edge` 已禁用）；手动重启用桌面图标或 `DISPLAY=:0 /usr/local/sbin/vision-edge-start.sh` |

## 环境

| 位置 | 依赖 |
|---|---|
| 树莓派 | Python 3.11/3.12 + numpy + opencv + PIL + evdev 原始读取；本地模式用 `~/ortenv`（onnxruntime 1.32）；桌面 LXDE + lightdm |
| 电脑 | torch 2.13 + ultralytics 8.4 + mediapipe（conda 环境 `yolo26`），RTX 5060 |
| 树莓派模型 | `~/vision_task/models/best_v2_320.onnx`（本地模式）；电脑端 `best_v2.pt`、`steps_stage_best.pt`、`hand_landmarker.task` |

更多实测数据（检测稳定性、模型准确率、算力分布 FLOPs、调优记录）见 `METRICS.md`。
