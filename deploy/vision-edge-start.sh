#!/bin/bash
# 树莓派末端：开机先出选择页（云端 / 本地），点了再跑对应的程序
#   · 本地 → edge/run_edge.py --infer-backend ort（ONNX 本地推理，不连服务器）
#   · 云端 → edge/run_edge.py --infer-backend http（连电脑端识别服务，老代码）
# 有桌面环境（DISPLAY 有值）→ 窗口模式；没有（Lite）→ 直接画 /dev/fb0。
HOST="wzk-Legion-Y9000P-IAX10.local"
FIXED="10.173.185.158"
PORT="8080"
LAST_IP_FILE="/home/wzk/.vision_server_ip"

cd /home/wzk/vision_task || exit 1

if [ -n "$DISPLAY" ]; then
    LAUNCHER_ARGS="--window"
    APP_SCREEN="--window"
else
    LAUNCHER_ARGS="--fb /dev/fb0"
    APP_SCREEN="--fb /dev/fb0 --fb-mode fit --no-window"
fi
echo "[edge] 界面：$([ -n "$DISPLAY" ] && echo "桌面窗口" || echo "framebuffer")  DISPLAY=${DISPLAY:-无}"

while true; do
    rm -f /tmp/edge_top_mode
    /usr/bin/python3 -u edge/launcher.py $LAUNCHER_ARGS \
        || echo "[edge] 选择页异常，按默认云端继续"
    TOP_MODE=$(cat /tmp/edge_top_mode 2>/dev/null || echo server)
    echo "[edge] 顶部计圈模式：$TOP_MODE"

    if [ "$TOP_MODE" = "exit" ]; then
        echo "[edge] 点了「退出程序」，退出"
        exit 0
    fi

    if [ "$TOP_MODE" = "edge" ]; then
        echo "[edge] 本地模式：ONNX 本地推理，不连服务器"
        /home/wzk/ortenv/bin/python -u edge/run_edge.py \
            --top-mode edge \
            --backend v4l2 --mode 1280x960 --layout none --buffersize 4 --fps 30 --loop-fps 30 \
            --dark-v-max 120 --line-width 3 --no-capture \
            $APP_SCREEN \
            --infer-backend ort --yolo-weights models/best_v2_320.onnx --yolo-imgsz 320 \
            --yolo-interval 6 --upload-crop 180 150 900 500 \
            --result-hold 2.0 --zone-interval 20 --zone-width 640 \
            --stage-period 0.5 --stage-window 1.0 --angle-step 4 --stage-size 48 \
            --screw-stop 1.2 --screw-mode dot --rod-roi 280 250 280 280 \
            --rod-log /tmp/rod_track.jsonl --draw-fps 12
        echo "[edge] 本地程序退出，回到选择页"
        continue
    fi

    # ---------------- 云端：找服务端 ----------------
    probe() { timeout 2 bash -c "exec 3<>/dev/tcp/$1/$PORT" 2>/dev/null; }
    SERVER=""
    for attempt in $(seq 1 10); do
        cands=()
        last=$(cat "$LAST_IP_FILE" 2>/dev/null)
        [[ -n "$last" ]] && cands+=("$last")
        ip=$(getent ahostsv4 "$HOST" 2>/dev/null | awk 'NR==1{print $1}')
        [[ -n "$ip" && "$ip" != 127.* ]] && cands+=("$ip")
        cands+=("$FIXED")
        for c in "${cands[@]}"; do
            if probe "$c"; then SERVER="$c"; break 2; fi
        done
        MYIP=$(hostname -I | awk '{print $1}')
        PREFIX=${MYIP%.*}
        if [[ -z "$SERVER" && "$PREFIX" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
            rm -f /tmp/edge_srv_found
            for i in $(seq 1 254); do
                ( curl -s -m 1 -o /dev/null "http://$PREFIX.$i:$PORT/health" \
                  && echo "$PREFIX.$i" > /tmp/edge_srv_found ) &
            done
            wait
            if [[ -s /tmp/edge_srv_found ]]; then
                SERVER=$(head -1 /tmp/edge_srv_found)
                echo "[edge] 扫描网段找到服务端 $SERVER"
                break
            fi
        fi
        echo "[edge] 第 $attempt 轮没找到服务端（候选 ${cands[*]}）"
        sleep 2
    done
    [ -z "$SERVER" ] && { echo "[edge] 放弃，按 $FIXED 硬连"; SERVER="$FIXED"; }
    echo "[edge] 服务端 → http://$SERVER:$PORT"
    echo "$SERVER" > "$LAST_IP_FILE" 2>/dev/null || true
    curl -s -m 2 -o /dev/null "http://$SERVER:$PORT/mode?top=server" || true

    /usr/bin/python3 -u edge/run_edge.py \
        --top-mode server \
        --backend v4l2 --mode 1280x960 --layout none --buffersize 4 --fps 30 --loop-fps 30 \
        --dark-v-max 120 --line-width 3 --no-capture \
        $APP_SCREEN \
        --infer-backend http --server-url "http://$SERVER:$PORT" --wire binary \
        --jpeg-quality 70 --detect-width 0 --upload-crop 180 150 900 500 \
        --yolo-interval 1 --result-hold 2.0 --zone-interval 20 --zone-width 640 \
        --stage-period 0.5 --stage-window 1.0 --angle-step 4 --stage-size 48 \
        --http-window 24 --server-timeout 2.5 --screw-stop 1.2 --screw-mode dot \
        --rod-roi 280 250 280 280 --rod-log /tmp/rod_track.jsonl \
        --sync-seconds 8.0 --dequeue-at 22 --sync-max-frames 40 --draw-fps 12
    echo "[edge] 云端程序退出，回到选择页"
done
