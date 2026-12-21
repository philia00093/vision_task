#!/bin/bash
# 安装位置：/usr/local/sbin/vision-edge-start.sh（deploy_pi.sh 里安装）
# 树莓派末端：相机 + 区域 + 阶段，YOLO 在电脑上
HOST="wzk-Legion-Y9000P-IAX10.local"
FIXED="10.173.185.158"
PORT="8080"

# 找服务端：mDNS 名 → 固定 IP → 扫本网段
# （手机热点重启会整段换网段，比如 10.234.244.x → 10.173.185.x，只写死 IP 就不通了）
probe() { timeout 2 bash -c "exec 3<>/dev/tcp/$1/$PORT" 2>/dev/null; }

SERVER=""
for attempt in $(seq 1 10); do
    cands=()
    ip=$(getent ahostsv4 "$HOST" 2>/dev/null | awk 'NR==1{print $1}')
    [[ -n "$ip" && "$ip" != 127.* ]] && cands+=("$ip")
    cands+=("$FIXED")
    for c in "${cands[@]}"; do
        if probe "$c"; then SERVER="$c"; break 2; fi
    done
    # 最后手段：本网段并行扫 8080（约 2~3 秒）
    if [[ $attempt -ge 2 && -z "$SERVER" ]]; then
        MYIP=$(hostname -I | awk '{print $1}')
        PREFIX=${MYIP%.*}
        if [[ "$PREFIX" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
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
    fi
    echo "[edge] 第 $attempt 轮没找到服务端（候选 ${cands[*]}）"
    sleep 2
done
[ -z "$SERVER" ] && { echo "[edge] 放弃，按 $FIXED 硬连"; SERVER="$FIXED"; }
echo "[edge] 服务端 → http://$SERVER:$PORT"

cd /home/wzk/vision_task || exit 1

# ---- 开机选择页：点「云端」或「本地」，再跑对应的识别程序 ----
rm -f /tmp/edge_top_mode
/usr/bin/python3 -u edge/launcher.py --server "http://$SERVER:$PORT" --timeout 120 \
    || echo "[edge] 选择页异常，按默认云端继续"
TOP_MODE=$(cat /tmp/edge_top_mode 2>/dev/null || echo server)
echo "[edge] 顶部计圈模式：$TOP_MODE"

exec /usr/bin/python3 -u edge/run_edge.py \
    --top-mode "$TOP_MODE" \
    --backend auto --mode 1280x960 --layout none --buffersize 4 --fps 30 --loop-fps 30 \
    --dark-v-max 120 \
    --fb /dev/fb0 --fb-mode fit --line-width 3 \
    --no-window --no-capture \
    --infer-backend http --server-url "http://$SERVER:$PORT" --wire binary \
    --jpeg-quality 70 --detect-width 0 --upload-crop 180 150 900 500 \
    --yolo-interval 1 --result-hold 2.0 --zone-interval 20 --zone-width 640 \
    --stage-period 0.5 --stage-window 1.0 --angle-step 4 --stage-size 48 \
    --http-window 24 --server-timeout 2.5 --screw-stop 1.2 --screw-mode dot --rod-roi 280 250 280 280 --rod-log /tmp/rod_track.jsonl --sync-seconds 8.0 --dequeue-at 22 --sync-max-frames 40 --draw-fps 12
