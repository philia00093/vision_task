#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""延时 + 视频流监控台（默认 2000 端口）—— 从识别服务那边捞帧和统计，不参与推理。

为什么要单独一个端口
--------------------
`server/run_server.py` 的 8080 是**给树莓派用的**：它按请求-响应工作，页面只是顺便看看。
这里 2000 是**给这台电脑自己看的**：把上游（8080）的最新帧和识别结果拉过来，
持续统计「推理耗时 / 帧龄 / 收到帧率 / 拉取往返」，画成实时曲线。

它**不碰模型、不占 GPU**，所以开着它不会影响识别速度。

用法
----
    python server/monitor.py                              # 监听 0.0.0.0:2000，上游 127.0.0.1:8080
    python server/monitor.py --port 2000 --upstream http://127.0.0.1:8080
    python server/monitor.py --upstream http://10.62.143.158:8080 --poll-hz 20

浏览器打开 http://<本机IP>:2000/ ，同一局域网的手机也能看。

页面上的四个数
--------------
* **推理**：上游报的 YOLO 推理耗时（`/state` 里的 `ms`）
* **帧龄**：上游最近一帧是多久以前收到的（树莓派那边是不是在发）
* **帧率**：按上游 `count` 增长算出的**实际收到帧率**（不是你请求的帧率）
* **拉取**：本监控台 GET 一次 `/frame.jpg` + `/state` 的往返（本机→本机，应该 <5ms）

历史曲线保留最近 240 个采样点（约 2 分钟 @2Hz）。
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# ---------------------------------------------------------------- 采样
class Sampler:
    """后台按固定频率拉上游 /state 和 /frame.jpg，保存最近一帧和一段历史。"""

    def __init__(self, upstream: str, poll_hz: float, history: int = 240):
        self.upstream = upstream.rstrip("/")
        self.period = 1.0 / max(poll_hz, 0.5)
        self.lock = threading.Lock()
        self.jpeg: bytes | None = None
        self.state: dict = {}
        self.fetch_ms = 0.0
        self.upstream_ok = False
        self.error = ""
        self.last_count: int | None = None
        self.last_count_time = 0.0
        self._counts: deque = deque(maxlen=40)   # (时间, 上游帧号)，算帧率用
        self.fps = 0.0
        self.history: list[dict] = []
        self.history_max = min(history, 120)          # 只留 2 分钟，别把页面拖重
        self.samples = 0
        self.names: dict = {}                # 类别 id → 名字（从上游 /health 拿一次）
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="sampler", daemon=True)
        self._thread.start()

    def _get(self, path: str, timeout: float = 3.0) -> bytes:
        request = urllib.request.Request(self.upstream + path,
                                         headers={"Cache-Control": "no-store"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()

    def _loop(self) -> None:
        while not self._stop.is_set():
            started = time.time()
            try:
                state = json.loads(self._get("/state").decode("utf-8"))
                jpeg = self._get("/frame.jpg")
                elapsed = (time.time() - started) * 1000.0
                if not self.names:               # 第一次连上顺便问一次类别名
                    try:
                        health = json.loads(self._get("/health").decode("utf-8"))
                        with self.lock:
                            self.names = {int(i): str(n)
                                          for i, n in enumerate(health.get("names") or [])}
                    except Exception:
                        pass
                with self.lock:
                    self.state = state
                    self.jpeg = jpeg if jpeg else self.jpeg
                    self.fetch_ms = elapsed
                    self.upstream_ok = True
                    self.error = ""
                    self._update_fps(state)
                    self._push_history(state)
            except Exception as error:
                with self.lock:
                    self.upstream_ok = False
                    self.error = f"{type(error).__name__}: {error}"
            self._stop.wait(self.period)

    def _update_fps(self, state: dict) -> None:
        """帧率 = 最近 2 秒内上游帧号的增量 / 时间。

        不能用"相邻两次轮询的差"：count 是一阵一阵涨的（回包抖动），
        0.2 秒里有时涨 6 帧、有时 0 帧，瞬时值会在 0~30 之间乱跳。
        """
        count = state.get("count")
        now = time.time()
        if not isinstance(count, int):
            return
        self._counts.append((now, count))
        self.last_count, self.last_count_time = count, now
        base = None
        for stamp, value in self._counts:
            if now - stamp <= 2.0:
                base = (stamp, value)
                break
        if base is None:
            return
        span = now - base[0]
        if span < 0.4:
            return
        rate = max(0.0, (count - base[1]) / span)
        self.fps = rate if self.fps == 0.0 else self.fps * 0.4 + rate * 0.6

    def _push_history(self, state: dict) -> None:
        self.samples += 1
        self.history.append({
            "t": time.time(),
            "infer": float(state.get("ms") or 0.0),
            "age": float(state.get("age") or 0.0),
            "fps": self.fps,
            "fetch": self.fetch_ms,
        })
        if len(self.history) > self.history_max:
            del self.history[: len(self.history) - self.history_max]

    def snapshot(self) -> dict:
        with self.lock:
            return {"state": dict(self.state), "fetch_ms": self.fetch_ms,
                    "ok": self.upstream_ok, "error": self.error, "fps": self.fps,
                    "history": list(self.history), "samples": self.samples,
                    "names": dict(self.names), "jpeg": self.jpeg}

    def frame(self):
        with self.lock:
            return self.jpeg

    def forward(self, path: str, body: bytes | None = None,
                content_type: str = "application/json") -> tuple[int, bytes]:
        """把请求转发给上游（保存图片用）。返回 (状态码, 响应体)。"""
        request = urllib.request.Request(self.upstream + path, data=body, method="POST",
                                        headers={"Content-Type": content_type})
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as error:
            return error.code, error.read()
        except Exception as error:
            return 502, json.dumps({"ok": False, "error": str(error)}).encode("utf-8")

    def forward_get(self, path: str) -> tuple[int, bytes]:
        """GET 转发给上游（/mode 这类开关用）。"""
        try:
            with urllib.request.urlopen(self.upstream + path, timeout=5) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as error:
            return error.code, error.read()
        except Exception as error:
            return 502, json.dumps({"ok": False, "error": str(error)}).encode("utf-8")

    def close(self) -> None:
        self._stop.set()


# ---------------------------------------------------------------- 页面
CHOOSE = r"""<!doctype html>
<html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>装配工位 · 选择计算方式</title>
<style>
:root{color-scheme:dark;--bg:#0a0d13;--panel:#121722;--line:#1f2733;--txt:#e6edf3;
      --mut:#8b949e;--blue:#58a6ff;--green:#3fb950}
*{box-sizing:border-box}
body{margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;
     background:radial-gradient(1200px 600px at 50% -20%,#141b28 0%,var(--bg) 55%);
     color:var(--txt);font:15px/1.6 ui-sans-serif,system-ui,"Microsoft YaHei",sans-serif}
.wrap{width:min(900px,92vw);text-align:center}
h1{font-size:26px;margin:0 0 6px;font-weight:700;letter-spacing:1px}
.sub{color:var(--mut);margin-bottom:34px}
.cards{display:flex;gap:22px;justify-content:center;flex-wrap:wrap}
.card{flex:1 1 320px;max-width:400px;background:var(--panel);border:1px solid var(--line);
      border-radius:16px;padding:30px 26px;cursor:pointer;transition:.15s;text-align:left}
.card:hover{border-color:var(--blue);transform:translateY(-2px)}
.card h2{margin:0 0 8px;font-size:20px}
.card p{margin:0;color:var(--mut);font-size:13px}
.tag{display:inline-block;font-size:12px;padding:2px 8px;border-radius:999px;margin-bottom:12px}
.server .tag{background:rgba(88,166,255,.15);color:var(--blue)}
.edge .tag{background:rgba(63,185,80,.15);color:var(--green)}
#msg{margin-top:22px;color:var(--mut);min-height:20px}
</style></head><body>
<div class="wrap">
  <h1>装配工位 · 顶部红点计圈</h1>
  <div class="sub">先选一下：这一步放在哪一端算？</div>
  <div class="cards">
    <div class="card server" onclick="pick('server')">
      <span class="tag">电脑端</span>
      <h2>服务端算</h2>
      <p>由识别服务器（RTX 5060）用原有算法计算，树莓派只负责显示。当前默认方式。</p>
    </div>
    <div class="card edge" onclick="pick('edge')">
      <span class="tag">树莓派端</span>
      <h2>端侧直接算</h2>
      <p>树莓派本地计算（约 0.1 ms/帧，占单核 1% 左右），不占用电脑端。切过去 3 秒内生效。</p>
    </div>
  </div>
  <div id="msg"></div>
</div>
<script>
async function pick(which){
  document.getElementById('msg').textContent = '正在切换…';
  try{
    const r = await (await fetch('/mode?top=' + which, {cache:'no-store'})).json();
    if(r && r.ok){ location.href = '/monitor'; return; }
  }catch(e){}
  document.getElementById('msg').textContent = '切换失败：识别服务没在跑？';
}
</script>
</body></html>
"""

PAGE = r"""<!doctype html>
<html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>装配工位 · 监控台</title>
<style>
:root{
  color-scheme:dark;
  --bg:#0a0d13; --panel:#121722; --panel2:#0f141d; --line:#1f2733;
  --txt:#e6edf3; --mut:#8b949e; --dim:#5c6773;
  --green:#3fb950; --blue:#58a6ff; --amber:#d29922; --red:#f85149; --purple:#bc8cff;
  --radius:12px;
}
*{box-sizing:border-box}
html,body{height:100%}
body{margin:0;background:radial-gradient(1200px 600px at 20% -10%,#141b28 0%,var(--bg) 55%);
     color:var(--txt);font:14px/1.55 ui-sans-serif,system-ui,"Microsoft YaHei",sans-serif}
button{font:inherit}
.top{display:flex;align-items:center;gap:14px;padding:12px 20px;
     border-bottom:1px solid var(--line);background:rgba(10,13,19,.85);
     backdrop-filter:blur(8px);position:sticky;top:0;z-index:20}
.brand{display:flex;align-items:center;gap:10px;font-size:15px}
.brand b{font-weight:600;letter-spacing:.02em}
.dot{width:9px;height:9px;border-radius:50%;background:var(--dim);box-shadow:0 0 0 3px rgba(255,255,255,.03)}
.dot.ok{background:var(--green);box-shadow:0 0 10px rgba(63,185,80,.65)}
.dot.bad{background:var(--red);box-shadow:0 0 10px rgba(248,81,73,.6)}
.sep{color:var(--dim)}
.muted{color:var(--mut)}
.meta{margin-left:auto;display:flex;gap:8px;flex-wrap:wrap}
.chip{padding:4px 10px;border:1px solid var(--line);border-radius:999px;background:var(--panel2);
      color:var(--mut);font-size:12px;font-variant-numeric:tabular-nums;white-space:nowrap}
.chip b{color:var(--txt);font-weight:600}

main{display:grid;grid-template-columns:minmax(0,1fr) 372px;gap:16px;padding:16px 20px 28px;
     max-width:1560px;margin:0 auto;align-items:start}
@media (max-width:1080px){ main{grid-template-columns:minmax(0,1fr)} }

.panel{background:linear-gradient(180deg,var(--panel) 0%,var(--panel2) 100%);
       border:1px solid var(--line);border-radius:var(--radius);overflow:hidden}

.video{display:flex;flex-direction:column}
.stage{position:relative;background:#05070a;line-height:0;min-height:220px;display:flex;
       align-items:center;justify-content:center}
#view{width:100%;height:auto;display:block;max-height:calc(100vh - 210px);object-fit:contain}
.badges{position:absolute;left:12px;top:12px;display:flex;gap:8px;line-height:1.4}
.badge{font-size:12px;padding:3px 9px;border-radius:999px;background:rgba(0,0,0,.55);
       border:1px solid rgba(255,255,255,.12);color:#dfe4ea;backdrop-filter:blur(4px)}
.badge.live{color:#7ee787;border-color:rgba(126,231,135,.35)}
.badge.pause{color:#ffd479;border-color:rgba(255,212,121,.35)}
.toolbar{display:flex;align-items:center;gap:8px;padding:10px 12px;border-top:1px solid var(--line);
         background:rgba(15,20,29,.7);flex-wrap:wrap}
.toolbar .grow{flex:1}
.toolbar .hint{color:var(--dim);font-size:12px}
button.tool{background:#18202c;border:1px solid var(--line);color:var(--txt);border-radius:8px;
            padding:6px 12px;cursor:pointer;transition:.15s;display:inline-flex;gap:6px;align-items:center}
button.tool:hover{background:#1e2836;border-color:#2c3949}
button.tool.on{background:rgba(88,166,255,.16);border-color:rgba(88,166,255,.45);color:#cfe6ff}

.side{display:flex;flex-direction:column;gap:14px}
.panel .hd{display:flex;align-items:center;justify-content:space-between;padding:12px 14px 0}
.label{font-size:11px;letter-spacing:.08em;text-transform:uppercase;color:var(--dim)}

.state{padding:14px 16px 16px}
.stateRow{display:flex;align-items:flex-start;gap:14px}
.stepBox{flex:1;min-width:0}
.step{font-size:30px;font-weight:650;line-height:1.15;margin-top:2px;letter-spacing:.01em}
.step small{font-size:14px;color:var(--mut);font-weight:500;margin-left:6px}
.sub{color:var(--mut);font-size:12px;margin-top:2px;font-variant-numeric:tabular-nums}
.pillCol{display:flex;flex-direction:column;gap:8px;align-items:flex-end}
.pill{font-size:12px;padding:5px 10px;border-radius:999px;border:1px solid var(--line);
      background:var(--panel2);color:var(--mut);white-space:nowrap}
.pill.good{color:#7ee787;border-color:rgba(126,231,135,.35);background:rgba(63,185,80,.10)}
.pill.bad{color:#ff7b72;border-color:rgba(248,81,73,.35);background:rgba(248,81,73,.10)}
.dets{display:flex;flex-wrap:wrap;gap:8px;margin-top:14px;min-height:28px}
.det{display:inline-flex;align-items:center;gap:7px;padding:4px 10px;border-radius:8px;
     background:rgba(255,255,255,.035);border:1px solid var(--line);font-size:12px}
.det i{width:8px;height:8px;border-radius:2px;display:inline-block}
.det b{font-weight:600;font-variant-numeric:tabular-nums}
.det span{color:var(--dim)}

.metrics{display:grid;grid-template-columns:1fr 1fr;gap:1px;background:var(--line)}
.metric{background:var(--panel2);padding:12px 14px;display:flex;flex-direction:column;gap:2px}
.metric span{font-size:11px;color:var(--dim);letter-spacing:.06em;text-transform:uppercase}
.metric b{font-size:20px;font-weight:600;font-variant-numeric:tabular-nums}
.metric b em{font-style:normal;font-size:12px;color:var(--mut);margin-left:3px;font-weight:500}

.save{padding:14px 16px 16px}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin:10px 0}
button.chipBtn{background:#18202c;border:1px solid var(--line);color:var(--txt);border-radius:8px;
               padding:6px 12px;cursor:pointer}
button.chipBtn:hover{border-color:#33414f;background:#1e2836}
.custom{display:flex;gap:8px}
.custom input{flex:1;min-width:0;background:#0b0f16;border:1px solid var(--line);border-radius:8px;
              padding:7px 10px;color:var(--txt);outline:none}
.custom input:focus{border-color:#33414f}
button.primary{background:#238636;border:1px solid #2ea043;color:#fff;border-radius:8px;
               padding:7px 14px;cursor:pointer;font-weight:600}
button.primary:hover{background:#2ea043}
.msg{font-size:12px;color:var(--mut);margin-top:8px;min-height:18px}

.chart{padding:14px 16px 12px}
#chart{width:100%;height:110px;display:block;margin-top:8px}
.legend{display:flex;gap:14px;margin-top:8px;font-size:12px;color:var(--mut);flex-wrap:wrap}
.legend i{display:inline-block;width:12px;height:3px;border-radius:2px;margin-right:6px;
          vertical-align:middle}

.toast{position:fixed;right:20px;bottom:20px;display:flex;flex-direction:column;gap:8px;z-index:40}
.toast div{background:#161d29;border:1px solid var(--line);border-left:3px solid var(--green);
           border-radius:8px;padding:10px 14px;font-size:13px;box-shadow:0 10px 30px rgba(0,0,0,.45);
           animation:in .18s ease-out}
.toast div.err{border-left-color:var(--red)}
@keyframes in{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}
</style></head><body>

<div class="top">
  <div class="brand"><span class="dot" id="dot"></span><b>装配工位</b>
    <span class="sep">/</span><span class="muted" id="conn">连接中…</span>
    <a href="/" class="muted" style="margin-left:14px;text-decoration:none;border:1px solid #1f2733;padding:2px 10px;border-radius:999px">← 重选计算方式</a></div>
  <div class="meta">
    <span class="chip" id="cRes">—</span>
    <span class="chip" id="cFrame">第 <b>—</b> 帧</span>
    <span class="chip" id="cFps"><b>—</b> fps</span>
  </div>
</div>

<main>
  <section class="panel video">
    <div class="stage">
      <canvas id="view" width="900" height="500"></canvas>
      <div class="badges">
        <span class="badge live" id="bLive">● LIVE</span>
        <span class="badge pause" id="bPause" hidden>⏸ 已暂停</span>
      </div>
    </div>
    <div class="toolbar">
      <button class="tool" id="btnPause">⏸ 暂停</button>
      <button class="tool on" id="btnBoxes">▣ 检测框</button>
      <button class="tool" id="btnFull">⛶ 全屏</button>
      <span class="grow"></span>
      <span class="hint">空格暂停 · B 框 · F 全屏 · S 保存</span>
    </div>
  </section>

  <aside class="side">
    <section class="panel state">
      <div class="stateRow">
        <div class="stepBox">
          <div class="label">当前步骤</div>
          <div class="step" id="stepName">—</div>
          <div class="sub" id="stepSub">等待阶段识别…</div>
        </div>
        <div class="pillCol">
          <div class="pill" id="pillCompass">罗盘 —</div>
          <div class="pill" id="pillDet">— 个零件</div>
        </div>
      </div>
      <div class="dets" id="dets"></div>
    </section>

    <section class="panel metrics">
      <div class="metric"><span>推理耗时</span><b id="mInfer">–<em>ms</em></b></div>
      <div class="metric"><span>帧龄</span><b id="mAge">–<em>s</em></b></div>
      <div class="metric"><span>接收帧率</span><b id="mFps">–<em>fps</em></b></div>
      <div class="metric"><span>拉取往返</span><b id="mFetch">–<em>ms</em></b></div>
    </section>

    <section class="panel mode">
      <div class="label">顶部红点计圈：在哪算</div>
      <div class="chips">
        <button class="chipBtn" id="btnModeServer">服务端</button>
        <button class="chipBtn" id="btnModeEdge">端侧</button>
      </div>
      <div class="msg" id="modeMsg">—</div>
    </section>

    <section class="panel save">
      <div class="label">采集样本（存上游原始帧，无画框）</div>
      <div class="chips" id="chips">
        <button class="chipBtn" data-label="base">base</button>
        <button class="chipBtn" data-label="support">support</button>
        <button class="chipBtn" data-label="compass">compass</button>
        <button class="chipBtn" data-label="top">top</button>
        <button class="chipBtn" data-label="all">整帧</button>
      </div>
      <div class="custom">
        <input id="label" placeholder="自定义标签（可空）">
        <button class="primary" id="btnSave">保存</button>
      </div>
      <div class="msg" id="saveMsg"></div>
    </section>

    <section class="panel chart">
      <div class="label">最近两分钟</div>
      <canvas id="chart" width="760" height="220"></canvas>
      <div class="legend">
        <span><i style="background:#3fb950"></i>推理 ms</span>
        <span><i style="background:#d29922"></i>帧龄 s</span>
        <span><i style="background:#58a6ff"></i>帧率 fps</span>
      </div>
    </section>
  </aside>
</main>
<div class="toast" id="toast"></div>

<script>
const cv = document.getElementById('view');
const ctx = cv.getContext('2d');
const chart = document.getElementById('chart');
const cctx = chart.getContext('2d');
const $ = (id) => document.getElementById(id);

const COLORS = {0:'#58a6ff', 1:'#d29922', 2:'#3fb950', 3:'#bc8cff', 4:'#8b949e'};
const STEP_NAMES = {0:'第 0 步', 1:'第 1 步', 2:'第 2 步', 3:'第 3 步', 4:'已完成'};
let names = {};
let paused = false;
let showBoxes = true;
let lastStats = null;
let lastBmp = null;

function toast(text, bad) {
  const box = document.createElement('div');
  if (bad) box.className = 'err';
  box.textContent = text;
  $('toast').appendChild(box);
  setTimeout(() => { box.style.opacity = '0'; box.style.transition = 'opacity .3s'; }, 2200);
  setTimeout(() => box.remove(), 2600);
}

function num(v, digits) {
  return (v === null || v === undefined || isNaN(v)) ? '–' : Number(v).toFixed(digits);
}

/* ---------------- 画面 ---------------- */
function drawFrame(bmp, st) {
  if (cv.width !== bmp.width || cv.height !== bmp.height) {
    cv.width = bmp.width; cv.height = bmp.height;
  }
  ctx.clearRect(0, 0, cv.width, cv.height);
  ctx.drawImage(bmp, 0, 0);
  if (!showBoxes) return;

  const boxes = st.boxes || [];
  ctx.lineWidth = Math.max(2, cv.width / 420);
  ctx.font = Math.max(13, cv.width / 62) + 'px ui-sans-serif,system-ui';
  ctx.textBaseline = 'bottom';
  for (const b of boxes) {
    const [x1, y1, x2, y2, cls, conf] = b;
    const color = COLORS[cls] || '#8b949e';
    ctx.strokeStyle = color;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    const label = (names[cls] || ('cls' + cls)) + ' ' + Number(conf).toFixed(2);
    const tw = ctx.measureText(label).width + 10;
    const th = parseInt(ctx.font) + 8;
    const ly = Math.max(th, y1);
    ctx.fillStyle = 'rgba(5,8,12,.72)';
    ctx.fillRect(x1, ly - th, tw, th);
    ctx.fillStyle = color;
    ctx.fillText(label, x1 + 5, ly - 4);
  }
}

function drawChart(hist) {
  const w = chart.width, h = chart.height;
  cctx.clearRect(0, 0, w, h);
  cctx.strokeStyle = '#1f2733'; cctx.lineWidth = 1;
  for (let i = 0; i <= 3; i++) {
    const y = Math.round(h - 2 - (h - 10) * i / 3) + .5;
    cctx.beginPath(); cctx.moveTo(0, y); cctx.lineTo(w, y); cctx.stroke();
  }
  if (!hist || hist.length < 2) return;
  const series = [
    {key: 'infer', color: '#3fb950', scale: Math.max(10, ...hist.map(d => d.infer))},
    {key: 'age', color: '#d29922', scale: Math.max(0.5, ...hist.map(d => d.age))},
    {key: 'fps', color: '#58a6ff', scale: Math.max(5, ...hist.map(d => d.fps))},
  ];
  cctx.lineWidth = 2;
  for (const s of series) {
    cctx.strokeStyle = s.color;
    cctx.beginPath();
    hist.forEach((d, i) => {
      const x = i / (hist.length - 1) * w;
      const y = h - 4 - Math.min(1, (d[s.key] || 0) / s.scale) * (h - 14);
      i ? cctx.lineTo(x, y) : cctx.moveTo(x, y);
    });
    cctx.stroke();
  }
}

/* ---------------- 状态面板 ---------------- */
function renderState(stats) {
  const st = stats.state || {};
  lastStats = stats;
  if (st.size && st.size[0]) $('cRes').innerHTML = '画面 <b>' + st.size[0] + '×' + st.size[1] + '</b>';
  $('cFrame').innerHTML = '第 <b>' + (st.count ?? '—') + '</b> 帧';
  $('cFps').innerHTML = '<b>' + num(stats.fps, 1) + '</b> fps';

  const dot = $('dot');
  dot.className = 'dot ' + (stats.ok ? 'ok' : 'bad');
  $('conn').textContent = stats.ok ? '已连接' : ('断开：' + (stats.error || '未知'));
  $('conn').style.color = stats.ok ? 'var(--mut)' : 'var(--red)';

  // 步骤：电脑端阶段模型结果（下行帧预留槽）
  const hand = st.hand || null;
  if (hand && hand.cls !== undefined && STEP_NAMES[hand.cls]) {
    $('stepName').textContent = STEP_NAMES[hand.cls];
    $('stepSub').textContent = '阶段模型 置信度 ' + num(hand.conf, 3);
  } else {
    $('stepName').textContent = '—';
    $('stepSub').textContent = '等待阶段识别…';
  }

  // 罗盘正反
  const pill = $('pillCompass');
  const cmp = st.compass;
  if (cmp && cmp.label) {
    const front = cmp.label === 'front';
    pill.textContent = (front ? '罗盘 正面 ✓' : '罗盘 装反 ✗') + ' ' + num(cmp.ratio, 2);
    pill.className = 'pill ' + (front ? 'good' : 'bad');
  } else {
    pill.textContent = '罗盘 —';
    pill.className = 'pill';
  }

  // 零件列表
  const boxes = st.boxes || [];
  $('pillDet').textContent = boxes.length + ' 个零件';
  const dets = $('dets');
  dets.innerHTML = '';
  for (const b of boxes) {
    const cls = b[4], conf = b[5];
    const d = document.createElement('div');
    d.className = 'det';
    d.innerHTML = '<i style="background:' + (COLORS[cls] || '#8b949e') + '"></i>' +
                  (names[cls] || ('cls' + cls)) + ' <b>' + Number(conf).toFixed(2) + '</b>';
    dets.appendChild(d);
  }
  if (!boxes.length) {
    const d = document.createElement('div');
    d.className = 'det';
    d.innerHTML = '<span>画面里没有检测到零件</span>';
    dets.appendChild(d);
  }

  $('mInfer').innerHTML = num(st.ms, 1) + '<em>ms</em>';
  $('mAge').innerHTML = num(st.age, 2) + '<em>s</em>';
  $('mFps').innerHTML = num(stats.fps, 1) + '<em>fps</em>';
  $('mFetch').innerHTML = num(stats.fetch_ms, 1) + '<em>ms</em>';

  drawChart(stats.history || []);
}

/* ---------------- 主循环 ---------------- */
let ticking = false;
async function tick() {
  refreshMode();
  if (ticking) return;          // 上一轮还没回来就跳过，避免请求叠起来
  ticking = true;
  try {
    const stats = await (await fetch('/stats', {cache: 'no-store'})).json();
    if (stats.names && Object.keys(stats.names).length) names = stats.names;
    renderState(stats);
    if (!paused) {
      const blob = await (await fetch('/frame.jpg?t=' + Date.now(), {cache: 'no-store'})).blob();
      if (blob && blob.size > 0) {
        if (lastBmp) lastBmp.close();
        lastBmp = await createImageBitmap(blob);
        drawFrame(lastBmp, stats.state || {});
      }
    }
  } catch (e) {
    $('dot').className = 'dot bad';
    $('conn').textContent = '出错：' + e.message;
  } finally {
    ticking = false;
  }
}

/* ---------------- 交互 ---------------- */
function togglePause() {
  paused = !paused;
  $('btnPause').textContent = paused ? '▶ 继续' : '⏸ 暂停';
  $('btnPause').classList.toggle('on', paused);
  $('bPause').hidden = !paused;
  $('bLive').style.opacity = paused ? '.35' : '1';
}

function toggleBoxes() {
  showBoxes = !showBoxes;
  $('btnBoxes').classList.toggle('on', showBoxes);
  if (lastBmp && !paused) drawFrame(lastBmp, (lastStats && lastStats.state) || {});
}

async function setMode(which) {
  try {
    const r = await (await fetch('/mode?top=' + which, {cache: 'no-store'})).json();
    if (r && r.ok) {
      document.getElementById('modeMsg').textContent =
        '当前：' + (r.top_mode === 'edge' ? '端侧（树莓派算）' : '服务端（电脑算）');
    }
  } catch (e) {}
}

async function refreshMode() {
  try {
    const r = await (await fetch('/mode', {cache: 'no-store'})).json();
    if (!r || !r.ok) return;
    const txt = r.top_mode === 'edge' ? '端侧（树莓派算）' : '服务端（电脑算）';
    const tt = r.top_turns || {};
    document.getElementById('modeMsg').textContent =
      '当前：' + txt + ' · 圈数 ' + (tt.turns ?? 0).toFixed(2) + '/' + (tt.target ?? 2);
    document.getElementById('btnModeServer').classList.toggle('on', r.top_mode !== 'edge');
    document.getElementById('btnModeEdge').classList.toggle('on', r.top_mode === 'edge');
  } catch (e) {}
}

document.getElementById('btnModeServer').onclick = () => setMode('server');
document.getElementById('btnModeEdge').onclick = () => setMode('edge');

async function save(label) {
  const msg = $('saveMsg');
  const clean = (label || '').trim();
  msg.textContent = '保存中…';
  try {
    const res = await (await fetch('/save' + (clean ? ('?label=' + encodeURIComponent(clean)) : ''),
                                   {method: 'POST'})).json();
    if (res.ok) {
      msg.textContent = '已保存：' + res.path;
      toast('已保存 ' + res.path.split('/').pop());
    } else {
      msg.textContent = '失败：' + (res.error || '未知错误');
      toast('保存失败：' + (res.error || ''), true);
    }
  } catch (e) {
    msg.textContent = '失败：' + e.message;
    toast('保存失败：' + e.message, true);
  }
}

$('btnPause').addEventListener('click', togglePause);
$('btnBoxes').addEventListener('click', toggleBoxes);
$('btnSave').addEventListener('click', () => save($('label').value));
$('btnFull').addEventListener('click', () => {
  const el = document.querySelector('.stage');
  if (document.fullscreenElement) document.exitFullscreen();
  else el.requestFullscreen && el.requestFullscreen();
});
for (const b of document.querySelectorAll('#chips .chipBtn')) {
  b.addEventListener('click', () => save(b.dataset.label));
}
document.addEventListener('keydown', (e) => {
  if (e.target && /INPUT|TEXTAREA/.test(e.target.tagName)) return;
  if (e.code === 'Space') { e.preventDefault(); togglePause(); }
  else if (e.key === 'b' || e.key === 'B') toggleBoxes();
  else if (e.key === 'f' || e.key === 'F') $('btnFull').click();
  else if (e.key === 's' || e.key === 'S') $('btnSave').click();
});

setInterval(tick, 300);   /* 300ms 一档：再快会把 Firefox 拖到占满一两个核 */
tick();
</script></body></html>
"""


# ---------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    sampler: Sampler = None

    def log_message(self, fmt, *args):
        pass

    def _send(self, body: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store, max-age=0")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):                                      # noqa: N802
        path = self.path.split("?", 1)[0].rstrip("/") or "/"
        if path == "/save":
            query = self.path.split("?", 1)
            suffix = "?" + query[1] if len(query) > 1 else ""
            status, body = self.sampler.forward("/save" + suffix)
            self._send(body, "application/json; charset=utf-8", status)
            return
        if path == "/mode":
            query = self.path.split("?", 1)
            suffix = "?" + query[1] if len(query) > 1 else ""
            status, body = self.sampler.forward_get("/mode" + suffix)
            self._send(body, "application/json; charset=utf-8", status)
            return
        self._send(b"not found", "text/plain; charset=utf-8", 404)

    def do_GET(self):                                       # noqa: N802
        path = self.path.split("?", 1)[0].rstrip("/") or "/"
        sampler = self.sampler
        if path == "/":
            self._send(CHOOSE.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path in ("/monitor", "/page"):
            self._send(PAGE.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path == "/frame.jpg":
            jpeg = sampler.frame()
            if not jpeg:
                self._send(b"no frame yet", "text/plain; charset=utf-8", 503)
                return
            self._send(jpeg, "image/jpeg")
            return
        if path == "/save":
            query = self.path.split("?", 1)
            suffix = "?" + query[1] if len(query) > 1 else ""
            status, body = self.sampler.forward("/save" + suffix)
            self._send(body, "application/json; charset=utf-8", status)
            return
        if path == "/mode":
            query = self.path.split("?", 1)
            suffix = "?" + query[1] if len(query) > 1 else ""
            status, body = self.sampler.forward_get("/mode" + suffix)
            self._send(body, "application/json; charset=utf-8", status)
            return
        if path == "/stats":
            snap = sampler.snapshot()
            snap.pop("jpeg", None)
            body = json.dumps(snap, ensure_ascii=False).encode("utf-8")
            self._send(body, "application/json; charset=utf-8")
            return
        if path == "/health":
            snap = sampler.snapshot()
            self._send(json.dumps({"ok": snap["ok"], "upstream": sampler.upstream,
                                   "error": snap["error"]}).encode(),
                       "application/json; charset=utf-8")
            return
        self._send(b"not found", "text/plain; charset=utf-8", 404)


def main() -> int:
    parser = argparse.ArgumentParser(description="延时 + 视频流监控台（从识别服务捞帧）")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--upstream", default="http://127.0.0.1:8080",
                        help="识别服务地址（server/run_server.py 那个）")
    parser.add_argument("--poll-hz", type=float, default=5.0, help="从上游拉帧/状态的频率")
    args = parser.parse_args()

    Handler.sampler = Sampler(args.upstream, args.poll_hz)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[monitor] 监控台 http://{args.host}:{args.port}/   （上游 {args.upstream}）")
    print("[monitor] 页面上的数：推理耗时 / 帧龄 / 实际帧率 / 拉取往返")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[monitor] 已停止")
    finally:
        server.server_close()
        Handler.sampler.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
