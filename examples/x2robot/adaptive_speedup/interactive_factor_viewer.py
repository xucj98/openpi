#!/usr/bin/env python3
# ruff: noqa: RUF001
"""Interactive browser for X2Robot speedup factors and synchronized camera frames."""

from __future__ import annotations

import argparse
import base64
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
import json
import math
from pathlib import Path
import threading
from urllib.parse import parse_qs
from urllib.parse import urlparse
import webbrowser

import cv2

CAMERAS = (
    ("face", "正面视角", "faceImg.mp4"),
    ("left", "左腕视角", "leftImg.mp4"),
    ("right", "右腕视角", "rightImg.mp4"),
)


def scan_dataset(data_dir: str) -> dict:
    root = Path(data_dir).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"数据集目录不存在：{root}")
    factor_sets: dict[str, list[str]] = {}
    episodes = sorted(
        (path for path in root.iterdir() if path.is_dir() and not path.name.startswith(".")),
        key=lambda path: path.name,
    )
    for episode_dir in episodes:
        for factor_file in sorted(episode_dir.glob("factor/*/adaptive_factor.json")):
            factor_sets.setdefault(factor_file.parent.name, []).append(episode_dir.name)
    if not factor_sets:
        raise ValueError(f"没有找到 factor/*/adaptive_factor.json：{root}")
    return {
        "data_dir": str(root),
        "factor_sets": [{"name": name, "episodes": names} for name, names in sorted(factor_sets.items())],
    }


def _episode_dir(data_dir: str, episode: str) -> Path:
    root = Path(data_dir).expanduser().resolve()
    candidate = (root / episode).resolve()
    if candidate.parent != root or not candidate.is_dir():
        raise ValueError(f"轨迹目录无效：{episode}")
    return candidate


def load_episode(data_dir: str, episode: str, factor_set: str) -> dict:
    episode_dir = _episode_dir(data_dir, episode)
    if Path(factor_set).name != factor_set:
        raise ValueError(f"参数目录无效：{factor_set}")
    factor_path = episode_dir / "factor" / factor_set / "adaptive_factor.json"
    if not factor_path.is_file():
        raise ValueError(f"加速因子文件不存在：{factor_path}")
    with factor_path.open(encoding="utf-8") as file:
        document = json.load(file)
    raw_factors = document.get("factors")
    if not isinstance(raw_factors, list) or not raw_factors:
        raise ValueError(f"加速因子为空或格式错误：{factor_path}")
    factors = [float(value) for value in raw_factors]
    if not all(math.isfinite(value) for value in factors):
        raise ValueError(f"加速因子包含非有限值：{factor_path}")

    cameras = []
    for key, label, filename in CAMERAS:
        path = episode_dir / filename
        count = 0
        if path.is_file():
            capture = cv2.VideoCapture(str(path))
            if capture.isOpened():
                count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            capture.release()
        cameras.append({"key": key, "label": label, "filename": filename, "available": count > 0, "frame_count": count})
    return {
        "episode": episode,
        "factor_set": factor_set,
        "factors": factors,
        "fps": float(document.get("fps", 0.0) or 0.0),
        "params": document.get("params", {}),
        "frame_count": len(factors),
        "cameras": cameras,
    }


class VideoFrameCache:
    """Small LRU of open videos, optimized for sequential arrow-key navigation."""

    def __init__(self, max_open: int = 6, image_width: int = 640, jpeg_quality: int = 86):
        self.max_open = max_open
        self.image_width = image_width
        self.jpeg_quality = jpeg_quality
        self._captures: OrderedDict[str, tuple[cv2.VideoCapture, int]] = OrderedDict()
        self._lock = threading.Lock()

    def _capture(self, path: Path) -> tuple[cv2.VideoCapture, int]:
        key = str(path)
        cached = self._captures.pop(key, None)
        if cached is None:
            capture = cv2.VideoCapture(key)
            if not capture.isOpened():
                capture.release()
                raise ValueError(f"无法打开视频：{path}")
            cached = (capture, -1)
        self._captures[key] = cached
        while len(self._captures) > self.max_open:
            _, (old_capture, _) = self._captures.popitem(last=False)
            old_capture.release()
        return cached

    def read(self, path: Path, frame_idx: int) -> str:
        with self._lock:
            capture, last_frame = self._capture(path)
            if frame_idx != last_frame + 1:
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = capture.read()
            self._captures[str(path)] = (capture, frame_idx if ok else -1)
            if not ok:
                raise ValueError(f"无法读取 {path.name} 的第 {frame_idx} 帧")
            height, width = frame.shape[:2]
            if self.image_width > 0 and width > self.image_width:
                height = max(1, round(height * self.image_width / width))
                frame = cv2.resize(frame, (self.image_width, height), interpolation=cv2.INTER_AREA)
            ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
            if not ok:
                raise ValueError(f"JPEG 编码失败：{path.name}")
            return base64.b64encode(encoded).decode("ascii")

    def close(self):
        with self._lock:
            for capture, _ in self._captures.values():
                capture.release()
            self._captures.clear()


def load_frame(data_dir: str, episode: str, frame_idx: int, cache: VideoFrameCache) -> dict:
    episode_dir = _episode_dir(data_dir, episode)
    if frame_idx < 0:
        raise ValueError("帧号不能小于 0")
    images, errors = {}, {}
    for key, _label, filename in CAMERAS:
        path = episode_dir / filename
        if not path.is_file():
            images[key], errors[key] = None, f"缺少 {filename}"
            continue
        try:
            images[key] = cache.read(path, frame_idx)
        except ValueError as exc:
            images[key], errors[key] = None, str(exc)
    return {"frame": frame_idx, "images": images, "errors": errors}


INDEX_HTML = r"""<!doctype html><html lang="zh-CN"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>自适应加速因子查看器</title><style>
:root{color-scheme:dark;--bg:#0b1020;--panel:#121a2b;--line:#263451;--text:#e9eef9;--muted:#8fa0bb;--cyan:#26d7b2;--red:#ff647c}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 system-ui,sans-serif}main{width:min(1500px,100%);margin:auto;padding:18px}h1{margin:0 0 4px;font-size:23px}.hint{color:var(--muted);margin-bottom:14px}
.toolbar,.panel{background:var(--panel);border:1px solid var(--line);border-radius:12px}.toolbar{padding:12px;display:grid;grid-template-columns:minmax(340px,2fr) minmax(180px,1fr) minmax(260px,1.5fr);gap:10px;align-items:end}
label{display:block;color:var(--muted);font-size:12px;margin-bottom:5px}.path-row{display:flex;gap:8px}input,select,button{border:1px solid #334461;border-radius:7px;background:#0c1425;color:var(--text);padding:8px 10px;min-width:0}input,select{width:100%}button{cursor:pointer;background:#17243b;font-weight:600;white-space:nowrap}button:hover{border-color:var(--cyan)}
#status{min-height:26px;padding:8px 3px 0;color:var(--muted)}#status.error{color:#ff9cae}.camera-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}.camera{overflow:hidden;position:relative;min-height:180px}.camera h2{position:absolute;z-index:2;top:8px;left:10px;margin:0;padding:3px 7px;border-radius:5px;background:#050912bb;font-size:13px}.camera img{width:100%;height:100%;min-height:180px;object-fit:contain;display:block;background:#050914}.missing{position:absolute;inset:0;display:grid;place-items:center;color:var(--muted);padding:30px;text-align:center}
.chart-panel{margin-top:10px;padding:12px}#chart{width:100%;height:280px;display:block;cursor:crosshair}.frame-controls{display:grid;grid-template-columns:auto minmax(180px,1fr) 92px auto;gap:9px;align-items:center;margin-top:10px}#frameSlider{accent-color:var(--cyan);padding:0}#readout{font:600 14px ui-monospace,monospace;color:var(--cyan);min-width:250px;text-align:right}.params{margin-top:8px;color:var(--muted);font:12px ui-monospace,monospace;overflow-wrap:anywhere}
@media(max-width:900px){.toolbar,.camera-grid{grid-template-columns:1fr}.frame-controls{grid-template-columns:auto 1fr 82px}#readout{grid-column:1/-1;text-align:left}}
</style></head><body><main>
<h1>自适应加速因子查看器</h1><div class="hint">选择参数与轨迹后，拖动滑条、点击曲线或使用 ← / → 切换帧。</div>
<section class="toolbar"><div><label>数据集目录（服务端路径）</label><div class="path-row"><input id="dataDir" placeholder="/mnt/.../dataset"><button id="loadBtn">加载目录</button></div></div><div><label>加速参数</label><select id="factorSet"></select></div><div><label>轨迹</label><select id="episode"></select></div></section>
<div id="status">请输入数据集目录。</div><section class="camera-grid">
<div class="panel camera"><h2>正面视角</h2><img id="image-face"><div class="missing" id="missing-face">尚未加载</div></div>
<div class="panel camera"><h2>左腕视角</h2><img id="image-left"><div class="missing" id="missing-left">尚未加载</div></div>
<div class="panel camera"><h2>右腕视角</h2><img id="image-right"><div class="missing" id="missing-right">尚未加载</div></div></section>
<section class="panel chart-panel"><canvas id="chart"></canvas><div class="frame-controls"><button id="prevBtn">← 上一帧</button><input id="frameSlider" type="range" min="0" max="0" value="0"><input id="frameInput" type="number" min="0" max="0" value="0"><div id="readout">Frame — / Factor —</div></div><div class="params" id="params"></div></section>
</main><script>
const initialDataDir=__INITIAL_DATA_DIR__,state={dataset:null,episode:null,frame:0,request:0},$=id=>document.getElementById(id);
function status(message,error=false){$("status").textContent=message;$("status").className=error?"error":""}
async function api(path,params){const r=await fetch(path+"?"+new URLSearchParams(params)),body=await r.json();if(!r.ok)throw new Error(body.error||("HTTP "+r.status));return body}
function options(select,values){select.replaceChildren(...values.map(value=>new Option(value,value)))}
function currentFactorSet(){return state.dataset?.factor_sets.find(item=>item.name===$("factorSet").value)}
async function loadDataset(){try{status("正在扫描因子文件…");state.dataset=await api("/api/dataset",{data_dir:$("dataDir").value.trim()});$("dataDir").value=state.dataset.data_dir;options($("factorSet"),state.dataset.factor_sets.map(item=>item.name));await factorSetChanged()}catch(error){status(error.message,true)}}
async function factorSetChanged(){const item=currentFactorSet();options($("episode"),item?item.episodes:[]);await loadEpisode()}
async function loadEpisode(){if(!state.dataset||!$("episode").value)return;try{status("正在读取轨迹信息…");state.episode=await api("/api/episode",{data_dir:state.dataset.data_dir,episode:$("episode").value,factor_set:$("factorSet").value});const max=Math.max(0,state.episode.frame_count-1);$("frameSlider").max=max;$("frameInput").max=max;$("params").textContent="参数："+JSON.stringify(state.episode.params)+" ｜ FPS："+(state.episode.fps||"未知")+" ｜ 因子帧数："+state.episode.frame_count;status("已加载 "+state.episode.episode+"（"+state.episode.frame_count+" 帧）");setFrame(0)}catch(error){status(error.message,true)}}
function setFrame(value){if(!state.episode)return;state.frame=Math.max(0,Math.min(state.episode.frame_count-1,Math.round(Number(value)||0)));$("frameSlider").value=state.frame;$("frameInput").value=state.frame;const factor=state.episode.factors[state.frame];$("readout").textContent="Frame "+state.frame+" / "+(state.episode.frame_count-1)+" · Factor "+factor.toFixed(2)+"×";drawChart();loadImages()}
async function loadImages(){const request=++state.request;try{const data=await api("/api/frame",{data_dir:state.dataset.data_dir,episode:state.episode.episode,frame:state.frame});if(request!==state.request)return;for(const key of ["face","left","right"]){const image=$("image-"+key),missing=$("missing-"+key);if(data.images[key]){image.src="data:image/jpeg;base64,"+data.images[key];missing.style.display="none"}else{image.removeAttribute("src");missing.textContent=data.errors[key]||"图像不可用";missing.style.display="grid"}}}catch(error){if(request===state.request)status(error.message,true)}}
function drawChart(){if(!state.episode)return;const canvas=$("chart"),dpr=window.devicePixelRatio||1,rect=canvas.getBoundingClientRect();canvas.width=Math.round(rect.width*dpr);canvas.height=Math.round(rect.height*dpr);const c=canvas.getContext("2d");c.scale(dpr,dpr);const W=rect.width,H=rect.height,p={l:52,r:18,t:20,b:34},iw=W-p.l-p.r,ih=H-p.t-p.b,f=state.episode.factors,n=f.length,min=Math.min(...f),max=Math.max(...f),pad=Math.max(.2,(max-min)*.1),lo=Math.max(0,min-pad),hi=max+pad,x=i=>p.l+(n<=1?0:i/(n-1))*iw,y=v=>p.t+(hi-v)/(hi-lo||1)*ih;c.clearRect(0,0,W,H);c.strokeStyle="#263451";c.fillStyle="#8fa0bb";c.font="12px system-ui";c.lineWidth=1;for(let i=0;i<=4;i++){const yy=p.t+ih*i/4,val=hi-(hi-lo)*i/4;c.beginPath();c.moveTo(p.l,yy);c.lineTo(W-p.r,yy);c.stroke();c.fillText(val.toFixed(1)+"×",5,yy+4)}c.fillText("0",p.l,H-10);const end=String(n-1);c.fillText(end,W-p.r-c.measureText(end).width,H-10);c.strokeStyle="#26d7b2";c.lineWidth=2;c.beginPath();f.forEach((v,i)=>i?c.lineTo(x(i),y(v)):c.moveTo(x(i),y(v)));c.stroke();const cx=x(state.frame),cy=y(f[state.frame]);c.strokeStyle="#ff647c";c.lineWidth=1.5;c.beginPath();c.moveTo(cx,p.t);c.lineTo(cx,p.t+ih);c.stroke();c.fillStyle="#ff647c";c.beginPath();c.arc(cx,cy,5,0,Math.PI*2);c.fill()}
$("loadBtn").onclick=loadDataset;$("dataDir").addEventListener("keydown",e=>{if(e.key==="Enter")loadDataset()});$("factorSet").onchange=factorSetChanged;$("episode").onchange=loadEpisode;$("prevBtn").onclick=()=>setFrame(state.frame-1);$("frameSlider").oninput=e=>setFrame(e.target.value);$("frameInput").onchange=e=>setFrame(e.target.value);$("chart").onclick=e=>{if(!state.episode)return;const r=e.currentTarget.getBoundingClientRect();setFrame((e.clientX-r.left-52)/(r.width-70)*(state.episode.frame_count-1))};document.addEventListener("keydown",e=>{if(e.target.matches("input,select,button"))return;if(e.key==="ArrowLeft"){e.preventDefault();setFrame(state.frame-1)}if(e.key==="ArrowRight"){e.preventDefault();setFrame(state.frame+1)}});window.addEventListener("resize",drawChart);if(initialDataDir){$("dataDir").value=initialDataDir;loadDataset()}
</script></body></html>"""


def make_handler(initial_data_dir: str, cache: VideoFrameCache):
    page = INDEX_HTML.replace("__INITIAL_DATA_DIR__", json.dumps(initial_data_dir, ensure_ascii=False))

    class ViewerHandler(BaseHTTPRequestHandler):
        def _send_json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK):
            encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self):  # noqa: N802
            parsed = urlparse(self.path)
            query = {key: values[-1] for key, values in parse_qs(parsed.query).items()}
            try:
                if parsed.path == "/":
                    encoded = page.encode()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(encoded)))
                    self.end_headers()
                    self.wfile.write(encoded)
                elif parsed.path == "/api/dataset":
                    self._send_json(scan_dataset(query.get("data_dir", "")))
                elif parsed.path == "/api/episode":
                    result = load_episode(query.get("data_dir", ""), query.get("episode", ""), query.get("factor_set", ""))
                    self._send_json(result)
                elif parsed.path == "/api/frame":
                    result = load_frame(query.get("data_dir", ""), query.get("episode", ""), int(query.get("frame", "0")), cache)
                    self._send_json(result)
                else:
                    self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
            except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)

        def log_message(self, format, *args):
            if self.server.verbose:
                super().log_message(format, *args)

    return ViewerHandler


def main():
    parser = argparse.ArgumentParser(description="交互查看轨迹三视角图像及自适应加速因子")
    parser.add_argument("--data_dir", default="", help="启动后自动加载的数据集目录，也可在页面中输入")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址；远程访问时可设为 0.0.0.0")
    parser.add_argument("--port", type=int, default=7860, help="监听端口")
    parser.add_argument("--image_width", type=int, default=640, help="传到页面的单路图像最大宽度；0 表示原尺寸")
    parser.add_argument("--jpeg_quality", type=int, default=86, choices=range(1, 101), metavar="[1-100]")
    parser.add_argument("--open_browser", action="store_true", help="启动后用本机默认浏览器打开页面")
    parser.add_argument("--verbose", action="store_true", help="打印每个 HTTP 请求")
    args = parser.parse_args()

    if args.data_dir:
        scan_dataset(args.data_dir)
    cache = VideoFrameCache(image_width=args.image_width, jpeg_quality=args.jpeg_quality)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(args.data_dir, cache))
    server.verbose = args.verbose
    shown_host = "127.0.0.1" if args.host == "0.0.0.0" else args.host
    url = f"http://{shown_host}:{args.port}"
    print(f"自适应加速因子查看器：{url}")
    print("按 Ctrl+C 停止服务")
    if args.open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\\n正在停止…")
    finally:
        server.server_close()
        cache.close()


if __name__ == "__main__":
    main()
