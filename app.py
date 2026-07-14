"""
Traffic Signal Color Detection - Single File Project
---------------------------------------------------
Run:
  python -m venv .venv
  .venv\Scripts\activate      # Windows PowerShell
  pip install -r requirements.txt
  python app.py
Open: http://127.0.0.1:5000

This app uses Python + OpenCV + NumPy + SQLite + Flask and embeds
HTML/CSS/JavaScript in this one file. Pandas and Matplotlib are optional:
- Pandas is used for CSV export when available.
- Matplotlib is imported only inside /chart.png so your app will not crash
  if Matplotlib is broken on Python 3.14.
"""

from __future__ import annotations
import base64
import csv
import io
import json
import os
import sqlite3
import sys
import time
from datetime import datetime
from typing import Any, Dict, List, Tuple

try:
    import cv2
    import numpy as np
except Exception as exc:
    print("\nOpenCV/NumPy missing. Run: pip install opencv-python numpy flask pandas\n")
    raise exc

try:
    import pandas as pd
except Exception:
    pd = None

from flask import Flask, Response, jsonify, request, send_file

APP_TITLE = "Traffic Signal Color Detection"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "detections.db")
MAX_IMAGE_MB = 8

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_IMAGE_MB * 1024 * 1024


def db_connect() -> sqlite3.Connection:
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con


def init_db() -> None:
    with db_connect() as con:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                result_color TEXT NOT NULL,
                confidence REAL NOT NULL,
                red_area INTEGER NOT NULL,
                yellow_area INTEGER NOT NULL,
                green_area INTEGER NOT NULL,
                total_area INTEGER NOT NULL,
                note TEXT
            )
            """
        )
        con.commit()


def insert_detection(row: Dict[str, Any]) -> None:
    with db_connect() as con:
        con.execute(
            """
            INSERT INTO detections
            (created_at, result_color, confidence, red_area, yellow_area, green_area, total_area, note)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                row.get("result_color", "UNKNOWN"),
                float(row.get("confidence", 0.0)),
                int(row.get("areas", {}).get("RED", 0)),
                int(row.get("areas", {}).get("YELLOW", 0)),
                int(row.get("areas", {}).get("GREEN", 0)),
                int(row.get("total_area", 0)),
                row.get("note", ""),
            ),
        )
        con.commit()


def get_history(limit: int = 50) -> List[Dict[str, Any]]:
    with db_connect() as con:
        rows = con.execute(
            "SELECT * FROM detections ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def image_to_base64(img_bgr: np.ndarray) -> str:
    ok, buffer = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise ValueError("Could not encode image")
    return "data:image/jpeg;base64," + base64.b64encode(buffer).decode("utf-8")


def read_image_from_request() -> np.ndarray:
    if "image" in request.files:
        raw = request.files["image"].read()
    else:
        data = request.form.get("image_data") or ""
        if "," in data:
            data = data.split(",", 1)[1]
        raw = base64.b64decode(data) if data else b""
    if not raw:
        raise ValueError("No image received")
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Invalid image file")
    return img


def resize_for_speed(img: np.ndarray, max_width: int = 900) -> np.ndarray:
    h, w = img.shape[:2]
    if w <= max_width:
        return img
    scale = max_width / float(w)
    return cv2.resize(img, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA)


def clean_mask(mask: np.ndarray) -> np.ndarray:
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


def make_color_masks(img_bgr: np.ndarray) -> Dict[str, np.ndarray]:
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    red1 = cv2.inRange(hsv, np.array([0, 80, 80]), np.array([10, 255, 255]))
    red2 = cv2.inRange(hsv, np.array([170, 80, 80]), np.array([180, 255, 255]))
    red = cv2.bitwise_or(red1, red2)
    yellow = cv2.inRange(hsv, np.array([18, 80, 80]), np.array([38, 255, 255]))
    green = cv2.inRange(hsv, np.array([40, 60, 60]), np.array([90, 255, 255]))
    return {"RED": clean_mask(red), "YELLOW": clean_mask(yellow), "GREEN": clean_mask(green)}


def contour_boxes(mask: np.ndarray, min_area: int) -> List[Tuple[int, int, int, int, float]]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: List[Tuple[int, int, int, int, float]] = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if w == 0 or h == 0:
            continue
        ratio = w / float(h)
        if 0.35 <= ratio <= 2.8:
            boxes.append((x, y, w, h, float(area)))
    boxes.sort(key=lambda b: b[4], reverse=True)
    return boxes


def detect_signal_color(img_bgr: np.ndarray) -> Dict[str, Any]:
    start = time.time()
    img = resize_for_speed(img_bgr)
    output = img.copy()
    masks = make_color_masks(img)
    min_area = max(80, int(img.shape[0] * img.shape[1] * 0.00035))
    draw_colors = {"RED": (0, 0, 255), "YELLOW": (0, 220, 255), "GREEN": (0, 180, 0)}
    areas: Dict[str, int] = {}
    best_boxes: Dict[str, List[Tuple[int, int, int, int, float]]] = {}

    for name, mask in masks.items():
        boxes = contour_boxes(mask, min_area)
        best_boxes[name] = boxes[:3]
        areas[name] = int(sum(b[4] for b in boxes[:3]))
        for x, y, w, h, area in boxes[:3]:
            cv2.rectangle(output, (x, y), (x + w, y + h), draw_colors[name], 2)
            cv2.putText(
                output,
                f"{name} {int(area)}",
                (x, max(20, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                draw_colors[name],
                2,
            )

    total = max(1, sum(areas.values()))
    result = max(areas, key=areas.get)
    confidence = round((areas[result] / total) * 100, 2) if areas[result] > 0 else 0.0
    if areas[result] < min_area or confidence < 35:
        result = "UNKNOWN"
        note = "No clear traffic light color found. Try a closer/brighter image."
    elif result == "RED":
        note = "STOP signal detected."
    elif result == "YELLOW":
        note = "WAIT / READY signal detected."
    else:
        note = "GO signal detected."

    cv2.rectangle(output, (10, 10), (520, 78), (20, 20, 20), -1)
    cv2.putText(output, f"Detected: {result}", (25, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.putText(output, f"Confidence: {confidence}%", (25, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 230, 230), 2)
    return {
        "result_color": result,
        "confidence": confidence,
        "areas": areas,
        "total_area": int(total),
        "boxes": {k: [list(b) for b in v] for k, v in best_boxes.items()},
        "note": note,
        "processing_ms": int((time.time() - start) * 1000),
        "annotated_image": image_to_base64(output),
    }


HTML_PAGE = r"""
<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Traffic Signal Color Detection</title>
<style>
*{box-sizing:border-box}body{margin:0;font-family:Inter,Arial,sans-serif;background:#07111f;color:#eaf2ff}.hero{padding:26px;background:linear-gradient(135deg,#0f172a,#123c69)}.hero h1{margin:0;font-size:32px}.hero p{margin:8px 0 0;color:#b8d5f7}.wrap{max-width:1180px;margin:20px auto;padding:0 16px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}@media(max-width:850px){.grid{grid-template-columns:1fr}}.card{background:#0d1b2e;border:1px solid #1c3354;border-radius:18px;padding:18px;box-shadow:0 12px 30px #0005}.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center}button,.btn{border:0;border-radius:12px;padding:11px 16px;background:#38bdf8;color:#06121e;font-weight:800;cursor:pointer;text-decoration:none}button.alt{background:#253a5c;color:#eaf2ff}button.green{background:#22c55e}button.red{background:#ef4444;color:#fff}input[type=file]{width:100%;padding:14px;border:1px dashed #45658f;border-radius:12px;background:#091528;color:#dbeafe}.preview{width:100%;max-height:430px;object-fit:contain;background:#050b13;border-radius:14px;border:1px solid #20385b}video,canvas{width:100%;border-radius:14px;background:#050b13;border:1px solid #20385b}.result{font-size:44px;font-weight:900;margin:8px 0}.pill{display:inline-block;padding:8px 12px;border-radius:99px;background:#142842;margin:5px}.muted{color:#a5b4c9}.tablewrap{overflow:auto;max-height:270px}table{width:100%;border-collapse:collapse}td,th{padding:10px;border-bottom:1px solid #1d3557;text-align:left}th{color:#93c5fd}.bars{display:grid;gap:12px}.bar{height:32px;background:#15243b;border-radius:12px;overflow:hidden}.bar span{display:block;height:100%;width:0%;transition:.4s}.r{background:#ef4444}.y{background:#facc15}.g{background:#22c55e}.footer{padding:18px;text-align:center;color:#8ea9cc}code{background:#07111f;padding:3px 6px;border-radius:6px}.small{font-size:13px}.ok{color:#22c55e}.bad{color:#fb7185}
</style></head><body>
<div class="hero"><h1>🚦 Traffic Signal Color Detection</h1><p>Python + OpenCV + NumPy + Flask + SQLite + HTML/CSS/JavaScript in one <code>app.py</code></p></div>
<div class="wrap"><div class="grid"><div class="card"><h2>1) Upload Image</h2><input id="file" type="file" accept="image/*"><br><br><div class="row"><button onclick="uploadImage()">Detect Uploaded Image</button><button class="alt" onclick="loadHistory()">Refresh History</button><a class="btn" href="/export_csv">CSV Export</a><a class="btn" href="/chart.png" target="_blank">Matplotlib Chart</a></div><p class="muted small">Tip: use a clear traffic light image with visible red/yellow/green lamp.</p><img id="inputPreview" class="preview" alt="preview"></div>
<div class="card"><h2>2) Webcam Capture</h2><video id="video" autoplay playsinline></video><canvas id="capture" style="display:none"></canvas><br><br><div class="row"><button class="green" onclick="startCamera()">Start Camera</button><button onclick="captureDetect()">Capture & Detect</button><button class="red" onclick="stopCamera()">Stop</button></div><p id="camStatus" class="muted small">Camera is optional. Browser may ask permission.</p></div></div>
<div class="grid" style="margin-top:18px"><div class="card"><h2>Detection Result</h2><div id="result" class="result">--</div><div id="note" class="muted">Upload or capture an image.</div><div id="meta" style="margin:12px 0"></div><div class="bars"><div>Red <span id="redText"></span><div class="bar"><span id="redBar" class="r"></span></div></div><div>Yellow <span id="yellowText"></span><div class="bar"><span id="yellowBar" class="y"></span></div></div><div>Green <span id="greenText"></span><div class="bar"><span id="greenBar" class="g"></span></div></div></div></div><div class="card"><h2>Annotated Output</h2><img id="outputImage" class="preview" alt="output"></div></div>
<div class="card" style="margin-top:18px"><h2>Detection History</h2><canvas id="miniChart" height="100"></canvas><div class="tablewrap"><table><thead><tr><th>ID</th><th>Time</th><th>Color</th><th>Confidence</th><th>Red</th><th>Yellow</th><th>Green</th></tr></thead><tbody id="historyBody"></tbody></table></div></div></div><div class="footer">Made for VS Code easy project run. Database: <code>detections.db</code></div>
<script>
let stream=null;const file=document.getElementById('file'),inputPreview=document.getElementById('inputPreview');file.addEventListener('change',()=>{const f=file.files[0]; if(f) inputPreview.src=URL.createObjectURL(f);});
async function uploadImage(){const f=file.files[0]; if(!f){alert('Please select image first');return;} const fd=new FormData(); fd.append('image',f); await sendDetect(fd);}
async function sendDetect(fd){setText('result','Detecting...'); const res=await fetch('/detect',{method:'POST',body:fd}); const data=await res.json(); if(!data.ok){setText('result','ERROR');setText('note',data.error||'Detection failed');return;} showResult(data); loadHistory();}
function showResult(d){setText('result',d.result_color); setText('note',d.note); document.getElementById('outputImage').src=d.annotated_image; setText('meta',`Confidence: ${d.confidence}% | Processing: ${d.processing_ms} ms`); const a=d.areas,total=Math.max(1,a.RED+a.YELLOW+a.GREEN); setBar('red',a.RED,total); setBar('yellow',a.YELLOW,total); setBar('green',a.GREEN,total);}
function setText(id,t){document.getElementById(id).innerHTML=t;} function setBar(name,val,total){document.getElementById(name+'Bar').style.width=Math.round(val/total*100)+'%';document.getElementById(name+'Text').innerText='('+val+')';}
async function startCamera(){try{stream=await navigator.mediaDevices.getUserMedia({video:true});document.getElementById('video').srcObject=stream;setText('camStatus','Camera started');}catch(e){setText('camStatus','Camera error: '+e.message);}}
function stopCamera(){if(stream){stream.getTracks().forEach(t=>t.stop());stream=null;}setText('camStatus','Camera stopped');}
async function captureDetect(){if(!stream){alert('Start camera first');return;} const v=document.getElementById('video'),c=document.getElementById('capture'); c.width=v.videoWidth;c.height=v.videoHeight;c.getContext('2d').drawImage(v,0,0); const fd=new FormData(); fd.append('image_data',c.toDataURL('image/jpeg',0.9)); await sendDetect(fd);}
async function loadHistory(){const res=await fetch('/history');const rows=await res.json();const body=document.getElementById('historyBody');body.innerHTML=''; rows.forEach(r=>{body.innerHTML+=`<tr><td>${r.id}</td><td>${r.created_at}</td><td>${r.result_color}</td><td>${r.confidence}%</td><td>${r.red_area}</td><td>${r.yellow_area}</td><td>${r.green_area}</td></tr>`});drawMiniChart(rows.reverse());}
function drawMiniChart(rows){const c=document.getElementById('miniChart'),ctx=c.getContext('2d'),w=c.width=c.clientWidth,h=c.height=110;ctx.clearRect(0,0,w,h);let counts={RED:0,YELLOW:0,GREEN:0,UNKNOWN:0};rows.forEach(r=>counts[r.result_color]=(counts[r.result_color]||0)+1);let labels=Object.keys(counts),max=Math.max(1,...Object.values(counts)),x=20;labels.forEach(l=>{let bh=(counts[l]/max)*(h-35);ctx.fillStyle=l==='RED'?'#ef4444':l==='YELLOW'?'#facc15':l==='GREEN'?'#22c55e':'#64748b';ctx.fillRect(x,h-bh-20,55,bh);ctx.fillStyle='#dbeafe';ctx.fillText(l,x,h-6);ctx.fillText(counts[l],x+18,h-bh-26);x+=85;});}
loadHistory();
</script></body></html>
"""


@app.route("/")
def index() -> Response:
    return Response(HTML_PAGE, mimetype="text/html")


@app.route("/detect", methods=["POST"])
def detect_route() -> Response:
    try:
        img = read_image_from_request()
        result = detect_signal_color(img)
        insert_detection(result)
        result["ok"] = True
        return jsonify(result)
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@app.route("/history")
def history_route() -> Response:
    limit = int(request.args.get("limit", 50))
    return jsonify(get_history(limit))


@app.route("/export_csv")
def export_csv() -> Response:
    rows = get_history(5000)
    out = io.StringIO()
    if pd is not None:
        pd.DataFrame(rows).to_csv(out, index=False)
    else:
        writer = csv.DictWriter(out, fieldnames=["id", "created_at", "result_color", "confidence", "red_area", "yellow_area", "green_area", "total_area", "note"])
        writer.writeheader(); writer.writerows(rows)
    mem = io.BytesIO(out.getvalue().encode("utf-8")); mem.seek(0)
    return send_file(mem, mimetype="text/csv", as_attachment=True, download_name="traffic_signal_history.csv")


@app.route("/chart.png")
def chart_png() -> Response:
    rows = get_history(500)
    counts = {"RED": 0, "YELLOW": 0, "GREEN": 0, "UNKNOWN": 0}
    for r in rows:
        counts[r.get("result_color", "UNKNOWN")] = counts.get(r.get("result_color", "UNKNOWN"), 0) + 1
    try:
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib.figure import Figure
        fig = Figure(figsize=(6, 3.6))
        ax = fig.subplots()
        ax.bar(list(counts.keys()), list(counts.values()))
        ax.set_title("Traffic Signal Detection Count")
        ax.set_xlabel("Color")
        ax.set_ylabel("Count")
        fig.tight_layout()
        mem = io.BytesIO()
        fig.savefig(mem, format="png")
        mem.seek(0)
        return send_file(mem, mimetype="image/png")
    except Exception as exc:
        msg = "Matplotlib is not working on this Python. App is still OK. Error: " + str(exc)
        return Response(msg, mimetype="text/plain", status=200)


@app.route("/health")
def health() -> Response:
    return jsonify({"app": APP_TITLE, "status": "running", "db": DB_PATH})


def run_tkinter_gui() -> None:
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox
        from PIL import Image, ImageTk
    except Exception as exc:
        print("Tkinter GUI needs pillow: pip install pillow")
        print(exc)
        return
    root = tk.Tk(); root.title(APP_TITLE + " - Tkinter GUI"); root.geometry("900x650")
    lbl = tk.Label(root, text="Select traffic signal image", font=("Arial", 16, "bold")); lbl.pack(pady=10)
    panel = tk.Label(root); panel.pack(expand=True)
    result_lbl = tk.Label(root, text="Result: --", font=("Arial", 18, "bold")); result_lbl.pack(pady=8)

    def choose() -> None:
        path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")])
        if not path: return
        img = cv2.imread(path)
        if img is None:
            messagebox.showerror("Error", "Could not read image"); return
        res = detect_signal_color(img); insert_detection(res)
        result_lbl.config(text=f"Result: {res['result_color']} | Confidence: {res['confidence']}%")
        raw = base64.b64decode(res["annotated_image"].split(",", 1)[1])
        im = Image.open(io.BytesIO(raw)); im.thumbnail((850, 450))
        photo = ImageTk.PhotoImage(im); panel.configure(image=photo); panel.image = photo

    tk.Button(root, text="Choose Image & Detect", command=choose, bg="#38bdf8", font=("Arial", 13, "bold")).pack(pady=10)
    root.mainloop()


def main() -> None:
    init_db()
    if "--gui" in sys.argv:
        run_tkinter_gui()
    else:
        print("\nTraffic Signal Color Detection running...")
        print("Open: http://127.0.0.1:5000")
        print("Stop: CTRL + C\n")
        app.run(host="127.0.0.1", port=5000, debug=True)


if __name__ == "__main__":
    main()
