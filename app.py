"""
EmotionAI — Single File Web Application
Sirf is ek file ko run karo: python app.py
Sab kuch automatically ban jaayega!
"""

# ─── Step 1: Dependencies check & auto-install ────────────────────────────────
import subprocess, sys

def install(pkg):
    subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "-q"])

try:
    import flask
except ImportError:
    print("Installing flask..."); install("flask")

try:
    import flask_socketio
except ImportError:
    print("Installing flask-socketio..."); install("flask-socketio")

try:
    import cv2
except ImportError:
    print("Installing opencv-python..."); install("opencv-python")

try:
    import sklearn
except ImportError:
    print("Installing scikit-learn..."); install("scikit-learn")

# ─── Step 2: Create templates folder and index.html ──────────────────────────
import os, json, base64, threading, traceback
import numpy as np

os.makedirs("templates", exist_ok=True)
os.makedirs("outputs",   exist_ok=True)

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>EmotionAI — Facial Emotion Recognition</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;700&display=swap" rel="stylesheet">
<script src="https://cdnjs.cloudflare.com/ajax/libs/socket.io/4.7.2/socket.io.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<style>
:root {
  --bg:#f1f5f9; --surface:#ffffff; --card:#ffffff; --border:#e2e8f0;
  --accent:#0ea5e9; --accent2:#7c3aed; --text:#1e293b; --muted:#64748b;
  --shadow: 0 1px 4px rgba(0,0,0,.08), 0 4px 16px rgba(0,0,0,.06);
}
* { margin:0; padding:0; box-sizing:border-box; }
body { background:var(--bg); color:var(--text); font-family:'DM Sans',sans-serif; min-height:100vh; overflow-x:hidden; }
body::before { content:''; position:fixed; inset:0; background: radial-gradient(ellipse 80% 50% at 20% 10%, rgba(14,165,233,.06) 0%, transparent 60%), radial-gradient(ellipse 60% 40% at 80% 80%, rgba(124,58,237,.05) 0%, transparent 60%); pointer-events:none; z-index:0; }
body::after { content:''; position:fixed; inset:0; background-image: linear-gradient(rgba(14,165,233,.04) 1px, transparent 1px), linear-gradient(90deg, rgba(14,165,233,.04) 1px, transparent 1px); background-size:40px 40px; pointer-events:none; z-index:0; }
.container { max-width:1280px; margin:0 auto; padding:0 24px; position:relative; z-index:1; }
header { border-bottom:1px solid var(--border); padding:20px 0; position:sticky; top:0; z-index:100; background:rgba(255,255,255,.92); backdrop-filter:blur(16px); box-shadow:0 1px 8px rgba(0,0,0,.06); }
.header-inner { display:flex; align-items:center; justify-content:space-between; }
.logo { font-family:'Space Mono',monospace; font-size:1.15rem; color:var(--accent); display:flex; align-items:center; gap:10px; }
.logo-dot { width:8px; height:8px; border-radius:50%; background:var(--accent); box-shadow:0 0 10px rgba(14,165,233,.6); animation:pulse 2s infinite; }
@keyframes pulse { 0%,100%{opacity:1} 50%{opacity:.4} }
.status-pill { font-family:'Space Mono',monospace; font-size:.7rem; padding:5px 12px; border-radius:999px; border:1px solid; display:flex; align-items:center; gap:6px; }
.status-pill.ready { border-color:#16a34a55; color:#16a34a; background:rgba(22,163,74,.08); }
.status-pill.warn  { border-color:#d9770655; color:#d97706; background:rgba(217,119,6,.08); }
.nav-tabs { display:flex; gap:4px; background:var(--surface); border:1px solid var(--border); border-radius:12px; padding:4px; margin:28px 0; box-shadow:var(--shadow); }
.tab-btn { flex:1; padding:10px 20px; background:transparent; border:none; cursor:pointer; color:var(--muted); font-family:'DM Sans',sans-serif; font-size:.88rem; font-weight:500; border-radius:8px; transition:.2s; }
.tab-btn:hover { color:var(--text); background:rgba(14,165,233,.07); }
.tab-btn.active { background:linear-gradient(135deg,rgba(14,165,233,.12),rgba(124,58,237,.08)); color:var(--accent); box-shadow:inset 0 0 0 1px rgba(14,165,233,.3); font-weight:600; }
.card { background:var(--card); border:1px solid var(--border); border-radius:16px; padding:24px; box-shadow:var(--shadow); }
.card-title { font-family:'Space Mono',monospace; font-size:.75rem; color:var(--muted); text-transform:uppercase; letter-spacing:.12em; margin-bottom:16px; }
.grid-2 { display:grid; grid-template-columns:1fr 1fr; gap:16px; }
.grid-3 { display:grid; grid-template-columns:repeat(3,1fr); gap:16px; }
.grid-7 { display:grid; grid-template-columns:repeat(7,1fr); gap:10px; }
.stat { background:linear-gradient(135deg,#f8fafc,#f1f5f9); border:1px solid var(--border); border-radius:12px; padding:20px; display:flex; flex-direction:column; gap:6px; box-shadow:var(--shadow); }
.stat-val { font-family:'Space Mono',monospace; font-size:2rem; font-weight:700; color:var(--accent); line-height:1; }
.stat-lbl { font-size:.8rem; color:var(--muted); }
.upload-zone { border:2px dashed #cbd5e1; border-radius:16px; padding:48px 24px; text-align:center; cursor:pointer; transition:.25s; position:relative; background:#fafbfc; }
.upload-zone:hover { border-color:var(--accent); background:rgba(14,165,233,.03); }
.upload-zone.dragover { border-color:var(--accent); background:rgba(14,165,233,.06); }
.upload-zone input { position:absolute; inset:0; opacity:0; cursor:pointer; width:100%; height:100%; }
.upload-icon { font-size:3rem; margin-bottom:12px; opacity:.7; }
.upload-text { color:var(--muted); font-size:.9rem; }
.upload-text span { color:var(--accent); font-weight:500; }
.btn { padding:10px 24px; border-radius:10px; border:none; cursor:pointer; font-family:'DM Sans',sans-serif; font-size:.9rem; font-weight:600; transition:.2s; display:inline-flex; align-items:center; gap:8px; }
.btn-primary { background:linear-gradient(135deg,var(--accent),#0284c7); color:#fff; box-shadow:0 2px 8px rgba(14,165,233,.35); }
.btn-primary:hover { transform:translateY(-1px); box-shadow:0 6px 20px rgba(14,165,233,.4); }
.btn-secondary { background:#fff; color:var(--text); border:1px solid var(--border); box-shadow:0 1px 3px rgba(0,0,0,.06); }
.btn-secondary:hover { border-color:#94a3b8; background:#f8fafc; }
.btn:disabled { opacity:.4; cursor:not-allowed; transform:none !important; box-shadow:none; }
.input-group { display:flex; flex-direction:column; gap:6px; }
.input-group label { font-size:.78rem; color:var(--muted); font-family:'Space Mono',monospace; }
input[type=number], input[type=text], select { background:#fff; border:1px solid #cbd5e1; border-radius:8px; padding:9px 14px; color:var(--text); font-family:'DM Sans',sans-serif; font-size:.88rem; outline:none; transition:.2s; }
input[type=number]:focus, input[type=text]:focus { border-color:var(--accent); box-shadow:0 0 0 3px rgba(14,165,233,.12); }
.toggle-row { display:flex; align-items:center; gap:8px; }
.toggle { width:40px; height:22px; border-radius:999px; border:1px solid #cbd5e1; background:#e2e8f0; cursor:pointer; position:relative; transition:.2s; }
.toggle.on { background:var(--accent); border-color:var(--accent); }
.toggle::after { content:''; position:absolute; left:2px; top:2px; width:16px; height:16px; border-radius:50%; background:#fff; transition:.2s; box-shadow:0 1px 4px rgba(0,0,0,.25); }
.toggle.on::after { left:20px; }
.progress-bar-wrap { background:#e2e8f0; border-radius:999px; height:8px; overflow:hidden; }
.progress-bar-fill { height:100%; border-radius:999px; background:linear-gradient(90deg,var(--accent),var(--accent2)); transition:width .4s; box-shadow:0 0 6px rgba(14,165,233,.4); }
.epoch-grid { display:grid; grid-template-columns:repeat(4,1fr); gap:10px; margin-top:16px; }
.epoch-stat { background:#f8fafc; border:1px solid var(--border); border-radius:10px; padding:12px; text-align:center; }
.epoch-stat .val { font-family:'Space Mono',monospace; font-size:1.1rem; color:var(--accent); font-weight:700; }
.epoch-stat .lbl { font-size:.72rem; color:var(--muted); margin-top:4px; }
.log-box { background:#f8fafc; border:1px solid var(--border); border-radius:10px; padding:14px; height:180px; overflow-y:auto; font-family:'Space Mono',monospace; font-size:.75rem; color:#0369a1; line-height:1.7; }
.log-box::-webkit-scrollbar { width:4px; }
.log-box::-webkit-scrollbar-thumb { background:#cbd5e1; border-radius:2px; }
.result-card { background:#fafbff; border:1px solid var(--border); border-radius:16px; padding:24px; display:flex; gap:24px; align-items:flex-start; box-shadow:var(--shadow); }
.result-emoji { font-size:4rem; line-height:1; }
.result-info { flex:1; }
.result-emotion { font-size:1.8rem; font-weight:700; margin-bottom:4px; }
.result-conf { font-family:'Space Mono',monospace; font-size:.9rem; color:var(--muted); }
.prob-bars { margin-top:16px; display:flex; flex-direction:column; gap:8px; }
.prob-row { display:flex; align-items:center; gap:10px; }
.prob-label { width:70px; font-size:.78rem; color:var(--muted); text-align:right; }
.prob-track { flex:1; height:8px; background:#e2e8f0; border-radius:4px; overflow:hidden; }
.prob-fill { height:100%; border-radius:4px; transition:width .6s cubic-bezier(.4,0,.2,1); }
.prob-pct { width:40px; font-family:'Space Mono',monospace; font-size:.72rem; color:var(--muted); }
.cm-wrap { overflow-x:auto; }
.cm-table { border-collapse:collapse; font-size:.7rem; width:100%; }
.cm-table th, .cm-table td { padding:6px 8px; text-align:center; }
.cm-table th { color:var(--muted); font-family:'Space Mono',monospace; font-size:.65rem; }
.class-bar-row { display:flex; align-items:center; gap:12px; margin-bottom:10px; }
.class-bar-label { width:65px; font-size:.8rem; color:var(--muted); text-align:right; }
.class-bar-track { flex:1; height:22px; background:#f1f5f9; border-radius:4px; overflow:hidden; border:1px solid var(--border); }
.class-bar-fill { height:100%; border-radius:4px; display:flex; align-items:center; justify-content:flex-end; padding-right:8px; font-family:'Space Mono',monospace; font-size:.7rem; color:#fff; font-weight:700; transition:width .8s cubic-bezier(.4,0,.2,1); }
.preview-wrap { border-radius:12px; overflow:hidden; border:1px solid var(--border); background:#f8fafc; display:flex; align-items:center; justify-content:center; min-height:200px; }
.preview-wrap img { width:100%; display:block; border-radius:12px; }
.spinner { width:20px; height:20px; border-radius:50%; border:2px solid #e2e8f0; border-top-color:var(--accent); animation:spin .7s linear infinite; }
@keyframes spin { to { transform:rotate(360deg); } }
.alert { border-radius:10px; padding:12px 16px; font-size:.85rem; margin-bottom:16px; display:flex; gap:10px; align-items:center; }
.alert-warn { background:rgba(217,119,6,.08); border:1px solid rgba(217,119,6,.25); color:#b45309; }
.alert-err  { background:rgba(220,38,38,.08); border:1px solid rgba(220,38,38,.25); color:#dc2626; }
.alert-ok   { background:rgba(22,163,74,.08); border:1px solid rgba(22,163,74,.25); color:#16a34a; }
.section { margin-bottom:24px; }
.tab-panel { display:none; }
.tab-panel.active { display:block; }
.chart-wrap { position:relative; height:300px; }
#webcam-stream { border-radius:12px; width:100%; display:block; border:1px solid var(--border); }
.webcam-controls { display:flex; gap:10px; margin-top:12px; flex-wrap:wrap; }
.fade-in { animation:fadeIn .4s ease; }
@keyframes fadeIn { from{opacity:0;transform:translateY(8px)} to{opacity:1;transform:none} }
@media(max-width:768px) { .grid-2,.grid-3,.grid-7 { grid-template-columns:1fr; } .epoch-grid { grid-template-columns:1fr 1fr; } .result-card { flex-direction:column; } .nav-tabs { flex-wrap:wrap; } }
</style>
</head>
<body>

<header>
<div class="container">
<div class="header-inner">
  <div class="logo">
    <div class="logo-dot"></div>
    EmotionAI
  </div>
  <div style="display:flex;gap:10px;align-items:center;">
    <span class="status-pill {{ 'ready' if model_exists else 'warn' }}" id="model-status-pill">
      <span>●</span>
      {{ 'Model Ready' if model_exists else 'No Model — Train First' }}
    </span>
    {% if not dataset_exists %}
    <span class="status-pill warn">⚠ Dataset Missing</span>
    {% endif %}
  </div>
</div>
</div>
</header>

<div class="container">
<div class="nav-tabs">
  <button class="tab-btn active" onclick="switchTab('predict',this)">🔍 Predict</button>
  <button class="tab-btn" onclick="switchTab('train',this)">🧠 Train</button>
  <button class="tab-btn" onclick="switchTab('evaluate',this)">📊 Evaluate</button>
  <button class="tab-btn" onclick="switchTab('webcam',this)">📷 Webcam</button>
</div>

<!-- ══════════════════ PREDICT ══════════════════ -->
<div id="tab-predict" class="tab-panel active fade-in">
  {% if not model_exists %}
  <div class="alert alert-warn">⚠️ Koi trained model nahi mila. Pehle <b>Train</b> tab mein jao aur model train karo.</div>
  {% endif %}
  <div class="grid-2" style="align-items:start;">
    <div>
      <div class="card">
        <div class="card-title">Image Upload Karo</div>
        <div class="upload-zone" id="drop-zone">
          <input type="file" id="file-input" accept="image/*">
          <div class="upload-icon">🖼️</div>
          <div class="upload-text">Image drop karo ya <span>click karke browse karo</span></div>
          <div style="font-size:.75rem;color:var(--muted);margin-top:8px;">JPG, PNG, WEBP supported</div>
        </div>
        <div class="preview-wrap" id="preview-wrap" style="display:none;margin-top:16px;">
          <img id="preview-img" src="" alt="Preview">
        </div>
        <button class="btn btn-primary" id="predict-btn" style="width:100%;margin-top:16px;justify-content:center;"
                onclick="runPredict()" {{ 'disabled' if not model_exists }}>
          <span id="predict-btn-icon">🔍</span> Emotion Detect Karo
        </button>
      </div>
    </div>
    <div id="result-section" style="display:none;">
      <div class="card">
        <div class="card-title">Detection Result</div>
        <div id="results-container"></div>
      </div>
    </div>
    {% if not model_exists %}
    <div class="card" style="display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;padding:40px;">
      <div style="font-size:3rem;margin-bottom:12px;">🤖</div>
      <div style="color:var(--muted);font-size:.9rem;">Pehle model train karo, phir yahan prediction dikhegi.</div>
    </div>
    {% endif %}
  </div>
  <div class="section" style="margin-top:24px;">
    <div class="card">
      <div class="card-title">Detectable Emotions (7)</div>
      <div class="grid-7">
        {% set colors = {'Angry':'#ef4444','Disgust':'#22c55e','Fear':'#a855f7','Happy':'#fbbf24','Neutral':'#94a3b8','Sad':'#3b82f6','Surprise':'#f97316'} %}
        {% set emojis = {'Angry':'😠','Disgust':'🤢','Fear':'😨','Happy':'😊','Neutral':'😐','Sad':'😢','Surprise':'😲'} %}
        {% for e in ['Angry','Disgust','Fear','Happy','Neutral','Sad','Surprise'] %}
        <div style="text-align:center;padding:16px 8px;background:var(--surface);border:1px solid var(--border);border-radius:12px;">
          <div style="font-size:2rem;">{{ emojis[e] }}</div>
          <div style="font-size:.78rem;color:{{ colors[e] }};font-weight:600;margin-top:6px;">{{ e }}</div>
        </div>
        {% endfor %}
      </div>
    </div>
  </div>
</div>

<!-- ══════════════════ TRAIN ══════════════════ -->
<div id="tab-train" class="tab-panel fade-in">
  <div class="grid-2" style="align-items:start;">
    <div class="card">
      <div class="card-title">Training Configuration</div>
      {% if not dataset_exists %}
      <div class="alert alert-warn">
        ⚠️ FER-2013 dataset nahi mila <code>fer2013/</code> folder mein.<br>
        <a href="https://www.kaggle.com/datasets/msambare/fer2013" target="_blank" style="color:var(--accent)">Kaggle se download karo</a>
        aur extract karo taaki <code>fer2013/train/</code> exist kare.
      </div>
      {% endif %}
      <div style="display:flex;flex-direction:column;gap:16px;">
        <div class="input-group">
          <label>DATASET PATH</label>
          <input type="text" id="cfg-dataset" value="fer2013" placeholder="fer2013">
        </div>
        <div class="grid-2">
          <div class="input-group">
            <label>EPOCHS</label>
            <input type="number" id="cfg-epochs" value="30" min="1" max="200">
          </div>
          <div class="input-group">
            <label>BATCH SIZE</label>
            <input type="number" id="cfg-batch" value="64" min="8" max="256">
          </div>
        </div>
        <div style="display:flex;gap:24px;flex-wrap:wrap;">
          <div class="toggle-row">
            <div class="toggle" id="tog-lite" onclick="this.classList.toggle('on')"></div>
            <span style="font-size:.85rem;">Lite model (fast)</span>
          </div>
          <div class="toggle-row">
            <div class="toggle" id="tog-augment" onclick="this.classList.toggle('on')"></div>
            <span style="font-size:.85rem;">Augmentation band karo</span>
          </div>
        </div>
        <button class="btn btn-primary" id="start-train-btn" onclick="startTraining()" style="justify-content:center;">
          🚀 Training Shuru Karo
        </button>
        <div style="font-size:.75rem;color:var(--muted);text-align:center;">Full CNN · 70 epochs CPU pe 30-90 min lagta hai</div>
      </div>
    </div>
    <div class="card">
      <div class="card-title">Training Progress</div>
      <div id="train-idle" style="color:var(--muted);font-size:.9rem;padding:20px 0;text-align:center;">
        Configure karo aur training start karo — yahan live progress dikhegi.
      </div>
      <div id="train-progress-ui" style="display:none;">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
          <span style="font-family:'Space Mono',monospace;font-size:.8rem;color:var(--muted);">
            Epoch <span id="ep-current">0</span> / <span id="ep-total">0</span>
          </span>
          <span id="train-spin" class="spinner"></span>
        </div>
        <div class="progress-bar-wrap">
          <div class="progress-bar-fill" id="train-prog-bar" style="width:0%"></div>
        </div>
        <div class="epoch-grid">
          <div class="epoch-stat"><div class="val" id="ep-acc">—</div><div class="lbl">Train Acc</div></div>
          <div class="epoch-stat"><div class="val" id="ep-vacc">—</div><div class="lbl">Val Acc</div></div>
          <div class="epoch-stat"><div class="val" id="ep-loss">—</div><div class="lbl">Train Loss</div></div>
          <div class="epoch-stat"><div class="val" id="ep-vloss">—</div><div class="lbl">Val Loss</div></div>
        </div>
        <div class="log-box" id="train-log" style="margin-top:16px;"></div>
      </div>
      <div id="train-done-ui" style="display:none;text-align:center;padding:20px 0;">
        <div style="font-size:3rem;">✅</div>
        <div style="font-weight:700;margin-top:8px;" id="train-done-msg"></div>
      </div>
    </div>
  </div>
  <div class="card" style="margin-top:16px;" id="live-chart-card" style="display:none;">
    <div class="card-title">Live Training Curves</div>
    <div class="grid-2">
      <div class="chart-wrap"><canvas id="acc-chart"></canvas></div>
      <div class="chart-wrap"><canvas id="loss-chart"></canvas></div>
    </div>
  </div>
</div>

<!-- ══════════════════ EVALUATE ══════════════════ -->
<div id="tab-evaluate" class="tab-panel fade-in">
  <div class="section">
    <div class="card">
      <div class="card-title">Evaluation Run Karo</div>
      <div style="display:flex;gap:12px;align-items:flex-end;flex-wrap:wrap;">
        <div class="input-group">
          <label>DATASET PATH</label>
          <input type="text" id="eval-dataset" value="fer2013" style="width:200px;">
        </div>
        <button class="btn btn-primary" id="eval-btn" onclick="runEval()" {{ 'disabled' if not model_exists }}>
          📊 Evaluation Shuru Karo
        </button>
        <div id="eval-spinner" style="display:none;" class="spinner"></div>
      </div>
      <div id="eval-log-box" class="log-box" style="margin-top:16px;display:none;"></div>
    </div>
  </div>
  {% if eval_data %}
  <div class="section fade-in">
    <div class="grid-3">
      <div class="stat"><div class="stat-val">{{ "%.1f"|format(eval_data.test_accuracy) }}%</div><div class="stat-lbl">Test Accuracy</div></div>
      <div class="stat"><div class="stat-val" style="color:#a855f7;">{{ "%.4f"|format(eval_data.macro_f1) }}</div><div class="stat-lbl">Macro F1</div></div>
      <div class="stat"><div class="stat-val" style="color:#22c55e;">{{ "%.4f"|format(eval_data.test_loss) }}</div><div class="stat-lbl">Test Loss</div></div>
    </div>
  </div>
  {% endif %}
  <div id="eval-dynamic-results"></div>
</div>

<!-- ══════════════════ WEBCAM ══════════════════ -->
<div id="tab-webcam" class="tab-panel fade-in">
  <div class="grid-2" style="align-items:start;">
    <div class="card">
      <div class="card-title">Live Webcam</div>
      {% if not model_exists %}
      <div class="alert alert-warn">Pehle model train karo.</div>
      {% endif %}
      <video id="webcam-stream" autoplay playsinline muted></video>
      <canvas id="webcam-canvas" style="display:none;"></canvas>
      <div class="webcam-controls">
        <button class="btn btn-primary" id="webcam-start-btn" onclick="startWebcam()" {{ 'disabled' if not model_exists }}>📷 Camera Shuru Karo</button>
        <button class="btn btn-secondary" id="webcam-stop-btn" onclick="stopWebcam()" disabled>⏹ Band Karo</button>
        <button class="btn btn-secondary" id="webcam-snap-btn" onclick="snapFrame()" disabled>📸 Snap & Detect</button>
      </div>
    </div>
    <div class="card">
      <div class="card-title">Live Detection Result</div>
      <div id="webcam-result" style="color:var(--muted);text-align:center;padding:40px 0;">
        Camera start karo aur "Snap & Detect" dabao
      </div>
    </div>
  </div>
</div>
</div>

<script>
const socket = io();
let accChart = null, lossChart = null;

// Tab switching
function switchTab(name, btn) {
  document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
  document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
  document.getElementById("tab-" + name).classList.add("active");
  btn.classList.add("active");
}

// Socket events
socket.on("train_progress", d => {
  document.getElementById("ep-current").textContent = d.epoch;
  document.getElementById("ep-total").textContent   = d.total;
  document.getElementById("ep-acc").textContent     = d.accuracy + "%";
  document.getElementById("ep-vacc").textContent    = d.val_accuracy + "%";
  document.getElementById("ep-loss").textContent    = d.loss;
  document.getElementById("ep-vloss").textContent   = d.val_loss;
  document.getElementById("train-prog-bar").style.width = (d.epoch/d.total*100).toFixed(1)+"%";
  updateCharts(d);
});
socket.on("train_log",  d => appendLog("train-log", d.msg));
socket.on("eval_log",   d => appendLog("eval-log-box", d.msg));
socket.on("train_done", d => {
  document.getElementById("train-spin").style.display = "none";
  document.getElementById("train-progress-ui").style.display = "none";
  document.getElementById("train-done-ui").style.display = "block";
  document.getElementById("train-done-msg").textContent = d.msg;
  document.getElementById("start-train-btn").disabled = false;
  document.getElementById("model-status-pill").className = "status-pill ready";
  document.getElementById("model-status-pill").innerHTML = "<span>●</span> Model Ready";
  document.querySelector(".logo-dot").style.background = "#16a34a";
  document.getElementById("predict-btn").disabled = false;
  document.getElementById("eval-btn").disabled = false;
  document.getElementById("webcam-start-btn").disabled = false;
});
socket.on("train_error", d => {
  appendLog("train-log", "❌ " + d.msg);
  document.getElementById("train-spin").style.display = "none";
  document.getElementById("start-train-btn").disabled = false;
});
socket.on("eval_done",  d => renderEvalResults(d));
socket.on("eval_error", d => {
  appendLog("eval-log-box", "❌ " + d.msg);
  document.getElementById("eval-spinner").style.display = "none";
  document.getElementById("eval-btn").disabled = false;
});

// Upload & Predict
const fileInput = document.getElementById("file-input");
let selectedFile = null;
const dropZone = document.getElementById("drop-zone");
fileInput.addEventListener("change", e => handleFile(e.target.files[0]));
dropZone.addEventListener("dragover",  e => { e.preventDefault(); dropZone.classList.add("dragover"); });
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
dropZone.addEventListener("drop", e => { e.preventDefault(); dropZone.classList.remove("dragover"); handleFile(e.dataTransfer.files[0]); });

function handleFile(file) {
  if (!file) return;
  selectedFile = file;
  document.getElementById("preview-img").src = URL.createObjectURL(file);
  document.getElementById("preview-wrap").style.display = "block";
  document.getElementById("result-section").style.display = "none";
}

async function runPredict() {
  if (!selectedFile) { alert("Pehle ek image select karo!"); return; }
  const btn = document.getElementById("predict-btn");
  btn.disabled = true;
  document.getElementById("predict-btn-icon").textContent = "⏳";
  const fd = new FormData();
  fd.append("image", selectedFile);
  try {
    const res  = await fetch("/predict", { method:"POST", body:fd });
    const data = await res.json();
    if (data.error) throw new Error(data.error);
    renderPrediction(data);
  } catch(e) { alert("Error: " + e.message); }
  finally { btn.disabled = false; document.getElementById("predict-btn-icon").textContent = "🔍"; }
}

const COLORS = {Angry:"#ef4444",Disgust:"#22c55e",Fear:"#a855f7",Happy:"#fbbf24",Neutral:"#94a3b8",Sad:"#3b82f6",Surprise:"#f97316"};
const EMOJIS = {Angry:"😠",Disgust:"🤢",Fear:"😨",Happy:"😊",Neutral:"😐",Sad:"😢",Surprise:"😲"};

function renderPrediction(data) {
  const sec = document.getElementById("result-section");
  const con = document.getElementById("results-container");
  sec.style.display = "block";
  let html = data.annotated_image ? `<img src="data:image/jpeg;base64,${data.annotated_image}" style="width:100%;border-radius:10px;margin-bottom:16px;">` : "";
  data.results.forEach(r => {
    const color = COLORS[r.emotion];
    const probBars = Object.entries(r.all_probs).sort((a,b)=>b[1]-a[1]).map(([e,p])=>`
      <div class="prob-row">
        <div class="prob-label">${e}</div>
        <div class="prob-track"><div class="prob-fill" style="width:${(p*100).toFixed(1)}%;background:${COLORS[e]};"></div></div>
        <div class="prob-pct">${(p*100).toFixed(1)}%</div>
      </div>`).join("");
    html += `<div class="result-card fade-in" style="border-color:${color}33;margin-bottom:12px;">
      <div class="result-emoji">${EMOJIS[r.emotion]}</div>
      <div class="result-info">
        <div class="result-emotion" style="color:${color};">${r.emotion}</div>
        <div class="result-conf">${(r.confidence*100).toFixed(1)}% confidence
          ${r.face_detected ? '<span style="color:#22c55e;margin-left:8px;">✓ Face mila</span>' : '<span style="color:#f59e0b;margin-left:8px;">⚠ Face nahi mila, poori image use ki</span>'}
        </div>
        <div class="prob-bars">${probBars}</div>
      </div>
    </div>`;
  });
  con.innerHTML = html;
  sec.scrollIntoView({ behavior:"smooth", block:"nearest" });
}

// Training
async function startTraining() {
  const btn = document.getElementById("start-train-btn");
  btn.disabled = true;
  const payload = {
    epochs:     parseInt(document.getElementById("cfg-epochs").value),
    batch_size: parseInt(document.getElementById("cfg-batch").value),
    dataset:    document.getElementById("cfg-dataset").value,
    lite:       document.getElementById("tog-lite").classList.contains("on"),
    no_augment: document.getElementById("tog-augment").classList.contains("on"),
  };
  document.getElementById("train-log").innerHTML = "";
  document.getElementById("train-idle").style.display = "none";
  document.getElementById("train-done-ui").style.display = "none";
  document.getElementById("train-progress-ui").style.display = "block";
  document.getElementById("train-spin").style.display = "block";
  document.getElementById("ep-total").textContent = payload.epochs;
  document.getElementById("live-chart-card").style.display = "block";
  initCharts();
  const res  = await fetch("/train", { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload) });
  const data = await res.json();
  if (data.error) { alert(data.error); btn.disabled = false; document.getElementById("train-spin").style.display = "none"; }
}

function appendLog(boxId, msg) {
  const box = document.getElementById(boxId);
  if (!box) return;
  box.style.display = "block";
  box.innerHTML += msg + "\n";
  box.scrollTop = box.scrollHeight;
}

// Charts
function chartDefaults(l1, l2, c1, c2) {
  return { type:"line", data:{ labels:[], datasets:[
    {label:l1,data:[],borderColor:c1,backgroundColor:c1+"22",tension:.35,pointRadius:3},
    {label:l2,data:[],borderColor:c2,backgroundColor:c2+"22",tension:.35,borderDash:[5,3],pointRadius:3},
  ]}, options:{ responsive:true, maintainAspectRatio:false,
    plugins:{ legend:{ labels:{ color:"#475569",font:{family:"DM Sans"} } } },
    scales:{ x:{ grid:{color:"#e2e8f0"}, ticks:{color:"#64748b"} }, y:{ grid:{color:"#e2e8f0"}, ticks:{color:"#64748b"} } },
  }};
}
function initCharts() {
  if (accChart)  { accChart.destroy();  accChart  = null; }
  if (lossChart) { lossChart.destroy(); lossChart = null; }
  accChart  = new Chart(document.getElementById("acc-chart"),  chartDefaults("Train Acc %","Val Acc %","#0ea5e9","#7c3aed"));
  lossChart = new Chart(document.getElementById("loss-chart"), chartDefaults("Train Loss","Val Loss","#f97316","#ef4444"));
}
function updateCharts(d) {
  if (!accChart || !lossChart) return;
  const lbl = "Ep"+d.epoch;
  accChart.data.labels.push(lbl);  accChart.data.datasets[0].data.push(d.accuracy);  accChart.data.datasets[1].data.push(d.val_accuracy);  accChart.update("none");
  lossChart.data.labels.push(lbl); lossChart.data.datasets[0].data.push(d.loss);     lossChart.data.datasets[1].data.push(d.val_loss);       lossChart.update("none");
}

// Evaluation
async function runEval() {
  const btn = document.getElementById("eval-btn");
  btn.disabled = true;
  document.getElementById("eval-spinner").style.display = "inline-block";
  document.getElementById("eval-log-box").innerHTML = "";
  const res  = await fetch("/evaluate", { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({ dataset: document.getElementById("eval-dataset").value }) });
  const data = await res.json();
  if (data.error) { alert(data.error); btn.disabled = false; document.getElementById("eval-spinner").style.display = "none"; }
}

function renderEvalResults(d) {
  document.getElementById("eval-spinner").style.display = "none";
  document.getElementById("eval-btn").disabled = false;
  const emotions = ["Angry","Disgust","Fear","Happy","Neutral","Sad","Surprise"];
  const perClassBars = emotions.map(e => {
    const v = (d.per_class[e].f1 * 100).toFixed(1);
    return `<div class="class-bar-row"><div class="class-bar-label">${EMOJIS[e]} ${e}</div><div class="class-bar-track"><div class="class-bar-fill" style="width:${v}%;background:${COLORS[e]};">${v}%</div></div></div>`;
  }).join("");
  let cmHtml = "";
  if (d.confusion_matrix) {
    const cm = d.confusion_matrix, short = ["Ang","Dis","Fea","Hap","Neu","Sad","Sur"], maxVal = Math.max(...cm.flat());
    cmHtml = `<div class="card section"><div class="card-title">Confusion Matrix</div><div class="cm-wrap"><table class="cm-table">
      <tr><th></th>${short.map(s=>`<th>${s}</th>`).join("")}</tr>
      ${cm.map((row,i)=>`<tr><th>${short[i]}</th>${row.map(v=>{
        const a = Math.round((v/maxVal*.7+.15)*255).toString(16).padStart(2,'0');
        return `<td style="background:${COLORS[emotions[i]]}${a};color:var(--text);">${v}</td>`;
      }).join("")}</tr>`).join("")}
    </table></div></div>`;
  }
  document.getElementById("eval-dynamic-results").innerHTML = `<div class="fade-in">
    <div class="grid-3 section">
      <div class="stat"><div class="stat-val">${d.test_accuracy}%</div><div class="stat-lbl">Test Accuracy</div></div>
      <div class="stat"><div class="stat-val" style="color:#a855f7;">${d.macro_f1}</div><div class="stat-lbl">Macro F1</div></div>
      <div class="stat"><div class="stat-val" style="color:#22c55e;">${d.test_loss}</div><div class="stat-lbl">Test Loss</div></div>
    </div>
    <div class="card section"><div class="card-title">Per-Emotion F1 Score</div>${perClassBars}</div>
    ${cmHtml}
    <div class="card section"><div class="card-title">Detailed Metrics</div>
      <table style="width:100%;border-collapse:collapse;font-size:.82rem;">
        <tr style="color:var(--muted);font-family:'Space Mono',monospace;font-size:.7rem;">
          <th style="text-align:left;padding:8px;">Emotion</th><th style="padding:8px;">Precision</th><th style="padding:8px;">Recall</th><th style="padding:8px;">F1</th>
        </tr>
        ${emotions.map(e=>`<tr style="border-top:1px solid var(--border);">
          <td style="padding:8px;"><span style="color:${COLORS[e]};">${EMOJIS[e]} ${e}</span></td>
          <td style="padding:8px;text-align:center;font-family:'Space Mono',monospace;">${(d.per_class[e].precision*100).toFixed(1)}%</td>
          <td style="padding:8px;text-align:center;font-family:'Space Mono',monospace;">${(d.per_class[e].recall*100).toFixed(1)}%</td>
          <td style="padding:8px;text-align:center;font-family:'Space Mono',monospace;">${(d.per_class[e].f1*100).toFixed(1)}%</td>
        </tr>`).join("")}
      </table>
    </div>
  </div>`;
}

// Webcam
let mediaStream = null;
async function startWebcam() {
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({ video:true });
    document.getElementById("webcam-stream").srcObject = mediaStream;
    document.getElementById("webcam-start-btn").disabled = true;
    document.getElementById("webcam-stop-btn").disabled  = false;
    document.getElementById("webcam-snap-btn").disabled  = false;
  } catch(e) { alert("Camera access nahi mila: " + e.message); }
}
function stopWebcam() {
  if (mediaStream) { mediaStream.getTracks().forEach(t=>t.stop()); mediaStream = null; }
  document.getElementById("webcam-stream").srcObject = null;
  document.getElementById("webcam-start-btn").disabled = false;
  document.getElementById("webcam-stop-btn").disabled  = true;
  document.getElementById("webcam-snap-btn").disabled  = true;
}
async function snapFrame() {
  const video = document.getElementById("webcam-stream");
  const canvas = document.getElementById("webcam-canvas");
  canvas.width = video.videoWidth; canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  canvas.toBlob(async blob => {
    const fd = new FormData(); fd.append("image", blob, "snap.jpg");
    try {
      const res = await fetch("/predict", { method:"POST", body:fd });
      const data = await res.json();
      if (data.error) throw new Error(data.error);
      const r = data.results[0];
      document.getElementById("webcam-result").innerHTML = `
        <div style="font-size:5rem;">${EMOJIS[r.emotion]}</div>
        <div style="font-size:1.5rem;font-weight:700;color:${COLORS[r.emotion]};margin:8px 0;">${r.emotion}</div>
        <div style="font-family:'Space Mono',monospace;color:var(--muted);">${(r.confidence*100).toFixed(1)}% confident</div>
        <img src="data:image/jpeg;base64,${data.annotated_image}" style="width:100%;border-radius:10px;margin-top:16px;">`;
    } catch(e) { document.getElementById("webcam-result").innerHTML = `<div style="color:#ef4444;">Error: ${e.message}</div>`; }
  }, "image/jpeg", 0.9);
}
</script>
</body>
</html>"""

with open("templates/index.html", "w", encoding="utf-8") as f:
    f.write(HTML_TEMPLATE)

print("✅ templates/index.html ban gaya")

# ─── Step 3: Flask App ────────────────────────────────────────────────────────
from flask import Flask, render_template, request, jsonify
from flask_socketio import SocketIO

app = Flask(__name__)
app.config["SECRET_KEY"] = "emotionai_2024"
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

MODEL = None
TRAIN_STATUS = {"running": False, "epoch": 0, "total": 0, "logs": [], "done": False, "error": None}
EVAL_STATUS  = {"running": False, "done": False, "results": None, "error": None}
EMOTIONS     = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
EMOTION_COLORS = {"Angry":"#ef4444","Disgust":"#22c55e","Fear":"#a855f7","Happy":"#fbbf24","Neutral":"#94a3b8","Sad":"#3b82f6","Surprise":"#f97316"}

def try_load_model():
    global MODEL
    path = "outputs/emotion_cnn.keras"
    if os.path.exists(path):
        try:
            import tensorflow as tf
            MODEL = tf.keras.models.load_model(path)
            MODEL.predict(np.zeros((1,48,48,1), dtype=np.float32), verbose=0)
            print("✅ Model load ho gaya!")
        except Exception as e:
            print(f"⚠️  Model load nahi hua: {e}")
            MODEL = None

@app.route("/")
def index():
    model_exists   = os.path.exists("outputs/emotion_cnn.keras")
    eval_exists    = os.path.exists("outputs/evaluation_summary.json")
    dataset_exists = os.path.isdir("fer2013/train")
    eval_data = None
    if eval_exists:
        with open("outputs/evaluation_summary.json") as f:
            eval_data = json.load(f)
    history_data = None
    if os.path.exists("outputs/training_history.json"):
        with open("outputs/training_history.json") as f:
            history_data = json.load(f)
    return render_template("index.html",
        model_exists=model_exists, eval_exists=eval_exists,
        dataset_exists=dataset_exists, eval_data=eval_data,
        history_data=json.dumps(history_data) if history_data else "null")

@app.route("/predict", methods=["POST"])
def predict():
    global MODEL
    import cv2
    if MODEL is None:
        try_load_model()
    if MODEL is None:
        return jsonify({"error": "Model nahi mila. Pehle train karo."}), 400
    try:
        file = request.files.get("image")
        if not file:
            return jsonify({"error": "Image nahi mili"}), 400
        nparr   = np.frombuffer(file.read(), np.uint8)
        img     = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return jsonify({"error": "Image decode nahi hui"}), 400
        gray_full = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        cascade   = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        faces     = cascade.detectMultiScale(gray_full, 1.1, 5, minSize=(30,30))
        results   = []
        annotated = img.copy()
        if len(faces) == 0:
            gray_r = cv2.resize(gray_full, (48,48))
            clahe  = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            gray_r = clahe.apply(gray_r)
            tensor = gray_r.astype(np.float32)/255.0
            tensor = tensor[np.newaxis,...,np.newaxis]
            probs  = MODEL.predict(tensor, verbose=0)[0]
            idx    = int(np.argmax(probs))
            results.append({"emotion":EMOTIONS[idx],"confidence":float(probs[idx]),
                "all_probs":{e:float(p) for e,p in zip(EMOTIONS,probs)},"face_detected":False})
        else:
            for (x,y,w,h) in faces:
                roi   = gray_full[y:y+h, x:x+w]
                roi_r = cv2.resize(roi, (48,48))
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
                roi_r = clahe.apply(roi_r)
                tensor = roi_r.astype(np.float32)/255.0
                tensor = tensor[np.newaxis,...,np.newaxis]
                probs  = MODEL.predict(tensor, verbose=0)[0]
                idx    = int(np.argmax(probs))
                emotion = EMOTIONS[idx]
                color_hex = EMOTION_COLORS[emotion].lstrip("#")
                color_bgr = tuple(int(color_hex[i:i+2],16) for i in (4,2,0))
                cv2.rectangle(annotated,(x,y),(x+w,y+h),color_bgr,2)
                cv2.putText(annotated,f"{emotion} {probs[idx]*100:.0f}%",(x,y-8),cv2.FONT_HERSHEY_SIMPLEX,0.65,color_bgr,2)
                results.append({"emotion":emotion,"confidence":float(probs[idx]),
                    "all_probs":{e:float(p) for e,p in zip(EMOTIONS,probs)},"face_detected":True,"bbox":[int(x),int(y),int(w),int(h)]})
        _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY,90])
        return jsonify({"results":results, "annotated_image":base64.b64encode(buf).decode("utf-8")})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

def _run_training(epochs, batch_size, lite, no_augment, dataset):
    global MODEL, TRAIN_STATUS
    import tensorflow as tf
    from data_preprocessing import load_data, get_data_generators, compute_class_weights
    from model import build_emotion_cnn, build_lite_cnn
    try:
        socketio.emit("train_log", {"msg": "📦 Dataset load ho raha hai..."})
        (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_data(dataset)
        socketio.emit("train_log", {"msg": f"✅ Dataset ready — Train:{X_train.shape[0]}, Val:{X_val.shape[0]}, Test:{X_test.shape[0]}"})
        if no_augment:
            from tensorflow.keras.preprocessing.image import ImageDataGenerator
            g = ImageDataGenerator()
            train_gen = g.flow(X_train, y_train, batch_size=batch_size)
            val_gen   = g.flow(X_val, y_val, batch_size=batch_size, shuffle=False)
        else:
            train_gen, val_gen = get_data_generators(X_train, y_train, X_val, y_val, batch_size)
        cw    = compute_class_weights(y_train)
        model = (build_lite_cnn if lite else build_emotion_cnn)()
        socketio.emit("train_log", {"msg": f"🧠 Model ready: {'Lite' if lite else 'Full'} CNN"})
        class _CB(tf.keras.callbacks.Callback):
            def on_epoch_end(self, ep, logs=None):
                logs = logs or {}
                d = {"epoch":ep+1,"total":epochs,
                     "accuracy":round(float(logs.get("accuracy",0))*100,2),
                     "val_accuracy":round(float(logs.get("val_accuracy",0))*100,2),
                     "loss":round(float(logs.get("loss",0)),4),
                     "val_loss":round(float(logs.get("val_loss",0)),4)}
                TRAIN_STATUS["epoch"] = ep+1
                TRAIN_STATUS["logs"].append(d)
                socketio.emit("train_progress", d)
        callbacks = [
            tf.keras.callbacks.ModelCheckpoint("outputs/emotion_cnn.keras",monitor="val_accuracy",save_best_only=True,mode="max",verbose=0),
            tf.keras.callbacks.EarlyStopping(monitor="val_accuracy",patience=12,restore_best_weights=True,verbose=0),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss",factor=0.5,patience=6,min_lr=1e-7,verbose=0),
            tf.keras.callbacks.CSVLogger("outputs/training_log.csv",append=False),
            _CB(),
        ]
        steps     = max(1, len(X_train)//batch_size)
        val_steps = max(1, len(X_val)//batch_size)
        socketio.emit("train_log", {"msg": f"🚀 Training start! {epochs} epochs, batch={batch_size}"})
        history = model.fit(train_gen, steps_per_epoch=steps, epochs=epochs,
            validation_data=val_gen, validation_steps=val_steps,
            class_weight=cw, callbacks=callbacks, verbose=0)
        model.save("outputs/emotion_cnn_final.keras")
        with open("outputs/training_history.json","w") as f:
            json.dump({k:[float(v) for v in vals] for k,vals in history.history.items()},f,indent=2)
        MODEL = tf.keras.models.load_model("outputs/emotion_cnn.keras")
        res   = MODEL.evaluate(X_test, y_test, verbose=0)
        TRAIN_STATUS.update({"done":True,"running":False})
        socketio.emit("train_done", {"test_accuracy":round(float(res[1])*100,2),"test_loss":round(float(res[0]),4),
            "msg":f"✅ Training complete! Test Accuracy: {round(float(res[1])*100,2)}%"})
    except Exception as e:
        TRAIN_STATUS.update({"error":str(e),"running":False})
        socketio.emit("train_error", {"msg":f"❌ Error: {str(e)}"})

@app.route("/train", methods=["POST"])
def train():
    if TRAIN_STATUS["running"]:
        return jsonify({"error": "Training already chal rahi hai"}), 400
    data = request.json or {}
    epochs, batch_size = int(data.get("epochs",30)), int(data.get("batch_size",64))
    lite, no_augment   = bool(data.get("lite",False)), bool(data.get("no_augment",False))
    dataset = data.get("dataset","fer2013")
    if not os.path.isdir(os.path.join(dataset,"train")):
        return jsonify({"error":f"Dataset nahi mila '{dataset}/train' mein. FER-2013 download karo Kaggle se."}), 400
    TRAIN_STATUS.update({"running":True,"epoch":0,"total":epochs,"logs":[],"done":False,"error":None})
    threading.Thread(target=_run_training, args=(epochs,batch_size,lite,no_augment,dataset), daemon=True).start()
    return jsonify({"status":"started"})

def _run_evaluation(dataset):
    global EVAL_STATUS
    import tensorflow as tf
    from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
    from data_preprocessing import load_data
    try:
        socketio.emit("eval_log", {"msg": "📦 Test data load ho raha hai..."})
        _, _, (X_test, y_test_ohe) = load_data(dataset)
        y_true = np.argmax(y_test_ohe, axis=1)
        socketio.emit("eval_log", {"msg": "🔍 Inference chal rahi hai..."})
        model  = tf.keras.models.load_model("outputs/emotion_cnn.keras")
        y_prob = model.predict(X_test, batch_size=128, verbose=0)
        y_pred = np.argmax(y_prob, axis=1)
        loss, acc, *_ = model.evaluate(X_test, y_test_ohe, verbose=0)
        cm = confusion_matrix(y_true, y_pred).tolist()
        per_class = {EMOTIONS[i]:{"precision":float(precision_score(y_true,y_pred,average=None,zero_division=0)[i]),
            "recall":float(recall_score(y_true,y_pred,average=None,zero_division=0)[i]),
            "f1":float(f1_score(y_true,y_pred,average=None,zero_division=0)[i])} for i in range(7)}
        results = {"test_accuracy":round(float(acc)*100,2),"test_loss":round(float(loss),4),
            "macro_f1":round(float(f1_score(y_true,y_pred,average="macro")),4),
            "macro_precision":round(float(precision_score(y_true,y_pred,average="macro")),4),
            "macro_recall":round(float(recall_score(y_true,y_pred,average="macro")),4),
            "per_class":per_class,"confusion_matrix":cm}
        with open("outputs/evaluation_summary.json","w") as f:
            json.dump(results,f,indent=2)
        EVAL_STATUS.update({"running":False,"done":True,"results":results,"error":None})
        socketio.emit("eval_done", results)
        socketio.emit("eval_log", {"msg":"✅ Evaluation complete!"})
    except Exception as e:
        EVAL_STATUS.update({"running":False,"error":str(e)})
        socketio.emit("eval_error", {"msg":f"❌ Error: {str(e)}"})

@app.route("/evaluate", methods=["POST"])
def evaluate():
    if EVAL_STATUS["running"]:
        return jsonify({"error":"Evaluation already chal rahi hai"}), 400
    if not os.path.exists("outputs/emotion_cnn.keras"):
        return jsonify({"error":"Model nahi mila. Pehle train karo."}), 400
    data    = request.json or {}
    dataset = data.get("dataset","fer2013")
    if not os.path.isdir(os.path.join(dataset,"train")):
        return jsonify({"error":f"Dataset nahi mila '{dataset}'"}), 400
    EVAL_STATUS.update({"running":True,"done":False,"results":None,"error":None})
    threading.Thread(target=_run_evaluation, args=(dataset,), daemon=True).start()
    return jsonify({"status":"started"})

# ─── Launch ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    try_load_model()
    print("\n" + "="*50)
    print("  🧠  EmotionAI Web App")
    print("  🌐  http://localhost:5000  browser mein kholo")
    print("  ⏹   Band karne ke liye: Ctrl+C")
    print("="*50 + "\n")
    socketio.run(app, host="0.0.0.0", port=5000, debug=False, allow_unsafe_werkzeug=True)
