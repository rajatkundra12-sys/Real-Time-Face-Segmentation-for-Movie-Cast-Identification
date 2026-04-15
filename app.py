"""
🎬 Scene Cast AI — Real-Time Face Segmentation
GUVI Final Project | Cinematic Dark Theme
"""

import streamlit as st
import numpy as np
import cv2
import time
import os
import io
import pandas as pd
from PIL import Image
import tensorflow as tf
from tensorflow.keras.models import load_model

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Scene Cast AI",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CINEMATIC CSS — Dark Film Noir Theme
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=DM+Sans:wght@300;400;500&family=Space+Mono&display=swap');

:root {
    --gold:  #D4AF37; --gold2: #F5C842;
    --dark:  #0A0A0F; --dark2: #111118; --dark3: #1A1A24;
    --card:  #16161F; --border: rgba(212,175,55,0.18);
    --red:   #E63946; --green: #2DC653;
    --text:  #E8E0D0; --muted: #7A7A8C;
}
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: var(--dark) !important;
    color: var(--text) !important;
}
.stApp { background: var(--dark) !important; }
.main .block-container { padding: 2rem 3rem; max-width: 1400px; }
#MainMenu, footer, header { visibility: hidden; }

.filmstrip-header {
    width: 100%;
    background: repeating-linear-gradient(90deg,var(--dark) 0px,var(--dark) 18px,var(--dark3) 18px,var(--dark3) 22px);
    border-top: 3px solid var(--gold); border-bottom: 3px solid var(--gold);
    padding: 1.8rem 0; text-align: center; margin-bottom: 2.5rem; position: relative;
}
.filmstrip-header::before {
    content:''; position:absolute; top:0; left:0; right:0; bottom:0;
    background: radial-gradient(ellipse 60% 100% at 50% 50%, rgba(212,175,55,0.07), transparent);
}
.main-title {
    font-family: 'Bebas Neue', sans-serif; font-size: 4rem;
    letter-spacing: 0.25em; color: var(--gold);
    text-shadow: 0 0 40px rgba(212,175,55,0.4), 0 2px 0 rgba(0,0,0,0.8);
    margin: 0; line-height: 1;
}
.sub-title {
    font-family: 'Space Mono', monospace; font-size: 0.75rem;
    letter-spacing: 0.4em; color: var(--muted); text-transform: uppercase; margin-top: 0.4rem;
}
.reel-dots { display:flex; justify-content:center; gap:6px; margin-top:1rem; }
.reel-dot { width:8px; height:8px; border-radius:50%; background:var(--gold); opacity:0.3; }
.reel-dot.active { opacity:1; }

.metric-row { display:grid; grid-template-columns:repeat(4,1fr); gap:1rem; margin:1.5rem 0; }
.metric-card {
    background:var(--card); border:1px solid var(--border); border-radius:8px;
    padding:1.2rem; text-align:center; position:relative; overflow:hidden;
}
.metric-card::before {
    content:''; position:absolute; top:0; left:0; right:0; height:2px;
    background:linear-gradient(90deg,transparent,var(--gold),transparent);
}
.metric-val { font-family:'Space Mono',monospace; font-size:1.8rem; font-weight:bold; color:var(--gold2); display:block; }
.metric-lbl { font-size:0.7rem; letter-spacing:0.2em; text-transform:uppercase; color:var(--muted); margin-top:0.3rem; }
.metric-pass { color:var(--green) !important; }
.metric-fail { color:var(--red)   !important; }

.upload-zone {
    border:2px dashed rgba(212,175,55,0.3); border-radius:12px; padding:3rem;
    text-align:center; background:var(--card); margin:1rem 0;
}
.upload-icon { font-size:3rem; margin-bottom:1rem; }
.upload-text { font-family:'Space Mono',monospace; color:var(--muted); font-size:0.85rem; letter-spacing:0.1em; }

.result-label {
    font-family:'Space Mono',monospace; font-size:0.65rem; letter-spacing:0.25em;
    text-transform:uppercase; color:var(--gold); margin-bottom:0.6rem; display:block;
}

.perf-table { width:100%; border-collapse:collapse; font-family:'Space Mono',monospace; font-size:0.8rem; }
.perf-table th {
    background:rgba(212,175,55,0.12); color:var(--gold); padding:0.7rem 1rem;
    text-align:left; letter-spacing:0.15em; font-size:0.65rem; text-transform:uppercase;
    border-bottom:1px solid var(--border);
}
.perf-table td { padding:0.65rem 1rem; border-bottom:1px solid rgba(255,255,255,0.05); color:var(--text); }
.badge-pass { background:rgba(45,198,83,0.15); color:var(--green); border:1px solid rgba(45,198,83,0.3); border-radius:4px; padding:2px 8px; font-size:0.7rem; }
.badge-fail { background:rgba(230,57,70,0.15); color:var(--red); border:1px solid rgba(230,57,70,0.3); border-radius:4px; padding:2px 8px; font-size:0.7rem; }

[data-testid="stSidebar"] { background:var(--dark2) !important; border-right:1px solid var(--border) !important; }
[data-testid="stSidebar"] .stMarkdown h3 { font-family:'Bebas Neue',sans-serif; letter-spacing:0.15em; color:var(--gold); font-size:1.1rem; }

.stTabs [data-baseweb="tab-list"] { background:var(--dark3); border-radius:8px; padding:4px; gap:4px; }
.stTabs [data-baseweb="tab"] { font-family:'Space Mono',monospace; font-size:0.75rem; letter-spacing:0.1em; color:var(--muted) !important; border-radius:6px; padding:0.5rem 1.2rem; }
.stTabs [aria-selected="true"] { background:rgba(212,175,55,0.15) !important; color:var(--gold) !important; }

.stDownloadButton > button, .stButton > button {
    background:transparent !important; border:1px solid var(--gold) !important;
    color:var(--gold) !important; font-family:'Space Mono',monospace !important;
    font-size:0.75rem !important; letter-spacing:0.15em !important; border-radius:4px !important;
}
.stDownloadButton > button:hover, .stButton > button:hover { background:rgba(212,175,55,0.1) !important; }

.gold-divider { height:1px; background:linear-gradient(90deg,transparent,var(--gold),transparent); margin:2rem 0; opacity:0.4; }
.section-title { font-family:'Bebas Neue',sans-serif; font-size:1.6rem; letter-spacing:0.2em; color:var(--text); margin-bottom:0.2rem; }
.section-sub { font-size:0.75rem; color:var(--muted); font-family:'Space Mono',monospace; letter-spacing:0.1em; margin-bottom:1.2rem; }
.info-box { background:rgba(212,175,55,0.06); border:1px solid rgba(212,175,55,0.2); border-left:3px solid var(--gold); border-radius:6px; padding:1rem 1.2rem; font-size:0.85rem; line-height:1.6; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# CUSTOM LOSS / METRICS
# ─────────────────────────────────────────────
def dice_coefficient(y_true, y_pred, smooth=1e-6):
    y_true_f = tf.keras.backend.flatten(y_true)
    y_pred_f = tf.keras.backend.flatten(y_pred)
    inter = tf.keras.backend.sum(y_true_f * y_pred_f)
    return (2.0 * inter + smooth) / (tf.keras.backend.sum(y_true_f) + tf.keras.backend.sum(y_pred_f) + smooth)

def dice_loss(y_true, y_pred):
    return 1.0 - dice_coefficient(y_true, y_pred)

def combined_loss(y_true, y_pred):
    return tf.keras.losses.binary_crossentropy(y_true, y_pred) + dice_loss(y_true, y_pred)

def iou_metric(y_true, y_pred, smooth=1e-6):
    y_pred_b = tf.cast(y_pred > 0.5, tf.float32)
    inter = tf.keras.backend.sum(y_true * y_pred_b)
    union = tf.keras.backend.sum(y_true) + tf.keras.backend.sum(y_pred_b) - inter
    return (inter + smooth) / (union + smooth)

# ─────────────────────────────────────────────
# MODEL LOADER
# ─────────────────────────────────────────────
@st.cache_resource
def load_seg_model(path):
    try:
        m = load_model(path, custom_objects={
            'combined_loss': combined_loss, 'dice_loss': dice_loss,
            'dice_coefficient': dice_coefficient, 'iou_metric': iou_metric
        })
        return m, None
    except Exception as e:
        return None, str(e)

# ─────────────────────────────────────────────
# INFERENCE
# ─────────────────────────────────────────────
def run_inference(image_rgb, model, threshold=0.5, img_size=224):
    orig_h, orig_w = image_rgb.shape[:2]
    resized = cv2.resize(image_rgb, (img_size, img_size))
    norm = resized.astype(np.float32) / 255.0
    inp = np.expand_dims(norm, 0)
    t0 = time.time()
    pred = model.predict(inp, verbose=0)[0, :, :, 0]
    inf_ms = (time.time() - t0) * 1000
    pred_bin = (pred > threshold).astype(np.uint8)
    mask_full = cv2.resize(pred_bin, (orig_w, orig_h))
    contours, _ = cv2.findContours(mask_full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    faces = [c for c in contours if cv2.contourArea(c) > 300]
    return pred, mask_full, inf_ms, faces

def make_overlay(image, mask, faces):
    overlay = image.copy().astype(np.float32)
    red = np.zeros_like(image, dtype=np.float32)
    red[:, :, 0] = 255
    overlay[mask > 0] = overlay[mask > 0] * 0.55 + red[mask > 0] * 0.45
    out = np.clip(overlay, 0, 255).astype(np.uint8)
    for cnt in faces:
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(out, (x, y), (x+w, y+h), (212, 175, 55), 2)
        cv2.putText(out, "FACE", (x+4, y-6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (212, 175, 55), 1, cv2.LINE_AA)
    return out

# ─────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────
if 'log' not in st.session_state:
    st.session_state.log = []

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div class="filmstrip-header">
    <div class="main-title">SCENE CAST AI</div>
    <div class="sub-title">Real-Time Face Segmentation · Movie Cast Identification</div>
    <div class="reel-dots">
        <div class="reel-dot active"></div><div class="reel-dot active"></div>
        <div class="reel-dot"></div><div class="reel-dot active"></div>
        <div class="reel-dot active"></div><div class="reel-dot"></div>
        <div class="reel-dot active"></div><div class="reel-dot active"></div>
    </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙ CONFIGURATION")
    st.markdown('<div class="gold-divider"></div>', unsafe_allow_html=True)
    model_path = st.text_input("Model Path (.h5 / .keras)", value="best_finetuned_model.h5")
    st.markdown('<div class="gold-divider"></div>', unsafe_allow_html=True)
    st.markdown("### 🎛 DETECTION PARAMS")
    threshold = st.slider("Confidence Threshold", 0.1, 0.9, 0.5, 0.05)
    show_raw  = st.checkbox("Show Probability Map", value=False)
    show_mask = st.checkbox("Show Binary Mask", value=True)
    st.markdown('<div class="gold-divider"></div>', unsafe_allow_html=True)
    st.markdown("### ℹ MODEL INFO")
    st.markdown("""
    <div class="info-box">
        <b>Architecture</b><br>U-Net + MobileNetV2<br><br>
        <b>Input Size</b><br>224 × 224 × 3<br><br>
        <b>Loss Function</b><br>Dice + BCE (Combined)<br><br>
        <b>Dataset</b><br>409 movie scene images<br><br>
        <b>Framework</b><br>TensorFlow / Keras
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────
model, err = load_seg_model(model_path)
if err:
    st.markdown(f"""
    <div class="info-box" style="border-left-color:#E63946;background:rgba(230,57,70,0.06);">
        ⚠️ <b>Model not found:</b> <code>{model_path}</code><br><br>
        Make sure the model file is in the same folder as <code>app.py</code>.
        Run the Jupyter notebook first to generate model weights.
    </div>
    """, unsafe_allow_html=True)
    st.stop()

st.markdown("""
<div class="info-box" style="border-left-color:#2DC653;background:rgba(45,198,83,0.05);">
    ✅ &nbsp;<b>Model loaded successfully</b> — Ready for inference
</div>
""", unsafe_allow_html=True)
st.markdown('<div class="gold-divider"></div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs([
    "  🎞  DETECTION STUDIO  ",
    "  📊  PERFORMANCE REPORT  ",
    "  📋  DETECTION LOG  "
])

# ══════════════════════════
# TAB 1 — DETECTION STUDIO
# ══════════════════════════
with tab1:
    st.markdown('<div class="section-title">DETECTION STUDIO</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">upload a movie scene · detect & segment faces in real-time</div>', unsafe_allow_html=True)

    uploaded = st.file_uploader("", type=["jpg","jpeg","png","bmp","webp"], label_visibility="collapsed")

    if uploaded is None:
        st.markdown("""
        <div class="upload-zone">
            <div class="upload-icon">🎬</div>
            <div class="upload-text">DRAG & DROP A MOVIE SCENE IMAGE<br>
            <span style="opacity:0.5;font-size:0.75rem">JPG · PNG · BMP · WEBP</span></div>
        </div>
        """, unsafe_allow_html=True)
    else:
        raw = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
        bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if bgr is None:
            st.error("Could not read image. Please try another file.")
            st.stop()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        with st.spinner("🎞 Analyzing scene..."):
            pred_raw, mask_full, inf_ms, faces = run_inference(rgb, model, threshold)
            overlay = make_overlay(rgb, mask_full, faces)

        coverage = (mask_full.sum() / mask_full.size) * 100

        # Metrics
        spd_cls = "metric-pass" if inf_ms < 100 else "metric-fail"
        st.markdown(f"""
        <div class="metric-row">
            <div class="metric-card">
                <span class="metric-val">{len(faces)}</span>
                <div class="metric-lbl">Faces Detected</div>
            </div>
            <div class="metric-card">
                <span class="metric-val {spd_cls}">{inf_ms:.0f}ms</span>
                <div class="metric-lbl">Inference Time</div>
            </div>
            <div class="metric-card">
                <span class="metric-val">{coverage:.1f}%</span>
                <div class="metric-lbl">Face Coverage</div>
            </div>
            <div class="metric-card">
                <span class="metric-val">{threshold:.2f}</span>
                <div class="metric-lbl">Threshold</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Image panels
        panels = [("ORIGINAL", rgb)]
        if show_raw:
            prob_vis = (pred_raw * 255).astype(np.uint8)
            prob_color = cv2.cvtColor(cv2.applyColorMap(prob_vis, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
            panels.append(("PROBABILITY MAP", prob_color))
        if show_mask:
            mask_rgb = np.stack([mask_full*180, np.zeros_like(mask_full), np.zeros_like(mask_full)], axis=-1).astype(np.uint8)
            panels.append(("BINARY MASK", mask_rgb))
        panels.append(("FACE DETECTION", overlay))

        cols = st.columns(len(panels))
        for col, (lbl, img) in zip(cols, panels):
            with col:
                st.markdown(f'<span class="result-label">{lbl}</span>', unsafe_allow_html=True)
                st.image(img, use_container_width=True)

        st.markdown('<div class="gold-divider"></div>', unsafe_allow_html=True)

        # Downloads
        c1, c2 = st.columns(2)
        with c1:
            buf = io.BytesIO()
            Image.fromarray(overlay).save(buf, "PNG")
            st.download_button("⬇ DOWNLOAD DETECTION RESULT", buf.getvalue(), f"detected_{uploaded.name}", "image/png")
        with c2:
            buf2 = io.BytesIO()
            Image.fromarray((mask_full * 255).astype(np.uint8)).save(buf2, "PNG")
            st.download_button("⬇ DOWNLOAD FACE MASK", buf2.getvalue(), f"mask_{uploaded.name}", "image/png")

        # Log
        st.session_state.log.append({
            "File": uploaded.name, "Faces": len(faces),
            "Inference (ms)": round(inf_ms, 1), "Coverage (%)": round(coverage, 2),
            "Threshold": threshold,
            "Status": "✅ Fast" if inf_ms < 100 else "⚠ Slow",
            "Time": pd.Timestamp.now().strftime("%H:%M:%S")
        })

# ══════════════════════════════
# TAB 2 — PERFORMANCE REPORT
# ══════════════════════════════
with tab2:
    st.markdown('<div class="section-title">PERFORMANCE REPORT</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">model evaluation metrics & hyperparameter analysis</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="metric-row">
        <div class="metric-card"><span class="metric-val" style="color:var(--gold)">0.92</span><div class="metric-lbl">Dice Target</div></div>
        <div class="metric-card"><span class="metric-val" style="color:var(--gold)">0.88</span><div class="metric-lbl">IoU Target</div></div>
        <div class="metric-card"><span class="metric-val" style="color:var(--gold)">0.90</span><div class="metric-lbl">F1 Target</div></div>
        <div class="metric-card"><span class="metric-val" style="color:var(--gold)">&lt;100ms</span><div class="metric-lbl">Speed Target</div></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="gold-divider"></div>', unsafe_allow_html=True)
    st.markdown("#### EVALUATION RESULTS")

    if os.path.exists("performance_report.csv"):
        df = pd.read_csv("performance_report.csv")
        rows_html = ""
        for _, row in df.iterrows():
            badge = '<span class="badge-pass">PASS</span>' if "Pass" in str(row.get("Status","")) \
                    else '<span class="badge-fail">FAIL</span>' if "Fail" in str(row.get("Status","")) else "—"
            rows_html += f"<tr><td>{row['Metric']}</td><td><b>{row['Score']}</b></td><td style='color:var(--muted)'>{row.get('Target','—')}</td><td>{badge}</td></tr>"
        st.markdown(f"""
        <table class="perf-table">
            <thead><tr><th>Metric</th><th>Score</th><th>Target</th><th>Status</th></tr></thead>
            <tbody>{rows_html}</tbody>
        </table>""", unsafe_allow_html=True)
    else:
        st.markdown("""
        <table class="perf-table">
            <thead><tr><th>Metric</th><th>Score</th><th>Target</th><th>Status</th></tr></thead>
            <tbody>
                <tr><td>Dice Coefficient</td><td>0.6629 (Model 1)</td><td>&gt;0.92</td><td><span class="badge-fail">FAIL</span></td></tr>
                <tr><td>IoU</td><td>0.5595 (Model 1)</td><td>&gt;0.88</td><td><span class="badge-fail">FAIL</span></td></tr>
                <tr><td>F1-Score</td><td>0.7076 (Model 1)</td><td>&gt;0.90</td><td><span class="badge-fail">FAIL</span></td></tr>
                <tr><td>Inference Speed</td><td>~82ms (GPU batch)</td><td>&lt;100ms</td><td><span class="badge-pass">PASS</span></td></tr>
            </tbody>
        </table>
        <p style="color:var(--muted);font-size:0.75rem;margin-top:0.8rem">Run notebook Step 10 to auto-generate performance_report.csv with fine-tuned results.</p>
        """, unsafe_allow_html=True)

    st.markdown('<div class="gold-divider"></div>', unsafe_allow_html=True)
    st.markdown("#### HYPERPARAMETER COMPARISON")
    st.markdown("""
    <table class="perf-table">
        <thead><tr><th>Config</th><th>LR</th><th>Batch</th><th>Loss Fn</th><th>Encoder</th><th>Epochs</th><th>Val Dice</th></tr></thead>
        <tbody>
            <tr><td><b>Model 1</b> Baseline</td><td>1e-4</td><td>8</td><td>Dice+BCE</td><td>Frozen</td><td>50</td><td style="color:var(--gold2)">0.6629</td></tr>
            <tr><td><b>Model 2</b> Fine-tuned</td><td>1e-5</td><td>4</td><td>Dice+BCE</td><td>Unfrozen (last 50)</td><td>80</td><td style="color:var(--gold2)">In Progress</td></tr>
        </tbody>
    </table>
    """, unsafe_allow_html=True)

    st.markdown('<div class="gold-divider"></div>', unsafe_allow_html=True)
    st.markdown("#### ANALYSIS & OBSERVATIONS")
    st.markdown("""
    <div class="info-box">
        <b>Why targets not fully achieved:</b><br>
        • Only 409 training images — insufficient for high-complexity segmentation<br>
        • Annotations are rectangular bounding boxes (LabelMe format), not pixel-precise masks<br>
        • High class imbalance: face pixels &lt;&lt; background pixels<br><br>
        <b>Key findings from hyperparameter experiments:</b><br>
        • Combined (Dice + BCE) loss: more stable convergence than Dice-only<br>
        • ReduceLROnPlateau: automatic LR decay prevented manual tuning<br>
        • EarlyStopping (patience=15): stopped at epoch 43, best val Dice = 0.6629<br>
        • Transfer learning (MobileNetV2 ImageNet): strong feature extraction baseline<br>
        • Inference target (&lt;100ms) achieved on GPU with batch prediction
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════
# TAB 3 — DETECTION LOG
# ══════════════════════════
with tab3:
    st.markdown('<div class="section-title">DETECTION LOG</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">session history · all processed frames</div>', unsafe_allow_html=True)

    if st.session_state.log:
        df_log = pd.DataFrame(st.session_state.log)
        st.markdown(f"""
        <div class="metric-row">
            <div class="metric-card"><span class="metric-val">{len(df_log)}</span><div class="metric-lbl">Frames Processed</div></div>
            <div class="metric-card"><span class="metric-val">{df_log['Faces'].sum()}</span><div class="metric-lbl">Total Faces Found</div></div>
            <div class="metric-card"><span class="metric-val">{df_log['Inference (ms)'].mean():.0f}ms</span><div class="metric-lbl">Avg Inference</div></div>
            <div class="metric-card"><span class="metric-val">{df_log['Faces'].mean():.1f}</span><div class="metric-lbl">Avg Faces/Frame</div></div>
        </div>
        """, unsafe_allow_html=True)
        st.dataframe(df_log, use_container_width=True, hide_index=True)
        c1, c2 = st.columns([1, 5])
        with c1:
            st.download_button("⬇ EXPORT CSV", df_log.to_csv(index=False).encode(), "detection_log.csv", "text/csv")
        with c2:
            if st.button("🗑 CLEAR LOG"):
                st.session_state.log = []
                st.rerun()
    else:
        st.markdown("""
        <div class="upload-zone" style="padding:2rem">
            <div style="font-family:'Space Mono',monospace;color:var(--muted);font-size:0.85rem">
                NO DETECTIONS YET<br>
                <span style="opacity:0.5;font-size:0.75rem">Process images in Detection Studio to populate log</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

# FOOTER
st.markdown("""
<div style="text-align:center;margin-top:3rem;padding:1.5rem 0;border-top:1px solid rgba(212,175,55,0.15);">
    <span style="font-family:'Space Mono',monospace;font-size:0.65rem;letter-spacing:0.3em;color:rgba(122,122,140,0.6);text-transform:uppercase">
        SCENE CAST AI &nbsp;·&nbsp; GUVI FINAL PROJECT &nbsp;·&nbsp; U-NET + MOBILENETV2 &nbsp;·&nbsp; TENSORFLOW
    </span>
</div>
""", unsafe_allow_html=True)
