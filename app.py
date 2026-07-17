from __future__ import annotations

import io
import os
import re
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

# ------------------------------------------------------------
# Basil class order. This must match the YOLO training notebook.
# ------------------------------------------------------------
CLASS_NAMES = ["cinnamon", "lemon", "opal", "spicy", "sweet", "thai"]
CLASS_KO = {
    "cinnamon": "시나몬",
    "lemon": "레몬",
    "opal": "오팔",
    "spicy": "스파이시",
    "sweet": "스위트",
    "thai": "타이",
}
CLASS_COLORS = {
    "cinnamon": (25, 98, 255),
    "lemon": (235, 50, 55),
    "opal": (143, 84, 220),
    "spicy": (0, 205, 185),
    "sweet": (38, 135, 65),
    "thai": (255, 78, 205),
}


def hex_of(label: str) -> str:
    return "#%02x%02x%02x" % CLASS_COLORS.get(label, (20, 20, 20))


APP_DIR = Path(__file__).resolve().parent
REPO_DIR = Path.cwd()
MODEL_ENV = os.getenv("MODEL_PATH", "").strip()

def model_candidates() -> List[Path]:
    candidates: List[Path] = []
    if MODEL_ENV:
        env_path = Path(MODEL_ENV)
        candidates.append(env_path if env_path.is_absolute() else REPO_DIR / env_path)
        candidates.append(env_path if env_path.is_absolute() else APP_DIR / env_path)
    candidates.extend([
        APP_DIR / "models" / "basil_best.pt",
        REPO_DIR / "models" / "basil_best.pt",
        Path("models/basil_best.pt"),
    ])
    # Deduplicate while preserving order
    unique: List[Path] = []
    seen = set()
    for c in candidates:
        key = str(c.resolve()) if c.exists() else str(c)
        if key not in seen:
            unique.append(c)
            seen.add(key)
    return unique

def find_default_model_path() -> Optional[Path]:
    for path in model_candidates():
        if path.exists() and path.is_file():
            return path
    return None

# ------------------------------------------------------------
# Streamlit page
# ------------------------------------------------------------
st.set_page_config(
    page_title="AI Basil Breeder",
    page_icon="🌿",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ------------------------------------------------------------
# Design system  ·  "Breeder's readout instrument"
# Palette:  ink #0A1F1A · surface #FBFCFA · chlorophyll #16A34A
#           signal (LED) #BEF264 · muted #64756C · line #E4EBE6
# Type:     Pretendard (KR + Latin body/display) · Space Mono (measurements)
# ------------------------------------------------------------
# ------------------------------------------------------------
# CSS injection.  Streamlit runs markdown through a parser that mangles
# multi-line <style> blocks (blank lines end the raw-HTML block; multi-line
# property values get dropped).  So we author the CSS readably below, then
# minify it to a single line before injecting -- which the parser passes
# through verbatim.  Fonts load via @import (must precede the rules).
# ------------------------------------------------------------
_FONT_IMPORTS = (
    '@import url("https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&display=swap");'
    '@import url("https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/static/pretendard.min.css");'
)

_APP_CSS = r"""
:root{
        --ink:#0A1F1A; --ink-soft:#12362C; --surface:#FBFCFA;
        --leaf:#16A34A; --leaf-deep:#0F5132; --signal:#BEF264;
        --muted:#64756C; --line:#E4EBE6; --paper:#FFFFFF;
    }
    html, body, [class*="css"], .stMarkdown, .stButton, input, textarea, select {
        font-family: "Pretendard", -apple-system, BlinkMacSystemFont, system-ui, sans-serif;
    }
    .stApp { background:
        radial-gradient(1200px 480px at 100% -8%, #EAF3ED 0%, rgba(234,243,237,0) 60%),
        radial-gradient(900px 420px at -10% 4%, #EEF6EF 0%, rgba(238,246,239,0) 55%),
        var(--surface);
    }
    .block-container {
        max-width: 860px;
        padding: 0.6rem 0.85rem 3rem 0.85rem;
    }
    /* kill default streamlit top padding creep */
    header[data-testid="stHeader"] { background: transparent; }

    /* mono utility for every measured value */
    .mono, .conf, .tv, .spec-id, .cand-conf, .chip-id {
        font-family: "Space Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
        font-feature-settings: "tnum" 1;
    }

    /* ---------- instrument header ---------- */
    .rig {
        position: relative;
        background:
            radial-gradient(600px 300px at 88% -40%, rgba(190,242,100,0.16), rgba(190,242,100,0) 60%),
            linear-gradient(155deg, var(--ink) 0%, var(--ink-soft) 78%, #0d3a2c 100%);
        border-radius: 22px;
        padding: 20px 20px 18px 20px;
        color: #EAF4EC;
        box-shadow: 0 18px 40px -22px rgba(6,32,22,0.65), inset 0 1px 0 rgba(255,255,255,0.05);
        overflow: hidden;
    }
    .rig::after{
        content:""; position:absolute; inset:0;
        background-image: linear-gradient(rgba(255,255,255,0.025) 1px, transparent 1px);
        background-size: 100% 7px; pointer-events:none; opacity:.5;
    }
    .rig-top { display:flex; align-items:center; justify-content:space-between; gap:12px; margin-bottom:14px; }
    .rig-tag {
        font-family:"Space Mono", monospace; font-size:.72rem; letter-spacing:.16em;
        text-transform:uppercase; color:#8FB39E;
    }
    .status {
        display:inline-flex; align-items:center; gap:7px;
        font-family:"Space Mono", monospace; font-size:.72rem; letter-spacing:.08em;
        padding:5px 10px; border-radius:999px; border:1px solid rgba(190,242,100,0.28);
        background:rgba(190,242,100,0.08); color:var(--signal);
    }
    .status.off { color:#FBBF77; border-color:rgba(251,191,119,0.3); background:rgba(251,191,119,0.08); }
    .led { width:8px; height:8px; border-radius:50%; background:var(--signal);
        box-shadow:0 0 0 0 rgba(190,242,100,0.7); animation:pulse 2s infinite; }
    .status.off .led { background:#FBBF77; animation:none; }
    @keyframes pulse { 0%{box-shadow:0 0 0 0 rgba(190,242,100,0.55);} 70%{box-shadow:0 0 0 7px rgba(190,242,100,0);} 100%{box-shadow:0 0 0 0 rgba(190,242,100,0);} }
    @media (prefers-reduced-motion: reduce){ .led{ animation:none; } }
    .rig h1 {
        font-size: 2.15rem !important; font-weight: 800 !important; line-height:1.04 !important;
        margin:0 !important; color:#F4FBF4; letter-spacing:-0.02em;
    }
    .rig h1 .accent { color:var(--signal); }
    .rig-sub { margin-top:8px; font-size:0.98rem; color:#B7CEBF; line-height:1.5; max-width:56ch; }
    .rig-sub b { color:#E7F6EA; font-weight:700; }
    .rig-meta { margin-top:14px; display:flex; flex-wrap:wrap; gap:7px; }
    .metachip {
        font-size:.76rem; color:#CFE5D5; background:rgba(255,255,255,0.06);
        border:1px solid rgba(255,255,255,0.09); border-radius:8px; padding:5px 9px;
    }
    .metachip b { color:var(--signal); font-weight:700; }

    /* ---------- section eyebrow ---------- */
    .eyebrow {
        display:flex; align-items:center; gap:10px; margin:26px 2px 12px 2px;
    }
    .eyebrow .num {
        font-family:"Space Mono", monospace; font-size:.8rem; font-weight:700;
        color:var(--leaf); background:#E7F4EA; border:1px solid #C9E7D2;
        border-radius:7px; padding:2px 8px;
    }
    .eyebrow .lab { font-size:1.04rem; font-weight:700; color:var(--ink); }
    .eyebrow .hint { font-size:.82rem; color:var(--muted); margin-left:auto; }

    /* ---------- cultivar taxonomy strip ---------- */
    .strip {
        display:flex; gap:8px; overflow-x:auto; padding:2px 2px 8px 2px;
        -webkit-overflow-scrolling:touch; scrollbar-width:none;
    }
    .strip::-webkit-scrollbar{ display:none; }
    .cv {
        flex:0 0 auto; display:flex; align-items:center; gap:9px;
        background:var(--paper); border:1px solid var(--line); border-radius:13px;
        padding:9px 13px 9px 11px; box-shadow:0 1px 2px rgba(16,40,30,0.04);
    }
    .cv .dot { width:12px; height:12px; border-radius:4px; box-shadow:0 0 0 3px rgba(0,0,0,0.04); }
    .cv .chip-id { font-size:.72rem; color:var(--muted); }
    .cv .en { font-size:.92rem; font-weight:700; color:var(--ink); text-transform:capitalize; }
    .cv .ko { font-size:.82rem; color:var(--muted); }

    /* ---------- upload zone ---------- */
    div[data-testid="stFileUploader"] section {
        border-radius: 18px;
        border: 1.5px dashed #B6D6C1;
        background: linear-gradient(180deg, #F6FBF7 0%, #FFFFFF 100%);
        padding: 14px;
        transition: border-color .15s ease, background .15s ease;
    }
    div[data-testid="stFileUploader"] section:hover { border-color: var(--leaf); background:#F1FAF3; }
    div[data-testid="stFileUploader"] section button {
        border-radius: 11px; font-weight:700; border:1px solid var(--line);
    }
    div[data-testid="stFileUploader"] label { font-weight:700; color:var(--ink); }

    /* ---------- primary button ---------- */
    .stButton > button {
        border-radius: 14px; font-size: 1.08rem; font-weight: 800; padding: 0.85rem 1rem;
        border:none; color:#06251A;
        background: linear-gradient(180deg, #C6F27A 0%, var(--signal) 45%, #A7E24A 100%);
        box-shadow: 0 12px 26px -14px rgba(120,180,40,0.8), inset 0 1px 0 rgba(255,255,255,0.5);
        transition: transform .06s ease, box-shadow .15s ease;
    }
    .stButton > button:hover { box-shadow: 0 16px 30px -14px rgba(120,180,40,0.9); }
    .stButton > button:active { transform: translateY(1px); }
    .stDownloadButton > button {
        border-radius: 12px; font-weight: 700; border:1px solid var(--line);
        background:var(--paper); color:var(--ink);
    }
    .stDownloadButton > button:hover { border-color:var(--leaf); color:var(--leaf-deep); }

    /* ---------- specimen result cards ---------- */
    .spec-card {
        position:relative; border:1px solid var(--line); border-radius:16px;
        padding:15px 16px 14px 18px; margin:11px 0; background:var(--paper);
        box-shadow: 0 3px 14px -8px rgba(16,40,30,0.16);
    }
    .spec-card::before{
        content:""; position:absolute; left:0; top:14px; bottom:14px; width:5px;
        border-radius:0 4px 4px 0; background:var(--accent);
    }
    .spec-top { display:flex; align-items:center; gap:12px; }
    .spec-id {
        flex:0 0 auto; min-width:34px; height:34px; border-radius:10px;
        display:flex; align-items:center; justify-content:center;
        font-size:.9rem; font-weight:700; color:#fff; background:var(--accent);
    }
    .spec-name { display:flex; flex-direction:column; line-height:1.15; }
    .spec-en { font-size:1.22rem; font-weight:800; color:var(--ink); text-transform:capitalize; letter-spacing:-0.01em; }
    .spec-ko { font-size:.86rem; color:var(--muted); margin-top:1px; }
    .spec-conf { margin-left:auto; font-size:1.5rem; font-weight:700; color:var(--ink); letter-spacing:-0.02em; text-align:right; }
    .spec-conf small { font-size:.62rem; color:var(--muted); font-weight:400; display:block; letter-spacing:.12em; margin-top:-2px; }

    .meter { margin:11px 0 4px 0; height:8px; border-radius:999px; background:#EEF2EF; overflow:hidden; }
    .meter-fill { height:100%; border-radius:999px; background:var(--accent); }

    .cand {
        margin:11px 0 4px 0; display:flex; align-items:center; gap:8px; flex-wrap:wrap;
        font-size:.9rem; color:#7A4A12; background:#FFF6E9;
        border:1px solid #F3D9AD; border-radius:11px; padding:8px 11px;
    }
    .cand-tag { font-family:"Space Mono", monospace; font-size:.68rem; font-weight:700; letter-spacing:.06em;
        text-transform:uppercase; color:#B4720C; background:#FBE7C4; border-radius:6px; padding:2px 7px; }
    .cand b { color:#5C3A0B; text-transform:capitalize; }
    .cand-conf { margin-left:auto; font-weight:700; color:#7A4A12; }

    .traits { display:grid; grid-template-columns:1fr 1fr; gap:8px 10px; margin-top:13px; }
    .trait { background:#F7FAF8; border:1px solid var(--line); border-radius:10px; padding:8px 11px; }
    .trait .tk { display:block; font-size:.72rem; color:var(--muted); letter-spacing:.02em; margin-bottom:2px; }
    .trait .tv { font-size:1.02rem; font-weight:700; color:var(--ink); }
    .trait .tu { font-size:.74rem; color:var(--muted); font-weight:400; margin-left:2px; }

    .empty {
        border:1.5px dashed var(--line); border-radius:16px; padding:26px 18px;
        text-align:center; color:var(--muted); background:#FAFCFB; line-height:1.6;
    }
    .empty .big { font-size:1.05rem; font-weight:700; color:var(--ink); margin-bottom:4px; }
    .empty b { color:var(--leaf-deep); }

    .resulthead { display:flex; align-items:baseline; gap:10px; margin:6px 2px 2px 2px; }
    .resulthead .t { font-size:1.15rem; font-weight:800; color:var(--ink); }
    .resulthead .c { font-family:"Space Mono", monospace; font-size:.76rem; color:var(--muted); margin-left:auto; }

    .footnote { text-align:center; color:var(--muted); font-size:.8rem; margin-top:22px; padding-top:14px; border-top:1px solid var(--line); }
    .footnote .mono { color:var(--ink); }

    /* sidebar polish */
    [data-testid="stSidebar"] { min-width: 300px; background:#FAFCFB; border-right:1px solid var(--line); }
    [data-testid="stSidebar"] h2 { font-size:.82rem !important; letter-spacing:.12em; text-transform:uppercase; color:var(--muted) !important; }

    /* ---------- mobile ---------- */
    @media (max-width: 640px) {
        .block-container { padding-left:0.6rem; padding-right:0.6rem; }
        .rig { padding:17px 16px 15px 16px; border-radius:19px; }
        .rig h1 { font-size:1.72rem !important; }
        .rig-sub { font-size:0.9rem; }
        .spec-en { font-size:1.12rem; }
        .spec-conf { font-size:1.32rem; }
        .traits { gap:7px; }
    }
"""


def _minify_css(css: str) -> str:
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)   # strip comments
    css = re.sub(r"\s+", " ", css)                      # collapse whitespace/newlines
    css = re.sub(r"\s*([{}:;,])\s*", r"\1", css)      # tighten around punctuation
    return css.strip()


st.markdown(
    "<style>" + _FONT_IMPORTS + _minify_css(_APP_CSS) + "</style>",
    unsafe_allow_html=True,
)


def cultivar_strip_html() -> str:
    cells = []
    for i, name in enumerate(CLASS_NAMES):
        cells.append(
            f'<div class="cv"><span class="dot" style="background:{hex_of(name)}"></span>'
            f'<span class="chip-id">{i}</span>'
            f'<span class="en">{name}</span><span class="ko">{CLASS_KO[name]}</span></div>'
        )
    return '<div class="strip">' + "".join(cells) + "</div>"

# ------------------------------------------------------------
# Utility functions
# ------------------------------------------------------------
def pil_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def get_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = []
    if bold:
        candidates += [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
        ]
    candidates += [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> Tuple[int, int]:
    box = draw.textbbox((0, 0), text, font=font)
    return box[2] - box[0], box[3] - box[1]


def luminance(rgb: Tuple[int, int, int]) -> float:
    r, g, b = rgb
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def readable_text_color(rgb: Tuple[int, int, int]) -> Tuple[int, int, int]:
    return (255, 255, 255) if luminance(rgb) < 150 else (15, 23, 42)


def box_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


@st.cache_resource(show_spinner=False)
def load_model_from_path(model_path: str) -> YOLO:
    return YOLO(model_path)


@st.cache_resource(show_spinner=False)
def load_model_from_bytes(model_bytes: bytes) -> YOLO:
    tmp_dir = Path(tempfile.gettempdir()) / "basil_ai_breeder"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = tmp_dir / "uploaded_basil_best.pt"
    tmp_path.write_bytes(model_bytes)
    return YOLO(str(tmp_path))


def get_model(uploaded_model, prefer_uploaded: bool = False) -> Optional[YOLO]:
    """Load the active YOLO model.

    prefer_uploaded=True restores the model-replacement workflow: the uploaded
    .pt file is used even when models/basil_best.pt exists in the repository.
    """
    if prefer_uploaded:
        if uploaded_model is not None:
            return load_model_from_bytes(uploaded_model.getvalue())
        return None

    default_model_path = find_default_model_path()
    if default_model_path is not None:
        return load_model_from_path(str(default_model_path))
    if uploaded_model is not None:
        return load_model_from_bytes(uploaded_model.getvalue())
    return None


def parse_predictions(result, image_w: int, image_h: int) -> List[Dict]:
    detections: List[Dict] = []
    if result.boxes is None or len(result.boxes) == 0:
        return detections
    xyxy = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()
    clss = result.boxes.cls.cpu().numpy().astype(int)
    for idx, (box, conf, cls_id) in enumerate(zip(xyxy, confs, clss)):
        if cls_id < 0 or cls_id >= len(CLASS_NAMES):
            continue
        x1, y1, x2, y2 = [float(v) for v in box]
        x1 = max(0.0, min(float(image_w), x1))
        x2 = max(0.0, min(float(image_w), x2))
        y1 = max(0.0, min(float(image_h), y1))
        y2 = max(0.0, min(float(image_h), y2))
        if x2 <= x1 or y2 <= y1:
            continue
        label = CLASS_NAMES[int(cls_id)]
        width = x2 - x1
        height = y2 - y1
        detections.append(
            {
                "raw_id": idx,
                "class_id": int(cls_id),
                "label": label,
                "label_ko": CLASS_KO.get(label, label),
                "confidence": float(conf),
                "box": (x1, y1, x2, y2),
                "width_px": width,
                "height_px": height,
                "area_px2": width * height,
                "relative_area_pct": (width * height) / (image_w * image_h) * 100.0,
                "height_width_ratio": height / width if width > 0 else np.nan,
            }
        )
    return detections


def select_primary_detections(
    detections: List[Dict],
    min_conf: float,
    nms_iou: float,
    max_det: int,
) -> List[Dict]:
    candidates = [d for d in detections if d["confidence"] >= min_conf]
    candidates = sorted(candidates, key=lambda d: d["confidence"], reverse=True)
    selected: List[Dict] = []
    for det in candidates:
        if all(box_iou(det["box"], kept["box"]) < nms_iou for kept in selected):
            selected.append(det.copy())
        if len(selected) >= max_det:
            break
    selected = sorted(selected, key=lambda d: (d["box"][1], d["box"][0]))
    for i, det in enumerate(selected, start=1):
        det["det_id"] = i
    return selected


def attach_second_candidates(
    primary: List[Dict],
    all_detections: List[Dict],
    uncertain_threshold: float,
    alt_iou: float,
) -> List[Dict]:
    for det in primary:
        det["candidate2_label"] = ""
        det["candidate2_label_ko"] = ""
        det["candidate2_confidence"] = np.nan
        if det["confidence"] > uncertain_threshold:
            continue
        alternatives = []
        for other in all_detections:
            if other["class_id"] == det["class_id"]:
                continue
            if box_iou(det["box"], other["box"]) >= alt_iou:
                alternatives.append(other)
        if alternatives:
            best_alt = sorted(alternatives, key=lambda d: d["confidence"], reverse=True)[0]
            det["candidate2_label"] = best_alt["label"]
            det["candidate2_label_ko"] = best_alt["label_ko"]
            det["candidate2_confidence"] = best_alt["confidence"]
    return primary


def detection_table(detections: List[Dict]) -> pd.DataFrame:
    rows = []
    for det in detections:
        rows.append(
            {
                "#": det["det_id"],
                "prediction": det["label"],
                "korean": det["label_ko"],
                "confidence": round(det["confidence"], 3),
                "candidate_2": det.get("candidate2_label", ""),
                "candidate_2_conf": "" if pd.isna(det.get("candidate2_confidence", np.nan)) else round(float(det["candidate2_confidence"]), 3),
                "width_px": round(det["width_px"], 1),
                "height_px": round(det["height_px"], 1),
                "box_area_pct": round(det["relative_area_pct"], 3),
                "height_width_ratio": round(det["height_width_ratio"], 3),
            }
        )
    return pd.DataFrame(rows)



def draw_detection_image(
    image: Image.Image,
    detections: List[Dict],
    display_width: int = 960,
    label_font_px: int = 64,
    second_font_px: int = 44,
    line_px: int = 8,
) -> Image.Image:
    """Resize the output canvas first, then draw annotations.

    YOLO inference is still performed on the original image for accuracy.
    This function creates a smaller mobile-readable display image and scales
    the boxes onto that image before drawing large labels.
    """
    image = image.convert("RGB")
    original_w, original_h = image.size
    target_w = max(480, int(display_width))
    scale = target_w / float(original_w)
    target_h = max(1, int(round(original_h * scale)))
    canvas = image.resize((target_w, target_h), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(canvas)

    # Absolute pixel sizes on the resized canvas. These are intentionally large
    # so that labels remain readable after Streamlit scales the image on phones.
    label_font_size = int(max(28, min(140, label_font_px)))
    small_font_size = int(max(22, min(110, second_font_px)))
    font_label = get_font(label_font_size, bold=True)
    font_small = get_font(small_font_size, bold=True)
    line_w = int(max(4, min(28, line_px)))
    pad_x = int(max(10, label_font_size * 0.34))
    pad_y = int(max(7, label_font_size * 0.22))

    occupied_tags: List[Tuple[int, int, int, int]] = []

    def overlaps(rect: Tuple[int, int, int, int]) -> bool:
        x1, y1, x2, y2 = rect
        for ox1, oy1, ox2, oy2 in occupied_tags:
            if not (x2 < ox1 or ox2 < x1 or y2 < oy1 or oy2 < y1):
                return True
        return False

    def clamp_rect(x: int, y: int, ww: int, hh: int) -> Tuple[int, int, int, int]:
        x = max(0, min(x, target_w - ww))
        y = max(0, min(y, target_h - hh))
        return (x, y, x + ww, y + hh)

    for det in detections:
        ox1, oy1, ox2, oy2 = det["box"]
        x1, y1, x2, y2 = [int(round(v * scale)) for v in (ox1, oy1, ox2, oy2)]
        label = det["label"]
        color = CLASS_COLORS.get(label, (20, 20, 20))
        text_color = readable_text_color(color)

        draw.rectangle((x1, y1, x2, y2), outline=color, width=line_w)
        dot_r = max(line_w * 2, label_font_size // 3)
        draw.ellipse((x1 - dot_r, y1 - dot_r, x1 + dot_r, y1 + dot_r), fill=color)

        label_text = f"{det['det_id']} {label} {det['confidence']:.2f}"
        tw, th = text_size(draw, label_text, font_label)
        tag_w = tw + 2 * pad_x
        tag_h = th + 2 * pad_y

        candidate_positions = [
            (x1, y1 - tag_h - line_w),
            (x1, y2 + line_w),
            (x1 + line_w, y1 + line_w),
            (x1 + line_w, max(0, y2 - tag_h - line_w)),
            (x2 - tag_w, y1 - tag_h - line_w),
            (x2 - tag_w, y2 + line_w),
        ]
        best_rect = None
        for tx, ty in candidate_positions:
            rect = clamp_rect(tx, ty, tag_w, tag_h)
            if not overlaps(rect):
                best_rect = rect
                break
        if best_rect is None:
            best_rect = clamp_rect(x1, y1, tag_w, tag_h)

        tx1, ty1, tx2, ty2 = best_rect
        occupied_tags.append(best_rect)
        radius = int(max(12, tag_h * 0.20))
        draw.rounded_rectangle(best_rect, radius=radius, fill=color, outline=(255, 255, 255), width=max(3, line_w // 2))
        draw.text((tx1 + pad_x, ty1 + pad_y - int(label_font_size * 0.08)), label_text, fill=text_color, font=font_label)

        if det.get("candidate2_label"):
            cand_text = f"2nd {det['candidate2_label']} {det['candidate2_confidence']:.2f}"
            cpad_x = int(max(9, small_font_size * 0.30))
            cpad_y = int(max(6, small_font_size * 0.18))
            cw, ch = text_size(draw, cand_text, font_small)
            ctag_w = cw + 2 * cpad_x
            ctag_h = ch + 2 * cpad_y
            cand_positions = [
                (tx1, ty2 + line_w),
                (x1, y2 + line_w),
                (x1, y1 - ctag_h - line_w),
                (x2 - ctag_w, y1),
            ]
            cand_rect = None
            for cx, cy in cand_positions:
                rect = clamp_rect(cx, cy, ctag_w, ctag_h)
                if not overlaps(rect):
                    cand_rect = rect
                    break
            if cand_rect is not None:
                cx1, cy1, cx2, cy2 = cand_rect
                occupied_tags.append(cand_rect)
                draw.rounded_rectangle(
                    cand_rect,
                    radius=max(8, ctag_h // 5),
                    fill=(255, 246, 230),
                    outline=(255, 165, 40),
                    width=max(3, line_w // 2),
                )
                draw.text((cx1 + cpad_x, cy1 + cpad_y - int(small_font_size * 0.08)), cand_text, fill=(120, 55, 0), font=font_small)

    return canvas

def result_cards_html(detections: List[Dict]) -> str:
    if not detections:
        return (
            '<div class="empty"><div class="big">아직 탐지된 잎이 없습니다</div>'
            '박스가 없다면 사이드바에서 <b>Display confidence</b>를 낮추거나 다른 사진으로 다시 판독하세요.</div>'
        )
    parts = []
    for det in detections:
        label = det["label"]
        accent = hex_of(label)
        conf = det["confidence"]
        pct = max(2.0, min(100.0, conf * 100.0))
        candidate = ""
        if det.get("candidate2_label"):
            candidate = (
                f'<div class="cand"><span class="cand-tag">후보 2</span>'
                f'<b>{det["candidate2_label"]}</b> · {det["candidate2_label_ko"]}'
                f'<span class="cand-conf mono">{det["candidate2_confidence"]:.2f}</span></div>'
            )
        parts.append(
            f'''
            <div class="spec-card" style="--accent:{accent};">
              <div class="spec-top">
                <div class="spec-id">{det["det_id"]:02d}</div>
                <div class="spec-name">
                  <span class="spec-en">{label}</span>
                  <span class="spec-ko">{det["label_ko"]}</span>
                </div>
                <div class="spec-conf">{conf:.2f}<small>CONFIDENCE</small></div>
              </div>
              <div class="meter"><div class="meter-fill" style="width:{pct:.1f}%;"></div></div>
              {candidate}
              <div class="traits">
                <div class="trait"><span class="tk">폭 · width</span><span class="tv mono">{det["width_px"]:.0f}<span class="tu">px</span></span></div>
                <div class="trait"><span class="tk">길이 · length</span><span class="tv mono">{det["height_px"]:.0f}<span class="tu">px</span></span></div>
                <div class="trait"><span class="tk">박스 면적</span><span class="tv mono">{det["relative_area_pct"]:.2f}<span class="tu">%</span></span></div>
                <div class="trait"><span class="tk">길이 / 폭</span><span class="tv mono">{det["height_width_ratio"]:.2f}</span></div>
              </div>
            </div>
            '''
        )
    html = "\n".join(parts)
    return "\n".join(ln for ln in html.splitlines() if ln.strip())


def run_yolo_inference(
    model: YOLO,
    image: Image.Image,
    imgsz: int,
    raw_conf: float,
    display_conf: float,
    iou: float,
    max_det: int,
    nms_iou: float,
    alt_iou: float,
    uncertain_threshold: float,
    augment: bool,
    display_width: int,
    label_font_px: int,
    second_font_px: int,
    line_px: int,
) -> Tuple[Image.Image, pd.DataFrame, List[Dict]]:
    np_image = np.array(image.convert("RGB"))
    result = model.predict(
        source=np_image,
        imgsz=imgsz,
        conf=raw_conf,
        iou=iou,
        max_det=max_det,
        augment=augment,
        agnostic_nms=False,
        verbose=False,
    )[0]
    all_dets = parse_predictions(result, image.size[0], image.size[1])
    primary = select_primary_detections(all_dets, display_conf, nms_iou, max_det)
    primary = attach_second_candidates(primary, all_dets, uncertain_threshold, alt_iou)
    annotated = draw_detection_image(
        image,
        primary,
        display_width=display_width,
        label_font_px=label_font_px,
        second_font_px=second_font_px,
        line_px=line_px,
    )
    df = detection_table(primary)
    return annotated, df, primary

# ------------------------------------------------------------
# Sidebar settings
# ------------------------------------------------------------
with st.sidebar:
    st.header("Model")
    uploaded_model = None
    default_model_path = find_default_model_path()

    model_modes = []
    if default_model_path is not None:
        model_modes.append("기본 모델 사용")
    model_modes.append("다른 .pt 모델 업로드")

    model_mode = st.radio(
        "사용할 YOLO 모델",
        model_modes,
        index=0,
        horizontal=False,
        key="model_mode",
    )

    if default_model_path is not None:
        st.success(f"기본 모델: {default_model_path.as_posix()}")
    else:
        st.info("기본 모델을 자동으로 찾지 못했습니다. .pt 모델을 직접 업로드하세요.")

    if model_mode == "다른 .pt 모델 업로드":
        uploaded_model = st.file_uploader(
            "교체할 YOLO 모델(.pt)을 업로드하세요",
            type=["pt"],
            key="model_file",
            help="업로드한 모델은 이 세션에서 우선 사용됩니다. GitHub repo의 기본 모델 파일은 바뀌지 않습니다.",
        )
        if uploaded_model is not None:
            st.success(f"업로드 모델: {uploaded_model.name}")
        else:
            st.warning("업로드 모델을 선택하면 .pt 파일을 먼저 올려야 판독할 수 있습니다.")
    else:
        if default_model_path is None:
            uploaded_model = st.file_uploader(
                "YOLO 모델(.pt)을 업로드하세요",
                type=["pt"],
                key="model_file_fallback",
            )
        else:
            st.caption("다른 모델을 시험하려면 위에서 '다른 .pt 모델 업로드'를 선택하세요.")

    with st.expander("Model search paths", expanded=False):
        for path in model_candidates():
            st.code(path.as_posix())

    st.header("Detection")
    imgsz = st.select_slider("Image size", options=[640, 768, 960, 1024, 1280], value=1280)
    display_conf = st.slider("Display confidence", 0.01, 0.90, 0.10, 0.01)
    raw_conf = st.slider("Candidate search confidence", 0.01, 0.20, 0.01, 0.01)
    uncertain_threshold = st.slider("Show candidate 2 when confidence ≤", 0.30, 0.90, 0.60, 0.05)
    iou = st.slider("YOLO IoU", 0.20, 0.90, 0.45, 0.05)
    nms_iou = st.slider("Object merge IoU", 0.20, 0.90, 0.35, 0.05)
    alt_iou = st.slider("Candidate 2 overlap IoU", 0.20, 0.90, 0.50, 0.05)
    max_det = st.slider("Max detections", 1, 30, 12, 1)
    augment = st.toggle("Test-time augmentation", value=True)
    st.header("Display")
    display_width = st.select_slider("Annotated image width", options=[640, 800, 960, 1080, 1200], value=960)
    label_font_px = st.slider("Label font size", 32, 100, 68, 2)
    second_font_px = st.slider("Candidate 2 font size", 24, 80, 48, 2)
    line_px = st.slider("Box line thickness", 4, 18, 8, 1)

prefer_uploaded_model = st.session_state.get("model_mode") == "다른 .pt 모델 업로드"
model = get_model(uploaded_model, prefer_uploaded=prefer_uploaded_model)

# ------------------------------------------------------------
# Instrument header
# ------------------------------------------------------------
model_ready = model is not None
status_cls = "status" if model_ready else "status off"
status_txt = "MODEL READY" if model_ready else "MODEL MISSING"

st.markdown(
    f"""
    <div class="rig">
      <div class="rig-top">
        <span class="rig-tag">YOLO · phenotype readout</span>
        <span class="{status_cls}"><span class="led"></span>{status_txt}</span>
      </div>
      <h1>낼씨샘 AI Basil <span class="accent">Breeder</span></h1>
      <div class="rig-sub">바질 잎 사진을 판독해 품종을 예측하고, 확신도와 표현형 수치를 함께 보여줍니다.
      <b>AI</b>가 추출한 표현형 데이터는 좋은 부모를 고르고 후대를 선발하는 <b>AI-assisted breeding</b>의 출발점이 됩니다.</div>
      <div class="rig-meta">
        <span class="metachip">품종 <b>6</b></span>
        <span class="metachip">기후적응 육종 실습</span>
        <span class="metachip">표현형 → 데이터</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------
# Cultivar taxonomy strip
# ------------------------------------------------------------
st.markdown(
    '<div class="eyebrow"><span class="lab">판독 가능한 품종</span>'
    '<span class="hint">좌우로 넘겨보세요</span></div>',
    unsafe_allow_html=True,
)
st.markdown(cultivar_strip_html(), unsafe_allow_html=True)

# ------------------------------------------------------------
# Step 01 · Upload
# ------------------------------------------------------------
st.markdown(
    '<div class="eyebrow"><span class="num">01</span><span class="lab">사진 업로드</span>'
    '<span class="hint">jpg · png · webp</span></div>',
    unsafe_allow_html=True,
)
uploaded_image = st.file_uploader(
    "바질 잎 사진을 올리세요",
    type=["jpg", "jpeg", "png", "webp"],
    key="image_file",
    label_visibility="collapsed",
)

# --- Mobile fix: broaden the file picker's accept filter to image/* ---
# Streamlit emits an extension-based accept (".jpg,.png,...") which makes many
# Android file managers grey out (hide) images in internal storage. Rewriting
# the image uploader's accept to the "image/*" MIME wildcard lets the phone's
# Files / internal-storage browser show and select all images. We only touch
# the image uploader (its accept lists image extensions), never the .pt uploader.
components.html(
    """
    <script>
    (function () {
      try {
        const doc = window.parent.document;
        const fix = () => {
          doc.querySelectorAll('input[type="file"]').forEach((inp) => {
            const acc = (inp.getAttribute('accept') || '').toLowerCase();
            const isImage = ['jpg', 'jpeg', 'png', 'webp'].some((e) => acc.includes(e));
            if (isImage && inp.getAttribute('accept') !== 'image/*') {
              inp.setAttribute('accept', 'image/*');
              inp.removeAttribute('capture');   // don't force the camera on Android
            }
          });
        };
        fix();
        const obs = new MutationObserver(fix);
        obs.observe(doc.body, { childList: true, subtree: true });
        window.addEventListener('focus', fix);
      } catch (e) {
        /* If the browser blocks parent access, the default picker still works. */
      }
    })();
    </script>
    """,
    height=0,
)

if uploaded_image is not None:
    input_image = Image.open(uploaded_image).convert("RGB")
    with st.expander("업로드한 사진 보기", expanded=False):
        st.image(input_image, use_container_width=True)
else:
    input_image = None
    st.markdown(
        '<div class="empty"><div class="big">사진을 올리면 판독 버튼이 열립니다</div>'
        '한 장에 잎이 여러 개 있어도 됩니다. 밝고 초점이 맞은 사진일수록 잘 탐지됩니다.</div>',
        unsafe_allow_html=True,
    )

# ------------------------------------------------------------
# Step 02 · Detect
# ------------------------------------------------------------
if not model_ready:
    st.markdown(
        '<div class="eyebrow"><span class="num">02</span><span class="lab">AI 판독</span></div>',
        unsafe_allow_html=True,
    )
    st.warning("학습된 YOLO 모델(.pt)을 찾지 못했습니다. 사이드바의 Model search paths를 확인하거나 .pt 파일을 직접 업로드하세요.")
elif input_image is not None:
    st.markdown(
        '<div class="eyebrow"><span class="num">02</span><span class="lab">AI 판독</span>'
        '<span class="hint">원본에서 추론 · 결과는 확대 표시</span></div>',
        unsafe_allow_html=True,
    )
    if st.button("AI 판독 실행", type="primary", use_container_width=True):
        with st.spinner("바질 잎을 탐지하는 중..."):
            annotated, df, primary = run_yolo_inference(
                model=model,
                image=input_image,
                imgsz=imgsz,
                raw_conf=raw_conf,
                display_conf=display_conf,
                iou=iou,
                max_det=max_det,
                nms_iou=nms_iou,
                alt_iou=alt_iou,
                uncertain_threshold=uncertain_threshold,
                augment=augment,
                display_width=display_width,
                label_font_px=label_font_px,
                second_font_px=second_font_px,
                line_px=line_px,
            )
        st.session_state["annotated"] = annotated
        st.session_state["detections_df"] = df
        st.session_state["detections"] = primary
        st.session_state["input_name"] = uploaded_image.name

# ------------------------------------------------------------
# Step 03 · Read the result
# ------------------------------------------------------------
if "annotated" in st.session_state:
    dets = st.session_state["detections"]
    st.markdown(
        f'<div class="eyebrow"><span class="num">03</span><span class="lab">판독 결과</span>'
        f'<span class="hint">탐지 {len(dets)}개</span></div>',
        unsafe_allow_html=True,
    )
    st.image(st.session_state["annotated"], use_container_width=True)

    st.markdown('<div class="resulthead"><span class="t">잎별 판독 카드</span>'
                '<span class="c">confidence = 확신도, 정답률 아님</span></div>',
                unsafe_allow_html=True)
    st.markdown(result_cards_html(dets), unsafe_allow_html=True)

    df = st.session_state["detections_df"]
    with st.expander("표 데이터 보기"):
        if len(df) > 0:
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.info("현재 임계값에서 탐지된 잎이 없습니다.")

    png_bytes = pil_to_png_bytes(st.session_state["annotated"])
    csv_bytes = df.to_csv(index=False).encode("utf-8-sig")
    col_a, col_b = st.columns(2)
    with col_a:
        st.download_button(
            "PNG 다운로드",
            data=png_bytes,
            file_name="basil_detection_result.png",
            mime="image/png",
            use_container_width=True,
        )
    with col_b:
        st.download_button(
            "CSV 다운로드",
            data=csv_bytes,
            file_name="basil_detection_traits.csv",
            mime="text/csv",
            use_container_width=True,
        )

st.markdown(
    '<div class="footnote">품종 순서 · '
    '<span class="mono">0 cinnamon · 1 lemon · 2 opal · 3 spicy · 4 sweet · 5 thai</span></div>',
    unsafe_allow_html=True,
)
