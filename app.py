"""trafficlens_app.py - TrafficLens interface made with Streamlit, pandas, numpy and OpenCV.
Uses the teammate's files (analysis.py, database.py, detector.py) WITHOUT changing them.
"""
import base64
import datetime as dt
import html
import io
import os
import sqlite3
from collections import Counter

import cv2
import numpy as np
import pandas as pd
import streamlit as st

import analysis as an
import database as db
import demo_data
import detector as dtc
from fast_detector import FastDetector

st.set_page_config(page_title="TrafficLens", page_icon="🚦", layout="wide")
db.init_db()

# ------------------------------------------------------------ settings
MODELS = ["yolov8m.pt", "yolov8m-obb.pt"]   # normal model + drone model (faster: yolov8s.pt, yolov8s-obb.pt)
CONF = 0.20          # lower = finds more vehicles
IMGSZ = 1280         # bigger = finds small vehicles, but slower
TILES = 2            # 1 = off, 2 = 2x2 pieces, 3 = 3x3 pieces
CAREFUL = False      # True = slower, finds more
LOW, HIGH = 7, 15    # up to 7 = Light, up to 15 = Moderate, more = Heavy

STATUS = {"Low": "Light", "Medium": "Moderate", "High": "Heavy"}

# ------------------------------------------------------------ design (CSS)
st.markdown("""<style>
.stApp{background:linear-gradient(100deg,#fbeee9 0,#f3f1f6 14%,#eef1f8 100%);color:#0f172a}
header[data-testid="stHeader"],footer,#MainMenu{display:none}
.block-container{max-width:1120px;background:#f4f5fa;border:1px solid #e3e6ee;border-radius:16px;margin-top:20px;padding:22px !important}
div[data-testid="stVerticalBlockBorderWrapper"]{background:#fff;border:1px solid #e5e8f0 !important;border-radius:14px;padding:6px 8px}
[data-testid="stMarkdownContainer"] p,[data-testid="stWidgetLabel"] p,label,
[data-testid="stExpander"] summary,[data-testid="stExpander"] summary p,[data-testid="stExpander"] summary span,
[data-testid="stProgress"] p,[data-testid="stFileUploaderFile"],[data-testid="stFileUploaderFile"] *,
[data-testid="stSpinner"] *{color:#0f172a}
[data-testid="stExpander"]{background:#fff;border:1px solid #e5e8f0;border-radius:10px}
[data-testid="stExpander"] svg{fill:#0f172a;color:#0f172a}
[data-baseweb="input"],[data-baseweb="base-input"],[data-baseweb="input"] input,[data-baseweb="select"] > div{background:#fff !important;color:#0f172a !important;-webkit-text-fill-color:#0f172a}
[data-testid="stFileUploaderDropzone"] button{background:#fff;color:#0f172a;border:1px solid #cbd2e0}
[data-testid="stFileUploaderDropzone"] button p{color:#0f172a}
.h2{font-size:15px;font-weight:700;color:#0f172a;margin:0 0 6px}
.brand{display:flex;align-items:center;gap:12px}
.logo{width:38px;height:38px;border-radius:10px;background:#0f172a;display:grid;place-items:center}
.logo svg{width:20px;height:20px}
.brand b{display:block;font-size:17px;line-height:1.2;color:#0f172a}
.brand span{font-size:12px;color:#475569}
a.outline,.st-key-export button{background:#fff !important;border:1.5px solid #0f172a !important;border-radius:10px !important;padding:8px 16px !important;font-size:13px !important;font-weight:600 !important;color:#0f172a !important;text-decoration:none;display:inline-block;white-space:nowrap}
.st-key-export button p{color:#0f172a;font-weight:600;font-size:13px}
.steps{display:flex;align-items:center;gap:12px;padding:11px 16px;margin:6px 0 14px;border-radius:12px;background:#fff;border:1px solid #e5e8f0}
.step{display:flex;align-items:center;gap:8px;font-size:13px;font-weight:600;color:#475569}
.step.active{color:#0f172a}
.dot{width:22px;height:22px;border-radius:50%;display:grid;place-items:center;font-size:12px;font-weight:700;background:#e5e7eb;color:#475569}
.step.done .dot{background:#166534;color:#fff}
.step.active .dot{background:#1d4ed8;color:#fff}
.line{flex:0 0 44px;height:1px;background:#cfd5e2}
[data-testid="stFileUploaderDropzone"]{border:1.5px dashed #c5cde0;background:#f8f9fc;border-radius:12px;padding:26px 12px;justify-content:center;flex-direction:column;text-align:center}
[data-testid="stFileUploaderDropzoneInstructions"]{justify-content:center}
[data-testid="stFileUploaderDropzoneInstructions"] > div{display:none}
[data-testid="stFileUploaderDropzoneInstructions"]::before{content:"Drop images here";font-weight:700;font-size:14px;display:block;text-align:center;color:#0f172a}
[data-testid="stFileUploaderDropzoneInstructions"]::after{content:"JPG or PNG, up to 10 MB each";color:#475569;font-size:12px;display:block;text-align:center}
.st-key-thumbs img{height:56px;width:100%;object-fit:cover;border-radius:8px}
.st-key-thumbs button{width:100%;border-radius:8px;padding:4px 6px;min-height:0;background:#fff !important;border:1px solid #e5e8f0 !important}
.st-key-thumbs button p{color:#0f172a !important;font-size:11px;font-weight:600}
.st-key-thumbs button[kind="primary"],.st-key-thumbs button[data-testid="stBaseButton-primary"]{border:2px solid #1d4ed8 !important}
.st-key-run button,.st-key-save button{width:100%;height:44px;border:0 !important;border-radius:10px;color:#fff}
.st-key-run button{background:#0f172a !important}
.st-key-save button{background:#1d4ed8 !important}
.st-key-run button:disabled,.st-key-save button:disabled{opacity:.45;color:#fff !important}
.st-key-run button p,.st-key-save button p{color:#fff !important;font-weight:700;font-size:14px}
.rhead{display:flex;justify-content:space-between;align-items:center;margin-bottom:10px}
.tag{background:#e8eefc;color:#3b4a73;border-radius:999px;padding:4px 10px;font-size:11px;font-weight:600}
.st-key-viewer{background:#334155;border-radius:12px;height:230px;min-height:230px;display:flex;align-items:center;justify-content:center;overflow:hidden}
.st-key-viewer img{max-height:230px;width:100%;object-fit:contain;border-radius:0}
.ph{color:#cbd5e1;font-size:13px;text-align:center;padding:10px}
.chips{display:flex;gap:8px;flex-wrap:wrap;margin:12px 0 4px}
.chip{background:#eef0f5;border-radius:8px;padding:7px 12px;font-size:12px;font-weight:600;color:#0f172a}
.chip.total{background:#0f172a;color:#fff}
.chip.acc{background:#dcfce7;color:#166534}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:16px 0}
.stat{padding:14px 16px;border-radius:12px;background:#fff;border:1px solid #e5e8f0;color:#0f172a}
.stat small{display:block;font-size:12px;color:#475569;margin-bottom:4px}
.stat b{font-size:28px;font-weight:700;letter-spacing:-.5px}
.stat.s-light{background:#dcfce7;border-color:#bbf7d0;color:#166534}
.stat.s-moderate{background:#fef3c7;border-color:#fde68a;color:#92400e}
.stat.s-heavy{background:#fee2e2;border-color:#fecaca;color:#991b1b}
.stat[class*="s-"] small{color:inherit}
.cell{font-size:13px;color:#0f172a;margin-bottom:1rem}
.cell.hd{font-weight:500;color:#475569}
.cell.im{font-weight:700}
.li{line-height:26px;font-size:13px;color:#0f172a}
.li:last-child{margin-bottom:1rem}
.st-key-sample,.st-key-unsample{margin-bottom:8px}
.st-key-rechead{border-bottom:1px solid #d9deea;padding:4px 0 6px}
[class*="st-key-row"]{border-bottom:1px solid #eef0f5;padding:4px 0}
.st-key-sample button,.st-key-unsample button{background:#fff !important;border:1.5px solid #0f172a !important;border-radius:10px !important;padding:6px 14px !important;min-height:0}
.st-key-sample button p,.st-key-unsample button p{color:#0f172a !important;font-weight:600;font-size:13px}
[class*="st-key-del"] button{background:#fff !important;border:1px solid #fecaca !important;border-radius:8px;min-height:0;padding:2px 10px;width:100%}
[class*="st-key-del"] button:hover{background:#fee2e2 !important}
[class*="st-key-del"] button p{color:#991b1b !important;font-size:12px;font-weight:600}
.badge{display:inline-block;padding:3px 10px;border-radius:999px;font-size:11px;font-weight:600}
.b-light{background:#dcfce7;color:#166534}
.b-moderate{background:#fef3c7;color:#92400e}
.b-heavy{background:#fee2e2;color:#991b1b}
.empty{color:#475569;text-align:center;padding:20px 0;font-size:13px}
/* ===== responsive / mobile ===== */
html{-webkit-text-size-adjust:100%}
.stApp{overflow-x:hidden}
.block-container{width:100%}
.brand>div:last-child{min-width:0}
.brand span{display:block}
.steps{overflow:hidden}
.step{white-space:nowrap}
.line{flex:1 1 20px;min-width:12px;max-width:60px}
.stat b{font-size:clamp(20px,5.5vw,28px);word-break:break-word}
.st-key-thumbs button p{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.st-key-thumbs [data-testid="stHorizontalBlock"]{flex-wrap:nowrap !important;gap:8px}
.st-key-thumbs [data-testid="stColumn"],.st-key-thumbs [data-testid="column"]{min-width:0 !important;flex:1 1 0 !important}
.st-key-run button,.st-key-save button{min-height:46px}
.st-key-export button,a.outline{text-align:center}

/* records as responsive rows */
.rec-head,.rec{display:grid;grid-template-columns:2.2fr .9fr 2.6fr 1.1fr 1.2fr;gap:10px;align-items:center}
.rec-head{padding:6px 2px;border-bottom:1px solid #d9deea;font-size:12px;font-weight:600;color:#475569}
.rec{font-size:13px;color:#0f172a;padding:6px 2px}
.rec .nm{font-weight:700;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.rec .vt{display:flex;flex-wrap:wrap;gap:5px}
.rec .vt span{background:#eef0f5;border-radius:6px;padding:2px 8px;font-size:12px;font-weight:600}
.rec .lb{display:none}
[class*="st-key-row"] [data-testid="stHorizontalBlock"]{flex-wrap:nowrap !important;gap:8px;align-items:center}
[class*="st-key-row"] [data-testid="stColumn"],[class*="st-key-row"] [data-testid="column"]{min-width:0 !important}
[class*="st-key-row"] [data-testid="stColumn"]:first-child,[class*="st-key-row"] [data-testid="column"]:first-child{flex:1 1 auto !important;width:auto !important}
[class*="st-key-row"] [data-testid="stColumn"]:last-child,[class*="st-key-row"] [data-testid="column"]:last-child{flex:0 0 76px !important;width:76px !important}
.scroll-x{overflow-x:auto;-webkit-overflow-scrolling:touch}
.scroll-x img{display:block;width:100%;min-width:620px;height:auto}
.hint{display:none;font-size:11px;color:#64748b;margin:2px 0 4px}

/* tablets */
@media (max-width:900px){
  .block-container{margin-top:12px}
  .stats{grid-template-columns:repeat(2,1fr)}
}

/* phones */
@media (max-width:640px){
  .stApp{background:#f4f5fa}
  .block-container{margin-top:0 !important;border-radius:0;border:0;padding:12px 10px 28px !important}
  div[data-testid="stVerticalBlockBorderWrapper"]{padding:4px 2px}
  .brand b{font-size:16px}
  .brand span{font-size:11px}

  .st-key-hdr [data-testid="stHorizontalBlock"]{flex-wrap:wrap !important;gap:8px}
  .st-key-hdr [data-testid="stColumn"],.st-key-hdr [data-testid="column"]{min-width:0 !important}
  .st-key-hdr [data-testid="stColumn"]:first-child,.st-key-hdr [data-testid="column"]:first-child{flex:1 1 100% !important;width:100% !important}
  .st-key-hdr [data-testid="stColumn"]:not(:first-child),.st-key-hdr [data-testid="column"]:not(:first-child){flex:1 1 calc(50% - 8px) !important;width:calc(50% - 8px) !important}
  a.outline,.st-key-export button{display:block;width:100%;padding:11px 10px !important;font-size:14px !important}
  .st-key-export{width:100%}
  .st-key-export [data-testid="stDownloadButton"],.st-key-export div{width:100%}

  .steps{gap:8px;padding:10px 12px}
  .step:not(.active) .sl{display:none}
  .step.active .sl{font-size:13px}
  .line{flex:1 1 10px}

  .stats{gap:10px;margin:12px 0}
  .stat{padding:12px}
  .stat small{font-size:11px}

  [data-testid="stFileUploaderDropzone"]{padding:20px 10px}
  .st-key-thumbs img{height:64px}
  .st-key-thumbs button p{font-size:10px}
  .st-key-viewer{height:auto;min-height:190px}
  .st-key-viewer img{max-height:60vh}
  .chip{font-size:12px;padding:6px 10px}
  .rhead{flex-wrap:wrap;gap:6px}

  .st-key-sample button,.st-key-unsample button{width:100%;padding:10px 14px !important}

  /* record rows become cards */
  .rec-head{display:none}
  .rec{grid-template-columns:1fr auto;grid-template-areas:"nm st" "vt vt" "meta meta";gap:6px 10px;padding:8px 2px}
  .rec .nm{grid-area:nm;font-size:14px}
  .rec .st{grid-area:st;justify-self:end}
  .rec .vt{grid-area:vt}
  .rec .tm,.rec .cf{grid-area:meta;font-size:12px;color:#475569}
  .rec .tm{justify-self:start}
  .rec .cf{justify-self:end}
  .rec .lb{display:inline;color:#64748b}
  [class*="st-key-row"]{padding:8px 0}
  [class*="st-key-row"] [data-testid="stColumn"]:last-child,[class*="st-key-row"] [data-testid="column"]:last-child{flex:0 0 64px !important;width:64px !important}
  [class*="st-key-del"] button{min-height:40px}
  .hint{display:block}
}

/* touch devices: no dragging, so say "tap" */
@media (hover:none){
  [data-testid="stFileUploaderDropzoneInstructions"]::before{content:"Tap to choose photos"}
  [data-testid="stFileUploaderDropzone"] button{min-height:42px;padding:6px 18px}
}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------ helpers
@st.cache_resource(show_spinner="Loading models (first time they download, please wait)...")
def load_detectors():
    return {"normal": FastDetector(MODELS[0]), "aerial": FastDetector(MODELS[1])}


@st.cache_data(show_spinner=False)
def make_thumb(data: bytes):
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return np.zeros((56, 100, 3), np.uint8)
    h, w = img.shape[:2]
    img = cv2.resize(img, (240, max(1, int(h * 240 / w))))
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


@st.cache_data(show_spinner=False)
def exif_time(data: bytes):
    return an.read_exif_time(data)


# Same photo + same settings = same answer, so we remember it instead of detecting again.
# (The stamp changes when detector.py / fast_detector.py are edited, so old answers are never reused.)
CODE_STAMP = (os.path.getmtime(dtc.__file__), os.path.getmtime(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fast_detector.py")))


@st.cache_data(show_spinner=False, max_entries=40)
def detect_photo(data: bytes, conf, imgsz, tiles, careful, models, stamp):
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    _, vehicles, annotated = dtc.best_of(load_detectors(), img, conf, imgsz, tiles, careful)
    h, w = annotated.shape[:2]
    if w > 1400:
        annotated = cv2.resize(annotated, (1400, int(h * 1400 / w)))
    types = Counter(v["type"] for v in vehicles).most_common()
    accuracy = float(np.mean([v["confidence"] for v in vehicles]) * 100) if vehicles else None
    return {"vehicles": vehicles, "image": cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
            "total": len(vehicles), "accuracy": accuracy, "types": types}


def stem(name):
    return name.rsplit(".", 1)[0]


def pct(x):
    return f"{int(round(x))}%" if x is not None and pd.notna(x) else "-"


def delete_record(image_id):
    """Deletes one saved image and its vehicles (database.py is not changed)."""
    con = sqlite3.connect(db.DB_PATH)
    with con:
        con.execute("DELETE FROM vehicles WHERE image_id=?", (int(image_id),))
        con.execute("DELETE FROM images WHERE id=?", (int(image_id),))
    con.close()


def sample_count():
    con = sqlite3.connect(db.DB_PATH)
    n = con.execute("SELECT COUNT(*) FROM images WHERE filename LIKE 'demo\\_%' ESCAPE '\\'").fetchone()[0]
    con.close()
    return n


def remove_samples():
    """Deletes only the sample records (their file names start with demo_). Real photos stay."""
    con = sqlite3.connect(db.DB_PATH)
    with con:
        ids = "SELECT id FROM images WHERE filename LIKE 'demo\\_%' ESCAPE '\\'"
        con.execute(f"DELETE FROM vehicles WHERE image_id IN ({ids})")
        con.execute("DELETE FROM images WHERE filename LIKE 'demo\\_%' ESCAPE '\\'")
    con.close()


def get_records():
    """Returns (table of all saved images, summary numbers)."""
    imgs, veh = db.load_images(), db.load_vehicles()
    if imgs.empty:
        return pd.DataFrame(), None

    # per image: [("car", 5), ("bus", 2), ...] sorted by count, using whatever types YOLO found
    types_by_img = {}
    if not veh.empty:
        for (img_id, vtype), n in veh.groupby(["image_id", "vehicle_type"]).size().items():
            types_by_img.setdefault(img_id, []).append((vtype, int(n)))
        for k in types_by_img:
            types_by_img[k].sort(key=lambda x: -x[1])
    df = imgs.copy()
    df["types"] = df["id"].map(lambda i: types_by_img.get(i, []))

    # accuracy = average confidence of the vehicles found in that image
    acc = veh.groupby("image_id")["confidence"].mean() * 100 if not veh.empty else pd.Series(dtype=float)
    df["accuracy"] = df["id"].map(acc)

    df["status"] = df["congestion"].map(STATUS)
    df["time"] = df["captured_at"].str[11:16]
    df = df.sort_values("id", ascending=False).reset_index(drop=True)

    busiest = df.loc[df["total_vehicles"].idxmax()]
    types = an.type_summary(veh)
    stats = {"total": int(df["total_vehicles"].sum()), "busiest": busiest["time"],
             "common": str(types.index[0]).capitalize() if len(types) else "-",
             "condition": busiest["status"]}
    return df, stats


# ------------------------------------------------------------ state
ss = st.session_state
ss.setdefault("results", {})     # file number -> detection result
ss.setdefault("sel", 0)          # which thumbnail is selected
ss.setdefault("sig", None)
if ss.get("toast"):
    st.toast(ss.pop("toast"))

rec_df, stats = get_records()

# ------------------------------------------------------------ header
hdr = st.container(key="hdr")
with hdr:
    c1, c2, c3 = st.columns([6, 1.4, 1.4], vertical_alignment="center")
c1.markdown(
    '<div class="brand"><div class="logo"><svg viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="1.8" '
    'stroke-linecap="round" stroke-linejoin="round"><path d="M5 17v-6l1.7-4.2A2 2 0 0 1 8.5 5.5h7a2 2 0 0 1 1.8 1.3L19 11v6"/>'
    '<path d="M4 17h16v2H4z"/><circle cx="8.5" cy="13.5" r=".7" fill="#fff"/><circle cx="15.5" cy="13.5" r=".7" fill="#fff"/></svg></div>'
    '<div><b>TrafficLens</b><span>Smart traffic monitoring and vehicle detection</span></div></div>',
    unsafe_allow_html=True)
c2.markdown('<a class="outline" href="#records">Vehicle records</a>', unsafe_allow_html=True)

# Export CSV: one row per image and vehicle type
if rec_df.empty:
    csv = "Image,Captured at,Vehicle type,Count,Confidence %,Status\n"
else:
    rows = []
    for r in rec_df.itertuples():
        for t, n in (r.types or [("-", 0)]):
            rows.append([r.filename, r.captured_at, t, n,
                         round(r.accuracy) if pd.notna(r.accuracy) else "", r.status])
    csv = pd.DataFrame(rows, columns=["Image", "Captured at", "Vehicle type", "Count",
                                      "Confidence %", "Status"]).to_csv(index=False)
c3.download_button("Export report", csv, "trafficlens_report.csv", "text/csv", key="export")

steps_box = st.empty()

# ------------------------------------------------------------ main row
left, right = st.columns(2, gap="medium")

with left:
    with st.container(border=True):
        st.markdown('<div class="h2">Upload road images</div>', unsafe_allow_html=True)
        files = st.file_uploader("Road images", type=["jpg", "jpeg", "png"],
                                 accept_multiple_files=True, label_visibility="collapsed")

        sig = [(f.name, f.size) for f in files]
        if ss.sig != sig:                       # new upload -> forget old results
            ss.sig, ss.results, ss.sel = sig, {}, 0

        exif = [exif_time(f.getvalue()) for f in files]
        whens = []
        if files:
            with st.expander("Photo date and time (change it if the photo has no time inside)"):
                fb_date = st.date_input("Date for photos without a time", dt.date.today(), key="fbdate")
                for i, (f, ex) in enumerate(zip(files, exif)):
                    default = ex.time().replace(second=0) if ex else dt.time(8, 0)
                    t = st.time_input(f.name, default, key=f"t_{i}_{f.name}")
                    whens.append(dt.datetime.combine(ex.date() if ex else fb_date, t))

            with st.container(key="thumbs"):
                for r0 in range(0, len(files), 3):
                    cols = st.columns(3)
                    for j, col in enumerate(cols):
                        i = r0 + j
                        if i >= len(files):
                            break
                        with col:
                            st.image(make_thumb(files[i].getvalue()))
                            label = f"{stem(files[i].name)} · {whens[i]:%H:%M}"
                            if st.button(label, key=f"th{i}", type="primary" if i == ss.sel else "secondary"):
                                ss.sel = i
                                st.rerun()

        if st.button("Run detection", key="run", disabled=not files):
            load_detectors()                       # loads the models once
            results = {}
            with st.spinner("Detecting vehicles, please wait..."):   # spinning circle while processing
                for i, (f, when) in enumerate(zip(files, whens)):
                    out = detect_photo(f.getvalue(), CONF, IMGSZ, TILES, CAREFUL, tuple(MODELS), CODE_STAMP)
                    if out is None:
                        st.warning(f"Could not read {f.name}")
                        continue
                    results[i] = {"name": f.name, "when": when, "vehicles": out["vehicles"],
                                  "level": an.congestion_level(out["total"], LOW, HIGH),
                                  "image": out["image"], "total": out["total"],
                                  "accuracy": out["accuracy"], "types": out["types"],
                                  "saved": False, "db_id": None}
            ss.results = results
            ss.sel = min(results) if results else 0
            st.rerun()

with right:
    with st.container(border=True):
        res = ss.results.get(ss.sel)
        tag = f'<span class="tag">{html.escape(stem(res["name"]))} · {res["when"]:%H:%M}</span>' if res else ""
        st.markdown(f'<div class="rhead"><div class="h2" style="margin:0">Detection result</div>{tag}</div>',
                    unsafe_allow_html=True)
        with st.container(key="viewer"):
            if res:
                st.image(res["image"])
            else:
                st.markdown('<div class="ph">Upload images and run detection to see the vehicles found.</div>',
                            unsafe_allow_html=True)

        # one chip per vehicle type YOLO found, then total and accuracy
        types = res["types"] if res else []
        total = res["total"] if res else 0
        acc = res["accuracy"] if res else None
        chips = "".join(f'<span class="chip">{html.escape(str(t).capitalize())} {n}</span>' for t, n in types)
        st.markdown(f'<div class="chips">{chips}<span class="chip total">Total {total}</span>'
                    f'<span class="chip acc">Confidence {pct(acc)}</span></div>',
                    unsafe_allow_html=True)

        unsaved = [i for i, r in ss.results.items() if not r["saved"]]
        label = "Saved to records" if ss.results and not unsaved else "Save to records"
        if st.button(label, key="save", disabled=not unsaved):
            for i in unsaved:
                r = ss.results[i]
                r["db_id"] = db.save_record(r["name"], r["when"], r["vehicles"], r["level"])
                r["saved"] = True
            ss.toast = f"Saved {len(unsaved)} image(s) to records"
            st.rerun()

# ------------------------------------------------------------ steps bar (needs the info above)
stage = 3 if ss.results else (2 if files else 1)
names = ["Upload images", "Detect vehicles", "View analysis"]
parts = []
for n, name in enumerate(names, 1):
    state = "done" if n < stage else "active" if n == stage else "todo"
    parts.append(f'<div class="step {state}"><span class="dot">{n}</span><span class="sl">{name}</span></div>')
steps_box.markdown('<div class="steps">' + '<span class="line"></span>'.join(parts) + '</div>',
                   unsafe_allow_html=True)

# ------------------------------------------------------------ stat cards
s = stats or {"total": "-", "busiest": "-", "common": "-", "condition": "-"}
cond_class = f" s-{s['condition'].lower()}" if stats else ""
st.markdown(
    f'<div class="stats"><div class="stat"><small>Total vehicles</small><b>{s["total"]}</b></div>'
    f'<div class="stat"><small>Busiest image</small><b>{s["busiest"]}</b></div>'
    f'<div class="stat"><small>Most common type</small><b>{s["common"]}</b></div>'
    f'<div class="stat{cond_class}"><small>Traffic condition</small><b>{s["condition"]}</b></div></div>',
    unsafe_allow_html=True)

# ------------------------------------------------------------ records table (with Delete)
with st.container(border=True):
    st.markdown('<div id="records" class="h2">Vehicle records</div>', unsafe_allow_html=True)
    b1, b2, _sp = st.columns([1.6, 1.8, 6])
    if sample_count() == 0:
        if b1.button("Add sample data", key="sample", help="Adds 7 days of fake records so the charts fill up"):
            demo_data.generate(LOW, HIGH)
            ss.toast = "Sample data added"
            st.rerun()
    elif b2.button("Remove sample data", key="unsample", help="Deletes only the fake sample records"):
        remove_samples()
        ss.toast = "Sample data removed"
        st.rerun()
    if rec_df.empty:
        st.markdown('<div class="empty">No records yet. Run detection and save the results.</div>',
                    unsafe_allow_html=True)
    else:
        st.markdown('<div class="rec-head"><div>Image</div><div>Time</div><div>Vehicles</div>'
                    '<div>Confidence</div><div>Status</div></div>', unsafe_allow_html=True)

        for r in rec_df.head(50).itertuples():
            with st.container(key=f"row{r.id}"):
                cols = st.columns([1, 1], vertical_alignment="center")
                vt = "".join(f'<span>{html.escape(str(t).capitalize())} {n}</span>' for t, n in r.types) or "<span>-</span>"
                cols[0].markdown(
                    f'<div class="rec"><div class="nm" title="{html.escape(r.filename)}">{html.escape(stem(r.filename))}</div>'
                    f'<div class="tm"><span class="lb">Time </span>{r.time}</div>'
                    f'<div class="vt">{vt}</div>'
                    f'<div class="cf"><span class="lb">Confidence </span>{pct(r.accuracy)}</div>'
                    f'<div class="st"><span class="badge b-{r.status.lower()}">{r.status}</span></div></div>',
                    unsafe_allow_html=True)
                if cols[1].button("Delete", key=f"del{r.id}"):
                    delete_record(r.id)
                    for res_ in ss.results.values():     # allow saving it again
                        if res_.get("db_id") == r.id:
                            res_["saved"], res_["db_id"] = False, None
                    ss.toast = f"Deleted {stem(r.filename)}"
                    st.rerun()


# ------------------------------------------------------------ traffic analysis (volume, busy hours, patterns)
from matplotlib.figure import Figure
import matplotlib.pyplot as plt

BLUE, GREEN, AMBER, RED = "#1d4ed8", "#16a34a", "#f59e0b", "#dc2626"


def clean(ax, title):
    ax.set_title(title, fontsize=10, fontweight="bold", loc="left", color="#0f172a")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8, colors="#475569")
    ax.grid(axis="y", alpha=.25)
    ax.set_axisbelow(True)


def to_png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    return buf.getvalue()


# Drawing 6 charts takes time and Streamlit re-runs this page on every click.
# So we draw them once, keep the pictures, and draw again only when the saved records change.
@st.cache_data(show_spinner=False, max_entries=2)
def analysis_pictures(sig, _adf, _veh_all, _hourly, _busy):
    pics = {}

    fig = Figure(figsize=(5, 2.8)); ax = fig.subplots()      # traffic volume by hour
    ax.bar(_hourly["hour"], _hourly["total_vehicles"], color=BLUE)
    ax.set_xticks(range(0, 24, 3))
    ax.set_xlabel("Hour of day", fontsize=8)
    clean(ax, "Traffic volume by hour")
    pics["hour"] = to_png(fig)

    types_all = an.type_summary(_veh_all)                     # vehicle types
    fig = Figure(figsize=(5, 2.8)); ax = fig.subplots()
    ax.bar(types_all.index, types_all.values, color=BLUE)
    clean(ax, "Vehicle types")
    pics["types"] = to_png(fig)

    fig = Figure(figsize=(5, 2.8)); ax = fig.subplots()      # top 3 busy hours
    ax.barh(_busy["time_slot"][::-1], _busy["avg_per_photo"][::-1], color=AMBER)
    ax.set_xlabel("Average vehicles per photo", fontsize=8)
    clean(ax, "Top 3 busy hours")
    pics["busy"] = to_png(fig)

    lv = _adf["congestion"].value_counts().reindex(["Low", "Medium", "High"]).fillna(0)   # congestion levels
    fig = Figure(figsize=(5, 2.8)); ax = fig.subplots()
    ax.bar(["Light", "Moderate", "Heavy"], lv.values, color=[GREEN, AMBER, RED])
    clean(ax, "Congestion levels")
    pics["cong"] = to_png(fig)

    daily = an.daily_summary(_adf)                            # traffic volume per day
    fig = Figure(figsize=(10, 2.8)); ax = fig.subplots()
    ax.plot(daily["date"].astype(str), daily["total_vehicles"], marker="o", color=BLUE)
    clean(ax, "Daily traffic volume")
    pics["daily"] = to_png(fig)

    table = an.heatmap_table(_adf)                            # weekly pattern
    cmap = plt.cm.YlOrRd.copy()
    cmap.set_bad("#f1f3f9")
    fig = Figure(figsize=(10, 3)); ax = fig.subplots()
    im = ax.imshow(np.ma.masked_invalid(table.values.astype(float)), aspect="auto", cmap=cmap)
    ax.set_xticks(range(24))
    ax.set_xticklabels(range(24), fontsize=8)
    ax.set_yticks(range(7))
    ax.set_yticklabels(an.DAY_NAMES, fontsize=8)
    ax.set_xlabel("Hour of day", fontsize=8)
    ax.set_title("Weekly pattern (average vehicles per photo)", fontsize=10, fontweight="bold", loc="left")
    fig.colorbar(im, ax=ax, label="avg vehicles")
    pics["heat"] = to_png(fig)
    return pics


imgs_all, veh_all = db.load_images(), db.load_vehicles()
with st.container(border=True):
    st.markdown('<div id="analysis" class="h2">Traffic analysis</div>', unsafe_allow_html=True)
    if imgs_all.empty:
        st.markdown('<div class="empty">Save some results to see traffic volume, busy hours and patterns.</div>',
                    unsafe_allow_html=True)
    else:
        adf = an.add_time_columns(imgs_all)
        hourly = an.hourly_summary(adf)
        busy = an.busiest_hours(adf, 3)

        st.markdown(f'<div class="cell">Busiest time: <b>{busy.iloc[0]["time_slot"]}</b> with about '
                    f'<b>{busy.iloc[0]["avg_per_photo"]}</b> vehicles per photo.</div>', unsafe_allow_html=True)

        sig = (len(imgs_all), int(imgs_all["id"].max()), int(imgs_all["total_vehicles"].sum()), len(veh_all))
        pics = analysis_pictures(sig, adf, veh_all, hourly, busy)

        a, b = st.columns(2)
        a.image(pics["hour"])
        b.image(pics["types"])
        a, b = st.columns(2)
        a.image(pics["busy"])
        b.image(pics["cong"])
        st.markdown('<div class="hint">Swipe sideways to see the full chart</div>', unsafe_allow_html=True)
        for key in ("daily", "heat"):
            b64 = base64.b64encode(pics[key]).decode()
            st.markdown(f'<div class="scroll-x"><img alt="{key} chart" src="data:image/png;base64,{b64}"></div>',
                        unsafe_allow_html=True)
