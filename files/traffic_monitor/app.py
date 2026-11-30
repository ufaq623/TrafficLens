"""app.py - Smart Traffic Monitoring & Vehicle Detection (Streamlit app).
Run with:  streamlit run app.py
"""
import datetime as dt
import os
import tempfile

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import analysis as an
import database as db
import demo_data
import detector as dtc
import video_utils

st.set_page_config(page_title="Smart Traffic Monitor", page_icon="🚦", layout="wide")
db.init_db()

LEVEL_ICON = {"Low": "🟢", "Medium": "🟡", "High": "🔴"}
USED_LABEL = {"normal": "📷 normal model", "aerial": "🚁 drone model", "custom": "⭐ your custom model"}


# The "stamp" changes whenever detector.py is edited, so Streamlit never keeps an OLD model object.
DETECTOR_STAMP = os.path.getmtime(dtc.__file__)


@st.cache_resource(show_spinner="Loading model (first time it downloads, please wait)...")
def _load_detector(model_name, stamp):
    return dtc.VehicleDetector(model_name)


def load_detector(model_name):
    return _load_detector(model_name, DETECTOR_STAMP)


# ---------------- Sidebar settings ----------------
st.sidebar.title("⚙️ Settings")
MODEL_LABELS = {
    "auto": "🤖 Auto - tries both models, keeps the better one (recommended)",
    "yolov8m.pt": "📷 Normal photos (side / bridge / street view)",
    "yolov8m-obb.pt": "🚁 Drone / top-view photos",
    "yolov8s.pt": "📷 Normal photos - faster, a bit less accurate",
    "yolov8s-obb.pt": "🚁 Drone photos - faster, a bit less accurate",
}
model_name = st.sidebar.selectbox("Which kind of photos?", list(MODEL_LABELS),
                                  format_func=lambda k: MODEL_LABELS[k])
custom_path = st.sidebar.text_input("Custom trained model (.pt path, optional)", "",
                                    help="Paste the path of your own fine-tuned best.pt. It overrides the choice above.")
conf = st.sidebar.slider("Detection confidence", 0.05, 0.90, 0.20, 0.05,
                         help="Lower = finds more vehicles (but may add mistakes)")
imgsz = st.sidebar.select_slider("Look-closer size", [640, 960, 1280, 1920], value=1280,
                                 help="Bigger = finds small vehicles, but slower")
tile_choice = st.sidebar.selectbox("Small-vehicle mode (cuts photo into pieces)",
                                   ["Off", "2 x 2 pieces", "3 x 3 pieces"], index=1)
tiles = {"Off": 1, "2 x 2 pieces": 2, "3 x 3 pieces": 3}[tile_choice]
careful = st.sidebar.checkbox("🔍 Extra-careful mode (slower, finds more)", value=False,
                              help="Looks again at a mirrored copy and a bigger copy of the photo, then joins the results")

st.sidebar.markdown("**Congestion rules (vehicles per photo)**")
low = st.sidebar.number_input("Low traffic up to", 1, 100, 5)
high = st.sidebar.number_input("Medium traffic up to", int(low) + 1, 500, max(15, int(low) + 1))
st.sidebar.caption("More than 'Medium' = High traffic 🔴")

st.sidebar.divider()
if st.sidebar.button("🧪 Add 7 days of sample data"):
    demo_data.generate(int(low), int(high))
    st.sidebar.success("Sample data added!")


def get_detectors():
    try:
        if custom_path.strip():
            return {"custom": load_detector(custom_path.strip())}
        if model_name == "auto":
            return {"normal": load_detector("yolov8m.pt"), "aerial": load_detector("yolov8m-obb.pt")}
        return {model_name: load_detector(model_name)}
    except Exception as e:
        st.error(f"Could not load the model. Did you run pip install -r requirements.txt? ({e})")
        st.stop()


def decode(data):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


st.title("🚦 Smart Traffic Monitoring & Vehicle Detection")
tab1, tab_vid, tab_eval, tab2, tab3 = st.tabs(
    ["📷 Detect (photos)", "🎬 Detect (video)", "📏 Accuracy Test",
     "🗂️ Vehicle Records", "📊 Traffic Analytics"])

# ---------------- Tab 1: photos ----------------
with tab1:
    st.write("Upload road photos (any angle). The app finds vehicles, counts them, "
             "decides the traffic level and saves everything.")
    files = st.file_uploader("Road images", type=["jpg", "jpeg", "png"],
                             accept_multiple_files=True)
    c1, c2 = st.columns(2)
    fb_date = c1.date_input("Photo date (used if the photo has no time inside it)", dt.date.today())
    fb_time = c2.time_input("Photo time", dt.time(8, 0))

    if files and st.button("🚗 Detect vehicles", type="primary"):
        detectors = get_detectors()
        for f in files:
            data = f.getvalue()
            img = decode(data)
            if img is None:
                st.warning(f"Could not read {f.name}")
                continue
            when = an.read_exif_time(data) or dt.datetime.combine(fb_date, fb_time)
            used, vehicles, annotated = dtc.best_of(detectors, img, conf, imgsz, tiles, careful)
            level = an.congestion_level(len(vehicles), int(low), int(high))
            db.save_record(f.name, when, vehicles, level)

            left, right = st.columns([3, 1])
            left.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                       caption=f"{f.name} - {when:%Y-%m-%d %H:%M} - {USED_LABEL.get(used, used)}")
            right.metric("Vehicles", len(vehicles))
            right.markdown(f"### {LEVEL_ICON[level]} {level} traffic")
            for k, v in pd.Series([x["type"] for x in vehicles], dtype=object).value_counts().items():
                right.write(f"{k}: **{v}**")
        st.success("Saved to records ✅")

# ---------------- Tab: video ----------------
with tab_vid:
    st.write("Upload a traffic video. The app checks one frame every few seconds, "
             "counts vehicles in each, and saves them with the right time.")
    vf = st.file_uploader("Traffic video", type=["mp4", "avi", "mov", "mkv"], key="vid")
    v1, v2, v3, v4 = st.columns(4)
    v_date = v1.date_input("Video start date", dt.date.today(), key="vd")
    v_time = v2.time_input("Video start time", dt.time(8, 0), key="vt")
    every = v3.slider("Check a frame every (sec)", 1, 60, 5)
    max_frames = v4.slider("Max frames", 5, 200, 40)

    if vf and st.button("🎬 Process video", type="primary"):
        detectors = get_detectors()
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(vf.name)[1])
        tmp.write(vf.getvalue())
        tmp.close()
        try:
            fps, idxs = video_utils.probe(tmp.name, every, max_frames)
            start = dt.datetime.combine(v_date, v_time)
            bar = st.progress(0.0, text="Starting...")
            rows, last = [], None
            for i, (n, frame) in enumerate(video_utils.iter_frames(tmp.name, idxs)):
                secs = n / fps
                used, vehicles, annotated = dtc.best_of(detectors, frame, conf, imgsz, tiles, careful)
                level = an.congestion_level(len(vehicles), int(low), int(high))
                db.save_record(f"{vf.name}@{secs:.0f}s", start + dt.timedelta(seconds=secs),
                               vehicles, level)
                rows.append({"second": round(secs), "vehicles": len(vehicles)})
                last = annotated
                bar.progress((i + 1) / len(idxs), text=f"Frame {i + 1} of {len(idxs)}")
            if rows:
                st.success(f"Done! {len(rows)} frames saved to records ✅")
                st.line_chart(pd.DataFrame(rows).set_index("second"))
                st.image(cv2.cvtColor(last, cv2.COLOR_BGR2RGB), caption="Last processed frame")
            else:
                st.warning("No frames could be read from this video.")
        except Exception as e:
            st.error(f"Video problem: {e}")
        finally:
            os.unlink(tmp.name)

# ---------------- Tab: accuracy test ----------------
with tab_eval:
    st.write("**Prove how accurate your app is.** Upload photos, count the vehicles yourself "
             "(by eye), type your counts, and the app compares them with its own counts.")
    ev_files = st.file_uploader("Photos for the test", type=["jpg", "jpeg", "png"],
                                accept_multiple_files=True, key="ev_files")
    if ev_files:
        names = [f.name for f in ev_files]
        table = pd.DataFrame({"photo": names, "real_count": [0] * len(names)})
        edited = st.data_editor(
            table, hide_index=True, disabled=["photo"], use_container_width=True,
            key="ev_table_" + str(abs(hash(tuple(names)))),
            column_config={"real_count": st.column_config.NumberColumn(
                "Real number of vehicles (count by eye)", min_value=0, step=1)})

        if st.button("📏 Measure accuracy", type="primary"):
            detectors = get_detectors()
            rows = []
            for f, real in zip(ev_files, edited["real_count"].tolist()):
                img = decode(f.getvalue())
                if img is None:
                    continue
                _, vehicles, _ = dtc.best_of(detectors, img, conf, imgsz, tiles, careful)
                rows.append({"photo": f.name, "real_count": int(real), "detected": len(vehicles)})
            if rows:
                d, overall, mae = an.count_accuracy(pd.DataFrame(rows))
                m1, m2 = st.columns(2)
                m1.metric("Overall counting accuracy", f"{overall}%")
                m2.metric("Average mistake", f"{mae} vehicles per photo")
                if overall >= 90:
                    st.success("🎉 90%+ accuracy on your photos!")
                else:
                    st.info("Below 90%. Try: lower confidence, 3 x 3 pieces, bigger size, "
                            "the right photo type, or fine-tune a model (train_visdrone.py).")
                st.dataframe(d, hide_index=True, use_container_width=True)
                st.bar_chart(d.set_index("photo")[["real_count", "detected"]])
                st.caption("This measures counting accuracy: how close the app's count is to the real count.")

# ---------------- Tab 2: records ----------------
with tab2:
    imgs = db.load_images()
    if imgs.empty:
        st.info("No records yet. Detect some photos or add sample data from the sidebar.")
    else:
        st.subheader("Processed images")
        st.dataframe(imgs, use_container_width=True, hide_index=True)
        st.download_button("⬇️ Download images CSV", imgs.to_csv(index=False),
                           "traffic_images.csv", "text/csv")

        st.subheader("Vehicles inside one image")
        pick = st.selectbox("Choose image id", imgs["id"].tolist())
        veh = db.load_vehicles()
        st.dataframe(veh[veh["image_id"] == pick], use_container_width=True, hide_index=True)

        with st.expander("🗑️ Danger zone"):
            if st.checkbox("Yes, I want to delete ALL records") and st.button("Delete everything"):
                db.clear_all()
                st.rerun()

# ---------------- Tab 3: analytics ----------------
with tab3:
    imgs = db.load_images()
    veh = db.load_vehicles()
    if imgs.empty:
        st.info("No data yet to analyse.")
    else:
        df = an.add_time_columns(imgs)
        hourly = an.hourly_summary(df)
        busy = an.busiest_hours(df, 3)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total vehicles counted", int(df["total_vehicles"].sum()))
        k2.metric("Images processed", len(df))
        k3.metric("Avg vehicles / image", round(df["total_vehicles"].mean(), 1))
        k4.metric("Busiest hour", busy.iloc[0]["time_slot"])

        st.success(f"🔥 Busiest time: **{busy.iloc[0]['time_slot']}** "
                   f"with about **{busy.iloc[0]['avg_per_photo']}** vehicles per photo.")

        a, b = st.columns(2)
        with a:
            st.subheader("Traffic volume by hour")
            st.bar_chart(hourly.set_index("hour")["total_vehicles"])
        with b:
            st.subheader("Vehicle types")
            st.bar_chart(an.type_summary(veh))

        a, b = st.columns(2)
        with a:
            st.subheader("Top 3 busy hours")
            st.dataframe(busy, hide_index=True, use_container_width=True)
        with b:
            st.subheader("Congestion levels")
            lv = df["congestion"].value_counts().reindex(["Low", "Medium", "High"]).fillna(0)
            st.bar_chart(lv)

        st.subheader("Daily traffic volume")
        st.line_chart(an.daily_summary(df).set_index("date"))

        st.subheader("Weekly pattern (average vehicles per photo)")
        table = an.heatmap_table(df)
        fig, ax = plt.subplots(figsize=(11, 3.5))
        im = ax.imshow(table.values.astype(float), aspect="auto", cmap="YlOrRd")
        ax.set_xticks(range(24))
        ax.set_xticklabels(range(24), fontsize=8)
        ax.set_yticks(range(7))
        ax.set_yticklabels(an.DAY_NAMES)
        ax.set_xlabel("Hour of day")
        fig.colorbar(im, ax=ax, label="avg vehicles")
        st.pyplot(fig)
