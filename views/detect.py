"""Detect page: upload road photos, run detection, review results, and save records."""
import datetime as dt
import html

import cv2
import numpy as np
import streamlit as st

import analysis as an
import database as db
import ui_shared as ui

ss = st.session_state
steps_box = st.empty()

left, right = st.columns(2, gap="medium")

with left:
    with st.container(border=True):
        st.markdown('<div class="h2">Upload road images</div>', unsafe_allow_html=True)
        files = st.file_uploader(
            "Road images",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )

        sig = [(f.name, f.size) for f in files]
        if ss.sig != sig:
            ss.sig, ss.results, ss.sel = sig, {}, 0

        exif = [ui.exif_time(f.getvalue()) for f in files]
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
                            st.image(ui.make_thumb(files[i].getvalue()))
                            label = f"{ui.stem(files[i].name)} · {whens[i]:%H:%M}"
                            if st.button(label, key=f"th{i}", type="primary" if i == ss.sel else "secondary"):
                                ss.sel = i
                                st.rerun()

        if st.button("Run detection", key="run", disabled=not files):
            ui.load_detectors()
            results = {}
            with st.spinner("Detecting vehicles, please wait..."):
                for i, (f, when) in enumerate(zip(files, whens)):
                    raw_bytes = f.getvalue()
                    out = ui.detect_photo(
                        raw_bytes,
                        ui.CONF,
                        ui.IMGSZ,
                        ui.TILES,
                        ui.CAREFUL,
                        tuple(ui.MODELS),
                        ui.CODE_STAMP,
                    )
                    if out is None:
                        st.warning(f"Could not read {f.name}")
                        continue

                    raw_bgr = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR)
                    if raw_bgr is not None:
                        h, w = raw_bgr.shape[:2]
                        if w > 1400:
                            raw_bgr = cv2.resize(raw_bgr, (1400, int(h * 1400 / w)))
                        raw_rgb = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)
                    else:
                        raw_rgb = out["image"]

                    results[i] = {
                        "name": f.name,
                        "when": when,
                        "vehicles": out["vehicles"],
                        "level": an.congestion_level(out["total"], ui.LOW, ui.HIGH),
                        "image": out["image"],
                        "raw_image": raw_rgb,
                        "total": out["total"],
                        "accuracy": out["accuracy"],
                        "types": out["types"],
                        "saved": False,
                        "db_id": None,
                    }
            ss.results = results
            ss.sel = min(results) if results else 0
            st.rerun()

with right:
    with st.container(border=True):
        res = ss.results.get(ss.sel)
        ss.setdefault("view_modes", {})
        mode = ss.view_modes.get(ss.sel, "annotated")

        if res:
            tag = f'<span class="tag">{html.escape(ui.stem(res["name"]))} · {res["when"]:%H:%M}</span>'
            st.markdown(
                f'<div class="rhead"><div class="h2" style="margin:0">Detection result</div>{tag}</div>',
                unsafe_allow_html=True,
            )
            with st.container(key="vmodes"):
                b1, b2 = st.columns(2, gap="small")
                with b1:
                    if st.button(
                        "Annotated boxes",
                        key=f"v_ann_{ss.sel}",
                        type="primary" if mode == "annotated" else "secondary",
                        use_container_width=True,
                    ):
                        ss.view_modes[ss.sel] = "annotated"
                        st.rerun()
                with b2:
                    if st.button(
                        "Original photo",
                        key=f"v_orig_{ss.sel}",
                        type="primary" if mode == "original" else "secondary",
                        use_container_width=True,
                    ):
                        ss.view_modes[ss.sel] = "original"
                        st.rerun()
        else:
            st.markdown('<div class="rhead"><div class="h2" style="margin:0">Detection result</div></div>', unsafe_allow_html=True)

        with st.container(key="viewer"):
            if res:
                active_img = res["raw_image"] if mode == "original" else res["image"]
                st.image(active_img)
            else:
                st.markdown(
                    '<div class="ph">Upload images and run detection to see the vehicles found.</div>',
                    unsafe_allow_html=True,
                )

        types = res["types"] if res else []
        total = res["total"] if res else 0
        acc = res["accuracy"] if res else None
        chips = "".join(f'<span class="chip">{html.escape(str(t).capitalize())} {n}</span>' for t, n in types)
        st.markdown(
            f'<div class="chips">{chips}<span class="chip total">Total {total}</span>'
            f'<span class="chip acc">Confidence {ui.pct(acc)}</span></div>',
            unsafe_allow_html=True,
        )

        unsaved = [i for i, r in ss.results.items() if not r["saved"]]
        label = "Saved to records" if ss.results and not unsaved else "Save to records"
        if st.button(label, key="save", disabled=not unsaved):
            for i in unsaved:
                r = ss.results[i]
                r["db_id"] = db.save_record(r["name"], r["when"], r["vehicles"], r["level"])
                r["saved"] = True
            ss.toast = f"Saved {len(unsaved)} image(s) to records"
            st.rerun()

stage = 3 if ss.results else (2 if files else 1)
names = ["Upload images", "Detect vehicles", "View analysis"]
parts = []
for n, name in enumerate(names, 1):
    state = "done" if n < stage else "active" if n == stage else "todo"
    parts.append(f'<div class="step {state}"><span class="dot">{n}</span><span class="sl">{name}</span></div>')
steps_box.markdown('<div class="steps">' + '<span class="line"></span>'.join(parts) + '</div>', unsafe_allow_html=True)
