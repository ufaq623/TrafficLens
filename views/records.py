"""Records page: summary cards, sample data controls, CSV export, and saved vehicle records."""
import html

import streamlit as st

import demo_data
import ui_shared as ui

ss = st.session_state
rec_df, stats = ui.get_records()

_, export_col = st.columns([8, 2], vertical_alignment="center")
csv_data = ui.build_report_csv(rec_df)
export_col.download_button("Export report", csv_data, "trafficlens_report.csv", "text/csv", key="export")

s = stats or {"total": "-", "busiest": "-", "common": "-", "condition": "-"}
cond_class = f" s-{s['condition'].lower()}" if stats else ""
st.markdown(
    f'<div class="stats"><div class="stat"><small>Total vehicles</small><b>{s["total"]}</b></div>'
    f'<div class="stat"><small>Busiest image</small><b>{s["busiest"]}</b></div>'
    f'<div class="stat"><small>Most common type</small><b>{s["common"]}</b></div>'
    f'<div class="stat{cond_class}"><small>Traffic condition</small><b>{s["condition"]}</b></div></div>',
    unsafe_allow_html=True,
)

with st.container(border=True):
    st.markdown('<div class="h2">Vehicle records</div>', unsafe_allow_html=True)
    b1, b2, _sp = st.columns([1.6, 1.8, 6])
    if ui.sample_count() == 0:
        if b1.button("Add sample data", key="sample", help="Adds 7 days of fake records so the charts fill up"):
            demo_data.generate(ui.LOW, ui.HIGH)
            ss.toast = "Sample data added"
            st.rerun()
    elif b2.button("Remove sample data", key="unsample", help="Deletes only the fake sample records"):
        ui.remove_samples()
        ss.toast = "Sample data removed"
        st.rerun()

    if rec_df.empty:
        st.markdown(
            '<div class="empty">No records yet. Run detection and save the results.</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="rec-head"><div>Image</div><div>Time</div><div>Vehicles</div>'
            '<div>Confidence</div><div>Status</div></div>',
            unsafe_allow_html=True,
        )
        for r in rec_df.head(50).itertuples():
            with st.container(key=f"row{r.id}"):
                cols = st.columns([1, 1], vertical_alignment="center")
                vt = "".join(f'<span>{html.escape(str(t).capitalize())} {n}</span>' for t, n in r.types) or "<span>-</span>"
                cols[0].markdown(
                    f'<div class="rec"><div class="nm" title="{html.escape(r.filename)}">{html.escape(ui.stem(r.filename))}</div>'
                    f'<div class="tm"><span class="lb">Time </span>{r.time}</div>'
                    f'<div class="vt">{vt}</div>'
                    f'<div class="cf"><span class="lb">Confidence </span>{ui.pct(r.accuracy)}</div>'
                    f'<div class="st"><span class="badge b-{r.status.lower()}">{r.status}</span></div></div>',
                    unsafe_allow_html=True,
                )
                if cols[1].button("Delete", key=f"del{r.id}"):
                    ui.delete_record(r.id)
                    for res_ in ss.results.values():
                        if res_.get("db_id") == r.id:
                            res_["saved"], res_["db_id"] = False, None
                    ss.toast = f"Deleted {ui.stem(r.filename)}"
                    st.rerun()
