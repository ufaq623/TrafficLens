"""Analysis page: hourly/daily volume, vehicle mix, busy hours, and weekly heatmap."""
import streamlit as st

import analysis as an
import database as db
import ui_shared as ui

imgs_all, veh_all = db.load_images(), db.load_vehicles()
with st.container(border=True):
    st.markdown('<div class="h2">Traffic analysis</div>', unsafe_allow_html=True)
    if imgs_all.empty:
        st.markdown(
            '<div class="empty">Save some results to see traffic volume, busy hours and patterns.</div>',
            unsafe_allow_html=True,
        )
    else:
        adf = an.add_time_columns(imgs_all)
        hourly = an.hourly_summary(adf)
        busy = an.busiest_hours(adf, 3)

        st.markdown(
            f'<div class="cell">Busiest time: <b>{busy.iloc[0]["time_slot"]}</b> with about '
            f'<b>{busy.iloc[0]["avg_per_photo"]}</b> vehicles per photo.</div>',
            unsafe_allow_html=True,
        )

        sig = (
            len(imgs_all),
            int(imgs_all["id"].max()),
            int(imgs_all["total_vehicles"].sum()),
            len(veh_all),
        )
        pics = ui.analysis_pictures(sig, adf, veh_all, hourly, busy)

        a, b = st.columns(2)
        a.image(pics["hour"])
        b.image(pics["types"])
        a, b = st.columns(2)
        a.image(pics["busy"])
        b.image(pics["cong"])
        st.markdown('<div class="hint">Swipe sideways to see the full chart</div>', unsafe_allow_html=True)
        for key in ("daily", "heat"):
            st.markdown(
                f'<div class="scroll-x"><img alt="{key} chart" src="{ui.chart_data_uri(pics[key])}"></div>',
                unsafe_allow_html=True,
            )
