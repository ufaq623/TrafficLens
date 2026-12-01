"""trafficlens_app.py - Multi-view TrafficLens studio with integrated pill navigation."""
import streamlit as st

import database as db
import ui_shared as ui

st.set_page_config(page_title="TrafficLens", page_icon="🚦", layout="wide")
db.init_db()
st.markdown(ui.APP_CSS, unsafe_allow_html=True)

ss = st.session_state
ss.setdefault("page", "detect")
ss.setdefault("results", {})
ss.setdefault("sel", 0)
ss.setdefault("sig", None)
if ss.get("toast"):
    st.toast(ss.pop("toast"))

ui.render_pill_nav(ss.page)

if ss.page == "detect":
    exec(open("views/detect.py", encoding="utf-8").read(), {"__name__": "__main__", "__file__": "views/detect.py"})
elif ss.page == "records":
    exec(open("views/records.py", encoding="utf-8").read(), {"__name__": "__main__", "__file__": "views/records.py"})
elif ss.page == "analysis":
    exec(open("views/analysis.py", encoding="utf-8").read(), {"__name__": "__main__", "__file__": "views/analysis.py"})
