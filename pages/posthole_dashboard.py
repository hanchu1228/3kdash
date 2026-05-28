"""
Multi-page dashboard router.

Run with:
    streamlit run posthole_dashboard.py
"""

import streamlit as st

st.sidebar.success("router loaded ✓")  # delete me after confirming nav works

pg = st.navigation([
    st.Page("0_Post_Hole.py",    title="Post Hole Depth"),
    st.Page("1_PowerCal.py",     title="PowerCal"),
    st.Page("2_Combined.py",     title="Combined"),
    st.Page("3_Weld_Heatmap.py", title="Weld Heatmap"),
])
pg.run()
