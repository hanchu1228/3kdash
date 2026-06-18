"""
PowerCal over time (Core / Ring) from sparq.thingdata.

Run from the parent dir:
    streamlit run posthole_dashboard.py

Requires: streamlit, pandas, plotly, sqlalchemy, mysql-connector-python
    pip install sqlalchemy mysql-connector-python
"""

from datetime import datetime, time, timedelta

import pandas as pd
import plotly.express as px
import streamlit as st
from sqlalchemy import create_engine, text

st.set_page_config(layout="wide", page_title="PowerCal over time")
st.title("PowerCal over time — Core & Ring")

# --- Config -----------------------------------------------------------------
# TODO: confirm which task id is which laser. Swap if my guess is backwards.
LASER_TASK_IDS = {
    1: 1704721,
    2: 1700157,
}

MOS_DB = {
    "host": st.secrets["sparq"]["host"],
    "port": int(st.secrets["sparq"].get("port", 3307)),
    "user": st.secrets["sparq"]["user"],
    "password": st.secrets["sparq"]["password"],
    "database": st.secrets["sparq"].get("database", "sparq"),
}

PARAMS = ("PowerCal_Core", "PowerCal_Ring")


@st.cache_resource(show_spinner="Connecting to sparq...")
def get_engine():
    url = (
        f"mysql+mysqlconnector://{MOS_DB['user']}:{MOS_DB['password']}"
        f"@{MOS_DB['host']}:{MOS_DB['port']}/{MOS_DB['database']}"
    )
    return create_engine(url, pool_pre_ping=True)


QUERY = """
SELECT
    t.name        AS serial_number,
    p.name        AS parameter_name,
    td.taskid     AS taskid,
    td.valuetext  AS valuetext,
    td.created    AS created_utc
FROM sparq.thing t
JOIN sparq.thingdata td ON t.id = td.thingid
JOIN sparq.parameter p  ON td.parameterid = p.id
WHERE td.taskid IN (1704721, 1700157)
  AND p.name IN ('PowerCal_Core', 'PowerCal_Ring')
  AND td.created BETWEEN :start AND :end
ORDER BY td.created ASC
LIMIT :row_limit
"""


@st.cache_data(show_spinner="Querying sparq...", ttl=300)
def fetch_powercal(
    start_utc: datetime,
    end_utc: datetime,
    row_limit: int,
) -> pd.DataFrame:
    engine = get_engine()
    with engine.connect() as conn:
        df = pd.read_sql(
            text(QUERY),
            conn,
            params={
                "start": start_utc,
                "end": end_utc,
                "row_limit": row_limit,
            },
        )

    if df.empty:
        return df

    df["valuetext"] = pd.to_numeric(df["valuetext"], errors="coerce")
    df["created_utc"] = pd.to_datetime(df["created_utc"], errors="coerce", utc=True)
    df = df.dropna(subset=["valuetext", "created_utc"])
    df["ts_pacific"] = df["created_utc"].dt.tz_convert("US/Pacific").dt.tz_localize(None)

    taskid_to_laser = {tid: laser for laser, tid in LASER_TASK_IDS.items()}
    df["laser"] = df["taskid"].map(taskid_to_laser)
    return df


def resample_df(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    if freq == "Raw":
        return df
    rule = {"Hourly": "1h", "Daily": "1D"}[freq]
    return (
        df.set_index("ts_pacific")
        .groupby("parameter_name")["valuetext"]
        .resample(rule)
        .mean()
        .dropna()
        .reset_index()
    )


# --- Sidebar ----------------------------------------------------------------
st.sidebar.header("Filters")
laser = st.sidebar.selectbox("Laser", list(LASER_TASK_IDS.keys()), index=0)

today = datetime.now().date()
default_start = today - timedelta(days=30)
default_end = today

st.sidebar.subheader("Time window (Pacific)")
start_d = st.sidebar.date_input("Start date", default_start, key="pc_sd")
start_t = st.sidebar.time_input("Start time", time(0, 0), key="pc_st")
end_d = st.sidebar.date_input("End date", default_end, key="pc_ed")
end_t = st.sidebar.time_input("End time", time(23, 59), key="pc_et")

st.sidebar.subheader("Display")
freq = st.sidebar.selectbox(
    "Aggregation",
    ["Hourly", "Daily", "Raw"],
    index=0,
    help="Aggregating reduces points so the chart stays responsive.",
)
show_trend = st.sidebar.checkbox("Show rolling trend", value=True)
trend_window = st.sidebar.slider("Trend window (points)", 3, 50, 10, disabled=not show_trend)

st.sidebar.subheader("Safety")
row_limit = st.sidebar.number_input(
    "Max rows from DB", min_value=1_000, max_value=500_000, value=100_000, step=10_000,
    help="Hard cap to keep the browser alive. Lower if it feels slow.",
)

# Convert Pacific-input times to UTC for the SQL filter (sparq.created is UTC).
start_local = pd.Timestamp(datetime.combine(start_d, start_t)).tz_localize("US/Pacific")
end_local = pd.Timestamp(datetime.combine(end_d, end_t)).tz_localize("US/Pacific")

if start_local >= end_local:
    st.sidebar.error("Start must be earlier than end.")
    st.stop()

start_utc = start_local.tz_convert("UTC").to_pydatetime().replace(tzinfo=None)
end_utc = end_local.tz_convert("UTC").to_pydatetime().replace(tzinfo=None)

# --- Fetch + plot -----------------------------------------------------------
raw_df = fetch_powercal(start_utc, end_utc, int(row_limit))

if len(raw_df) >= row_limit:
    st.warning(
        f"Hit the row cap of {row_limit:,}. Tighten the time window or raise the cap "
        "in the sidebar to see more."
    )

df = raw_df[raw_df["laser"] == laser]

if df.empty:
    st.warning("No PowerCal rows for the selected laser + time window.")
    st.stop()

st.caption(
    f"Laser {laser} (taskid {LASER_TASK_IDS[laser]}) — "
    f"{len(df):,} rows from {df['ts_pacific'].min():%Y-%m-%d %H:%M} to "
    f"{df['ts_pacific'].max():%Y-%m-%d %H:%M} Pacific"
)

plot_df = resample_df(df, freq)


def plot_param(name: str, color: str):
    sub = plot_df[plot_df["parameter_name"] == name].sort_values("ts_pacific")
    st.subheader(f"{name}  ({len(sub):,} pts)")
    if sub.empty:
        st.info(f"No {name} data in window.")
        return

    fig = px.line(
        sub, x="ts_pacific", y="valuetext",
        markers=True,
        labels={"ts_pacific": "Time (Pacific)", "valuetext": name},
    )
    fig.update_traces(
        line=dict(color=color, width=1),
        marker=dict(size=4, opacity=0.7, color=color),
    )

    if show_trend and len(sub) >= trend_window:
        sub = sub.copy()
        sub["trend"] = sub["valuetext"].rolling(trend_window, min_periods=1).mean()
        fig.add_scatter(
            x=sub["ts_pacific"], y=sub["trend"],
            mode="lines", name=f"rolling mean ({trend_window})",
            line=dict(color="black", width=2),
        )

    fig.update_layout(height=420, margin=dict(l=40, r=20, t=20, b=40), showlegend=show_trend)
    st.plotly_chart(fig, width="stretch")


plot_param("PowerCal_Core", "steelblue")
plot_param("PowerCal_Ring", "darkorange")

with st.expander("Per-parameter summary"):
    summary = (
        df.groupby("parameter_name")["valuetext"]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .round(4)
    )
    st.dataframe(summary, width="stretch")

with st.expander("Raw data preview (first 500 rows)"):
    st.dataframe(df.head(500), width="stretch")
