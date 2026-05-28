"""
Post Hole Depth dashboard.

Run with:
    streamlit run posthole_dashboard.py

Requires: streamlit, pandas, plotly, clickhouse-connect
    pip install streamlit pandas plotly clickhouse-connect
"""

from datetime import datetime, time, timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from clickhouse_connect import get_client

st.set_page_config(layout="wide", page_title="Post Hole Depth")
st.title("Post Hole Depth — Boxplots by Weld ID")


@st.cache_resource(show_spinner="Connecting to ClickHouse...")
def get_ch_client():
    cfg = st.secrets["clickhouse"]
    return get_client(
        host=cfg["host"],
        port=int(cfg.get("port", 8123)),
        username=cfg["username"],
        password=cfg["password"],
        database=cfg.get("database", "peep"),
    )


# Server-side aggregation: ClickHouse returns one row per (weld_id, FCU_status)
# with precomputed quantiles + count instead of every height sample.
STATS_QUERY = """
SELECT
    toInt32OrZero(toString(PROP_PART)) AS weld_id,
    if(KAFKA_TIMESTAMP BETWEEN {b_start:DateTime} AND {b_end:DateTime},
       'Before', 'After')              AS FCU_status,
    count()                            AS n,
    avg(height)                        AS mean,
    stddevSamp(height)                 AS std,
    min(height)                        AS min_v,
    max(height)                        AS max_v,
    quantilesExact(0.25, 0.5, 0.75)(height) AS quart
FROM peep.time_series
ARRAY JOIN TRACE_VALUES AS height
WHERE TRACE_TAG = 'Post.WeldHeight'
  AND EQUIPMENT LIKE {laser_pattern:String}
  AND ((KAFKA_TIMESTAMP BETWEEN {b_start:DateTime} AND {b_end:DateTime})
    OR (KAFKA_TIMESTAMP BETWEEN {a_start:DateTime} AND {a_end:DateTime}))
GROUP BY weld_id, FCU_status
HAVING weld_id > 0
ORDER BY FCU_status, weld_id
SETTINGS allow_experimental_analyzer = 1
"""

# Pull a bounded set of outlier samples per (weld_id, FCU_status), only when needed.
# Uses the per-group IQR computed inline so we don't ship the whole distribution.
OUTLIERS_QUERY = """
WITH per_weld AS (
    SELECT
        toInt32OrZero(toString(PROP_PART)) AS weld_id,
        if(KAFKA_TIMESTAMP BETWEEN {b_start:DateTime} AND {b_end:DateTime},
           'Before', 'After')              AS FCU_status,
        quantilesExact(0.25, 0.75)(height) AS qq
    FROM peep.time_series
    ARRAY JOIN TRACE_VALUES AS height
    WHERE TRACE_TAG = 'Post.WeldHeight'
      AND EQUIPMENT LIKE {laser_pattern:String}
      AND ((KAFKA_TIMESTAMP BETWEEN {b_start:DateTime} AND {b_end:DateTime})
        OR (KAFKA_TIMESTAMP BETWEEN {a_start:DateTime} AND {a_end:DateTime}))
    GROUP BY weld_id, FCU_status
    HAVING weld_id > 0
),
samples AS (
    SELECT
        toInt32OrZero(toString(PROP_PART)) AS weld_id,
        if(KAFKA_TIMESTAMP BETWEEN {b_start:DateTime} AND {b_end:DateTime},
           'Before', 'After')              AS FCU_status,
        height
    FROM peep.time_series
    ARRAY JOIN TRACE_VALUES AS height
    WHERE TRACE_TAG = 'Post.WeldHeight'
      AND EQUIPMENT LIKE {laser_pattern:String}
      AND ((KAFKA_TIMESTAMP BETWEEN {b_start:DateTime} AND {b_end:DateTime})
        OR (KAFKA_TIMESTAMP BETWEEN {a_start:DateTime} AND {a_end:DateTime}))
)
SELECT s.weld_id, s.FCU_status, s.height
FROM samples AS s
INNER JOIN per_weld AS p USING (weld_id, FCU_status)
WHERE s.height < (p.qq[1] - 1.5 * (p.qq[2] - p.qq[1]))
   OR s.height > (p.qq[2] + 1.5 * (p.qq[2] - p.qq[1]))
LIMIT {outlier_cap:UInt32} BY s.weld_id, s.FCU_status
SETTINGS allow_experimental_analyzer = 1
"""


@st.cache_data(show_spinner="Querying ClickHouse...", ttl=300)
def fetch_stats(
    laser: int,
    b_start: datetime,
    b_end: datetime,
    a_start: datetime,
    a_end: datetime,
) -> pd.DataFrame:
    client = get_ch_client()
    df = client.query_df(
        STATS_QUERY,
        parameters={
            "laser_pattern": f"%Laser{laser}%",
            "b_start": b_start, "b_end": b_end,
            "a_start": a_start, "a_end": a_end,
        },
    )
    if df.empty:
        return df
    quart = pd.DataFrame(df["quart"].tolist(), columns=["q1", "median", "q3"])
    df = pd.concat([df.drop(columns=["quart"]), quart], axis=1)
    df["weld_id"] = df["weld_id"].astype(int)
    return df


@st.cache_data(show_spinner="Fetching outliers...", ttl=300)
def fetch_outliers(
    laser: int,
    b_start: datetime,
    b_end: datetime,
    a_start: datetime,
    a_end: datetime,
    outlier_cap: int = 100,
) -> pd.DataFrame:
    client = get_ch_client()
    df = client.query_df(
        OUTLIERS_QUERY,
        parameters={
            "laser_pattern": f"%Laser{laser}%",
            "b_start": b_start, "b_end": b_end,
            "a_start": a_start, "a_end": a_end,
            "outlier_cap": int(outlier_cap),
        },
    )
    if df.empty:
        return df
    df["weld_id"] = df["weld_id"].astype(int)
    return df


def snap_hour(dt: datetime) -> datetime:
    return dt.replace(minute=0, second=0, microsecond=0)


# --- Sidebar controls --------------------------------------------------------
st.sidebar.header("Filters")
laser = st.sidebar.selectbox("Laser", [1, 2], index=0)

# Sensible defaults: Before = 7 days ending yesterday, After = today's last 7 days
today = datetime.now().date()
default_b_start = today - timedelta(days=14)
default_b_end = today - timedelta(days=8)
default_a_start = today - timedelta(days=7)
default_a_end = today

st.sidebar.subheader("Before window")
b_start_d = st.sidebar.date_input("Start date", default_b_start, key="bs_d")
b_end_d = st.sidebar.date_input("End date", default_b_end, key="be_d")

st.sidebar.subheader("After window")
a_start_d = st.sidebar.date_input("Start date", default_a_start, key="as_d")
a_end_d = st.sidebar.date_input("End date", default_a_end, key="ae_d")

st.sidebar.subheader("Display")
show_outliers = st.sidebar.checkbox("Show outliers", value=False,
    help="Extra query — adds a few seconds.")
outlier_cap = st.sidebar.number_input(
    "Max outliers per box", 10, 1000, 100, step=10, disabled=not show_outliers
)
shared_y = st.sidebar.checkbox("Shared Y axis (Before/After)", value=True)

# Snap to whole hours so the cache hits when re-running with same dates.
b_start = snap_hour(datetime.combine(b_start_d, time(0, 0)))
b_end = snap_hour(datetime.combine(b_end_d, time(23, 0)))
a_start = snap_hour(datetime.combine(a_start_d, time(0, 0)))
a_end = snap_hour(datetime.combine(a_end_d, time(23, 0)))

if b_start >= b_end:
    st.sidebar.error("Before start must be earlier than Before end.")
    st.stop()
if a_start >= a_end:
    st.sidebar.error("After start must be earlier than After end.")
    st.stop()

# --- Load --------------------------------------------------------------------
stats = fetch_stats(laser, b_start, b_end, a_start, a_end)

if stats.empty:
    st.warning("No rows matched the selected laser + date windows.")
    st.stop()

outliers = pd.DataFrame()
if show_outliers:
    outliers = fetch_outliers(laser, b_start, b_end, a_start, a_end, outlier_cap)

before_stats = stats[stats["FCU_status"] == "Before"]
after_stats = stats[stats["FCU_status"] == "After"]

all_weld_ids = sorted(stats["weld_id"].unique().tolist())
weld_id_str = [str(w) for w in all_weld_ids]

if shared_y:
    y_min = stats["min_v"].min()
    y_max = stats["max_v"].max()
    y_pad = (y_max - y_min) * 0.05 if y_max > y_min else 1.0
    y_range = [y_min - y_pad, y_max + y_pad]
else:
    y_range = None


def make_box(side_stats: pd.DataFrame, side_outliers: pd.DataFrame,
             line_color: str, fill_color: str) -> go.Figure:
    """Build a Plotly box trace from precomputed quantiles, plus optional outlier scatter."""
    fig = go.Figure()
    if side_stats.empty:
        return fig
    fig.add_trace(go.Box(
        x=side_stats["weld_id"].astype(str),
        q1=side_stats["q1"],
        median=side_stats["median"],
        q3=side_stats["q3"],
        lowerfence=side_stats["min_v"],
        upperfence=side_stats["max_v"],
        mean=side_stats["mean"],
        sd=side_stats["std"],
        boxmean=True,
        line=dict(color=line_color),
        fillcolor=fill_color,
    ))
    if not side_outliers.empty:
        fig.add_trace(go.Scatter(
            x=side_outliers["weld_id"].astype(str),
            y=side_outliers["height"],
            mode="markers",
            marker=dict(color="grey", size=3, opacity=0.5),
            name="outliers",
            showlegend=False,
        ))
    fig.update_xaxes(type="category", categoryorder="array",
                     categoryarray=weld_id_str, title="Weld ID")
    fig.update_yaxes(title="Depth", range=y_range)
    fig.update_layout(height=550, margin=dict(l=40, r=20, t=20, b=40), showlegend=False)
    return fig


before_outliers = outliers[outliers["FCU_status"] == "Before"] if not outliers.empty else outliers
after_outliers = outliers[outliers["FCU_status"] == "After"] if not outliers.empty else outliers

c1, c2 = st.columns(2)
with c1:
    st.subheader(
        f"Laser {laser} — Before  ({int(before_stats['n'].sum()):,} pts)"
    )
    st.caption(f"{b_start:%Y-%m-%d %H:%M} → {b_end:%Y-%m-%d %H:%M}")
    if before_stats.empty:
        st.info("No data in Before window.")
    else:
        st.plotly_chart(
            make_box(before_stats, before_outliers, "steelblue", "rgba(70,130,180,0.3)"),
            width="stretch",
        )

with c2:
    st.subheader(
        f"Laser {laser} — After  ({int(after_stats['n'].sum()):,} pts)"
    )
    st.caption(f"{a_start:%Y-%m-%d %H:%M} → {a_end:%Y-%m-%d %H:%M}")
    if after_stats.empty:
        st.info("No data in After window.")
    else:
        st.plotly_chart(
            make_box(after_stats, after_outliers, "seagreen", "rgba(46,139,87,0.3)"),
            width="stretch",
        )

summary = (
    stats[["FCU_status", "weld_id", "n", "mean", "median", "std", "min_v", "max_v"]]
    .rename(columns={"n": "count", "min_v": "min", "max_v": "max"})
    .round(4)
    .reset_index(drop=True)
)

with st.expander("Per-weld summary stats"):
    st.dataframe(summary, width="stretch")

with st.expander("Aggregated stats (averaged across welds)"):
    agg = (
        summary.groupby("FCU_status")[["mean", "median", "std", "min", "max"]]
        .mean()
        .round(4)
    )
    agg.columns = ["mean_of_means", "mean_of_medians", "mean_of_std",
                   "mean_of_mins", "mean_of_maxes"]
    st.dataframe(agg, width="stretch")

    if {"Before", "After"}.issubset(agg.index):
        diff = (agg.loc["After"] - agg.loc["Before"]).to_frame("After − Before").T.round(4)
        st.subheader("Difference (After − Before)")
        st.dataframe(diff, width="stretch")
    else:
        st.info("Need both Before and After data to compute a difference.")
