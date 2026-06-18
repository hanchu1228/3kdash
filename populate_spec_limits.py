"""
Weld fail heatmap (PMW1-03000/03250).

Layout matches the physical module: 4 rows x 13 welds, numbered 1-52.
Pulls deduped fails from peep.result_prop and renders a per-weld count grid.

Run from the parent dir:
    streamlit run posthole_dashboard.py
"""

from datetime import datetime, time, timedelta

import clickhouse_connect
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(layout="wide", page_title="Weld fail heatmap")
st.title("Weld fail heatmap — PMW1-03000/03250")

CH_CONFIG = dict(
    host=st.secrets["clickhouse"]["host"],
    port=int(st.secrets["clickhouse"].get("port", 8123)),
    username=st.secrets["clickhouse"]["username"],
    password=st.secrets["clickhouse"]["password"],
    database=st.secrets["clickhouse"].get("database", "peep"),
)

WELD_LAYOUT = np.array([
    [ 1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13],
    [14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26],
    [27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39],
    [40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52],
])


@st.cache_resource(show_spinner="Connecting to ClickHouse...")
def get_ch_client():
    return clickhouse_connect.get_client(**CH_CONFIG)


# Welds 1-7 of each row are Laser 1 (cols 0-6); 8-13 are Laser 2 (cols 7-12).
LASER_COL_RANGES = {"Laser 1": (0, 7), "Laser 2 ": (7, 13)}

SHALLOWS_TAG = "In.WeldDepth.SumErrorsLengthExcessValue"
BLOWOUTS_TAG = "Post.HoleDepth.SumErrorsLengthExcessValue"


@st.cache_data(ttl=300, show_spinner="Fetching weld fails...")
def fetch_task_fails(start: datetime, end: datetime) -> pd.DataFrame:
    """Per-row deduped weld fails — one row per (SERIAL_NUMBER, PROP_PART).
    Heatmap and data preview both consume this dataframe directly.
    """
    client = get_ch_client()
    q = """
    SELECT
        rp.SERIAL_NUMBER                                    AS SERIAL_NUMBER,
        rp.PROP_PART                                        AS PROP_PART,
        argMax(rp.PROP_TAG,            rp.PROP_VALUE_FLOAT) AS PROP_TAG,
        argMax(RIGHT(rp.EQUIPMENT, 1), rp.PROP_VALUE_FLOAT) AS Laser,
        max(rp.PROP_VALUE_FLOAT)                            AS Value,
        argMax(rp.PROP_TIME,           rp.PROP_VALUE_FLOAT) AS PROP_TIME,
        argMax(rp.ETL_TIME,            rp.PROP_VALUE_FLOAT) AS OCT_ETL_TIME
    FROM peep.result_prop AS rp
    WHERE rp.PROP_TAG IN (
            'Post.HoleDepth.SumErrorsLengthExcessValue',
            'In.WeldDepth.SumErrorsLengthExcessValue'
          )
      AND rp.PROP_VALUE_FLOAT > 0
      AND rp.PROP_VALUE_FLOAT != 58.5
      AND rp.PROP_TIME BETWEEN {start:DateTime} AND {end:DateTime}
    GROUP BY rp.SERIAL_NUMBER, rp.PROP_PART
    ORDER BY rp.SERIAL_NUMBER
    """
    return client.query_df(q, parameters={"start": start, "end": end})


def split_by_tag(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split deduped rows into per-row shallow / blowout frames, each with weld_id.
    Since the SQL partitions by (SERIAL_NUMBER, PROP_PART), every (serial, weld)
    contributes to exactly ONE of these — so shallows + blowouts == total fails.
    """
    if rows.empty:
        return rows.copy(), rows.copy()
    df = rows.copy()
    df["weld_id"] = pd.to_numeric(df["PROP_PART"], errors="coerce").astype("Int64")
    df = df[df["weld_id"].between(1, 52)]
    shallows_rows = df[df["PROP_TAG"] == SHALLOWS_TAG].reset_index(drop=True)
    blowouts_rows = df[df["PROP_TAG"] == BLOWOUTS_TAG].reset_index(drop=True)
    return shallows_rows, blowouts_rows


def per_weld_counts(per_row: pd.DataFrame, count_col: str) -> pd.DataFrame:
    """For each weld_id: distinct-serial count (pivot-style) + nested rows."""
    if per_row.empty:
        return pd.DataFrame(columns=["weld_id", count_col, "rows"])
    sub_by_weld = {
        int(wid): g.reset_index(drop=True)
        for wid, g in per_row.groupby("weld_id")
    }
    out = pd.DataFrame({
        "weld_id": list(sub_by_weld.keys()),
        count_col: [g["SERIAL_NUMBER"].nunique() for g in sub_by_weld.values()],
        "rows": list(sub_by_weld.values()),
    })
    return out.sort_values("weld_id").reset_index(drop=True)


def counts_to_grid(df: pd.DataFrame) -> np.ndarray:
    counts = {}
    if not df.empty:
        counts = dict(zip(df["weld_id"].astype(int), df["fails"].astype(int)))
    return np.array([[counts.get(int(w), 0) for w in row] for row in WELD_LAYOUT], dtype=float)


def apply_laser_mask(grid: np.ndarray, laser: str) -> np.ndarray:
    """Set welds outside the selected laser band to NaN so they render as blanks."""
    if laser not in LASER_COL_RANGES:
        return grid
    lo, hi = LASER_COL_RANGES[laser]
    masked = grid.copy()
    masked[:, :lo] = np.nan
    masked[:, hi:] = np.nan
    return masked


LASER1_COLOR = "rgba(46,139,87,0.95)"   # seagreen
LASER2_COLOR = "rgba(70,130,180,0.95)"  # steelblue


def render_heatmap(grid: np.ndarray, title: str):
    text_grid = np.array([
        [f"<b>#{int(WELD_LAYOUT[i, j])}</b><br>{int(grid[i, j])}"
         if not np.isnan(grid[i, j]) else ""
         for j in range(WELD_LAYOUT.shape[1])]
        for i in range(WELD_LAYOUT.shape[0])
    ])
    valid = grid[~np.isnan(grid)]
    zmax = max(int(valid.max()), 1) if valid.size else 1
    fig = go.Figure(go.Heatmap(
        z=grid,
        text=text_grid,
        texttemplate="%{text}",
        textfont=dict(size=11),
        colorscale="RdYlGn_r",
        zmin=0,
        zmax=zmax,
        customdata=WELD_LAYOUT,
        hovertemplate="weld %{customdata}<br>fails: %{z}<extra></extra>",
        hoverongaps=False,
        colorbar=dict(title="fails"),
    ))
    # Laser-zone overlays: left half (cols 0-6) = Laser 1, right half (7-12) = Laser 2.
    n_rows = WELD_LAYOUT.shape[0]
    fig.add_shape(
        type="rect",
        x0=-0.5, x1=6.5, y0=-0.5, y1=n_rows - 0.5,
        line=dict(color=LASER1_COLOR, width=4),
        fillcolor="rgba(0,0,0,0)",
        layer="above",
    )
    fig.add_shape(
        type="rect",
        x0=6.5, x1=12.5, y0=-0.5, y1=n_rows - 0.5,
        line=dict(color=LASER2_COLOR, width=4),
        fillcolor="rgba(0,0,0,0)",
        layer="above",
    )
    # autorange='reversed' means smaller y is at the top, so y=-0.95 is above row 0.
    fig.add_annotation(
        x=3, y=-0.95, text="<b>Laser 1</b>",
        showarrow=False, font=dict(color=LASER1_COLOR, size=13),
    )
    fig.add_annotation(
        x=9.5, y=-0.95, text="<b>Laser 2</b>",
        showarrow=False, font=dict(color=LASER2_COLOR, size=13),
    )
    fig.update_layout(
        title=title,
        height=420,
        yaxis=dict(autorange="reversed", showticklabels=False, scaleanchor="x", scaleratio=0.55),
        xaxis=dict(showticklabels=False, range=[-0.6, 12.6]),
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig


today = datetime.now().date()
default_start = today - timedelta(days=7)
default_end = today

dc1, dc2, dc3, dc4 = st.columns([1, 1, 1, 1])
start_d = dc1.date_input("Start date", default_start, key="pc_hm_start_d")
start_t = dc2.time_input("Start time", time(0, 0), key="pc_hm_start_t")
end_d = dc3.date_input("End date", default_end, key="pc_hm_end_d")
end_t = dc4.time_input("End time", time(23, 59), key="pc_hm_end_t")

start_dt = datetime.combine(start_d, start_t).replace(second=0, microsecond=0)
end_dt = datetime.combine(end_d, end_t).replace(second=0, microsecond=0)

if start_dt >= end_dt:
    st.error("Start must be earlier than end.")
    st.stop()

laser_sel = st.selectbox(
    "Laser",
    ["All", "Laser 1 (welds 1-7)", "Laser 2 (welds 8-13)"],
    index=0,
    key="pc_hm_laser",
    help="Client-side mask — welds outside the chosen laser band are blanked out.",
)

sig = f"{start_dt:%Y%m%d%H%M}_{end_dt:%Y%m%d%H%M}_{laser_sel}"

task_rows = pd.DataFrame()
shallows_rows = pd.DataFrame()
blowouts_rows = pd.DataFrame()
shallows_pw = pd.DataFrame(columns=["weld_id", "shallows", "rows"])
blowouts_pw = pd.DataFrame(columns=["weld_id", "blowouts", "rows"])
try:
    task_rows = fetch_task_fails(start_dt, end_dt)
    shallows_rows, blowouts_rows = split_by_tag(task_rows)
    shallows_pw = per_weld_counts(shallows_rows, "shallows")
    blowouts_pw = per_weld_counts(blowouts_rows, "blowouts")

    shallow_grid = apply_laser_mask(
        counts_to_grid(shallows_pw.rename(columns={"shallows": "fails"})),
        laser_sel,
    )
    blowout_grid = apply_laser_mask(
        counts_to_grid(blowouts_pw.rename(columns={"blowouts": "fails"})),
        laser_sel,
    )

    title_range = f"{start_dt:%Y-%m-%d %H:%M} → {end_dt:%Y-%m-%d %H:%M}"

    st.plotly_chart(
        render_heatmap(shallow_grid, f"Shallows  ({title_range})"),
        width="stretch",
        key=f"hm_shallows_{sig}",
    )
    valid_s = shallow_grid[~np.isnan(shallow_grid)]
    st.caption(
        f"{int(valid_s.sum()):,} shallow fails across {int((valid_s > 0).sum())} welds"
    )

    st.plotly_chart(
        render_heatmap(blowout_grid, f"Blowouts  ({title_range})"),
        width="stretch",
        key=f"hm_blowouts_{sig}",
    )
    valid_b = blowout_grid[~np.isnan(blowout_grid)]
    st.caption(
        f"{int(valid_b.sum()):,} blowout fails across {int((valid_b > 0).sum())} welds"
    )
except Exception as e:
    st.error(f"Task heatmap failed: {e}")

st.caption(
    "One row per (SERIAL_NUMBER, PROP_PART) from `peep.result_prop` — each serial is bucketed "
    "into whichever tag had the higher PROP_VALUE_FLOAT at that weld, then counted. "
    "Shallows + blowouts == total unique-serial fails per weld (matches the Excel pivot). "
    "Laser filter is a visual mask; the green/blue borders mark Laser 1 (welds 1-7) and "
    "Laser 2 (welds 8-13) regardless of the mask."
)

with st.expander("Data preview", expanded=False):
    tabs_to_build = [
        ("Shallows (per weld)", "shallows", shallows_pw, shallows_rows),
        ("Blowouts (per weld)", "blowouts", blowouts_pw, blowouts_rows),
    ]
    tab_objs = st.tabs([t[0] for t in tabs_to_build])
    for tab, (_, count_col, pw_df, raw_rows) in zip(tab_objs, tabs_to_build):
        with tab:
            if pw_df.empty:
                st.info(f"No {count_col} in the selected window.")
                continue
            summary = pw_df[["weld_id", count_col]].copy()
            st.caption(
                f"{int(summary[count_col].sum()):,} {count_col} across {len(summary)} welds"
            )
            st.dataframe(summary, width="stretch", hide_index=True)

            weld_choice = st.selectbox(
                f"Drill into weld_id ({count_col})",
                summary["weld_id"].tolist(),
                key=f"pc_hm_drill_{count_col}_{sig}",
            )
            sub = pw_df.loc[pw_df["weld_id"] == weld_choice, "rows"].iloc[0]
            st.caption(f"{len(sub):,} {count_col} rows for weld {weld_choice}")
            st.dataframe(sub, width="stretch", hide_index=True)

            st.download_button(
                f"Download {count_col} rows (all welds) CSV",
                raw_rows.to_csv(index=False).encode("utf-8"),
                file_name=f"weld_{count_col}_rows_{sig}.csv",
                mime="text/csv",
                key=f"dl_{count_col}_{sig}",
            )
