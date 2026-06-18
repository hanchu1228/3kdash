"""
Combined: correlate weld inputs vs OCT outputs vs prop-tag metrics.

Run from the parent dir:
    streamlit run posthole_dashboard.py
"""

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(layout="wide", page_title="Combined: inputs vs outputs")
st.title("Combined — Inputs vs OCT Outputs vs Prop Tags")

PROJECT_ROOT = Path(__file__).parent.parent
PARQUET_DIR = PROJECT_ROOT / "parquets"
PARQUET_DEFAULT = PARQUET_DIR / "allparams and prop tags.parquet"
PARQUET_LEGACY = PARQUET_DIR / "powercal_fail_x_weld41.parquet"

# Parameter columns (sourced from mos_taskevent.parameter_name pivot).
PARAM_COLS_NUM = [
    "OCT_Avg_Weld_Depth", "OCT_Min_Weld_Depth", "OCT_Max_Weld_Depth",
    "OCT_Length_Above_Limits", "OCT_Length_Below_Limits",
    "Weld_Attempts",
    "PowerCal_Core", "PowerCal_Ring",
    "X_Offset", "Y_Offset", "Z_Offset",
    "Pre-Z-Measurement_Height", "Pre-Z-Measurement_Angle",
    "AVG-Pre-Z-Measurement_Height",
]
PARAM_COLS_CAT = [
    "OCT_Result", "OCT_PostScan", "OCT_Recipe",
    "Weld_Recipe", "Weld_PF", "Laser_ID",
]

# Prop-tag columns (sourced from result_prop.PROP_TAG pivot, PROP_VALUE_FLOAT).
PROPTAG_COLS_NUM = [
    "Post.HoleDepth.SumErrorsLengthExcessValue",
    "In.WeldDepth.SumErrorsLengthExcessValue",
    "Post.WeldWidth.SumErrorsLengthExcessValue",
    "Post.WeldHeight.SumErrorsLength",
    "Post.Quality.SumErrorsLength",
    "Post.AngleSurface.SumErrorsLength",
    "In.ValidPointsPercentage.MeanErrorLimitExcessValue",
    "Post.HoleDepth.Mean", "Post.HoleDepth.MinValue", "Post.HoleDepth.MaxValue", "Post.HoleDepth.StandardDeviation",
    "Post.WeldWidth.Mean",
    "Post.Quality.Mean", "Post.Quality.MinValue", "Post.Quality.MaxValue", "Post.Quality.StandardDeviation",
    "Post.AngleSurface.Mean", "Post.AngleSurface.MinValue", "Post.AngleSurface.MaxValue", "Post.AngleSurface.StandardDeviation",
]

EXTRA_CAT = ["laser", "track", "taskresult"]


def _resolve_parquet() -> Path:
    if PARQUET_DEFAULT.exists():
        return PARQUET_DEFAULT
    if PARQUET_LEGACY.exists():
        st.sidebar.warning(
            f"Using legacy parquet {PARQUET_LEGACY.name}. "
            f"Run `python build_allparams_parquet.py` to generate the full dataset."
        )
        return PARQUET_LEGACY
    st.error(f"No parquet found at {PARQUET_DEFAULT} or {PARQUET_LEGACY}")
    st.stop()


@st.cache_data(show_spinner="Loading parquet...")
def load_df(path_str: str, mtime: float) -> pd.DataFrame:
    del mtime  # cache buster
    df = pd.read_parquet(path_str)

    for c in PARAM_COLS_NUM + PROPTAG_COLS_NUM:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Booleans expressed as strings in some columns.
    for c in ["OCT_Result", "OCT_PostScan"]:
        if c in df.columns and df[c].dtype == object:
            df[c] = (
                df[c].astype(str).str.upper()
                .map({"TRUE": True, "FALSE": False, "PASS": True, "FAIL": False})
                .astype("boolean")
            )

    if "oct_pass" not in df.columns and "OCT_Result" in df.columns:
        df["oct_pass"] = df["OCT_Result"].astype("boolean").fillna(False).astype(bool)
    if "oct_pass" in df.columns:
        df["oct_pass"] = df["oct_pass"].astype(bool)

    if "laser" in df.columns:
        df["laser"] = df["laser"].astype(str)

    return df


def pick_default(options, preferred, fallback_idx=0):
    if preferred in options:
        return preferred
    return options[fallback_idx] if options else None


parquet_path = _resolve_parquet()
df = load_df(str(parquet_path), parquet_path.stat().st_mtime)

# Numeric / categorical columns available in this parquet.
NUM_COLS_AVAILABLE = [c for c in (PARAM_COLS_NUM + PROPTAG_COLS_NUM) if c in df.columns]
# Auto-pick up any other numeric column the explicit lists missed.
auto_num = [
    c for c in df.columns
    if c not in NUM_COLS_AVAILABLE
    and c not in {"serial_number", "weld_number"}
    and pd.api.types.is_numeric_dtype(df[c])
]
NUM_COLS_AVAILABLE = NUM_COLS_AVAILABLE + auto_num

# Drop dead columns (zero std across the whole dataset) so they don't pollute
# the pickers — they'd just show points stacked at one value.
DEAD_COLS = [
    c for c in NUM_COLS_AVAILABLE
    if pd.api.types.is_numeric_dtype(df[c]) and float(pd.to_numeric(df[c], errors="coerce").std(skipna=True) or 0) == 0
]
LIVE_NUM_COLS = [c for c in NUM_COLS_AVAILABLE if c not in DEAD_COLS]

CAT_COLS_AVAILABLE = [c for c in (PARAM_COLS_CAT + EXTRA_CAT) if c in df.columns]

PARAM_NUM_AVAIL = [c for c in PARAM_COLS_NUM if c in df.columns]
PROPTAG_NUM_AVAIL = [c for c in PROPTAG_COLS_NUM if c in df.columns]

# --- Sidebar filters --------------------------------------------------------
st.sidebar.header("Filters")

# Time range filter — drives every section below (heatmap, scatter, matrix, hist).
if "last_event_time" in df.columns and df["last_event_time"].notna().any():
    times = pd.to_datetime(df["last_event_time"], errors="coerce").dropna()
    t_min = times.min().to_pydatetime()
    t_max = times.max().to_pydatetime()
    time_range = st.sidebar.slider(
        "Event time range",
        min_value=t_min,
        max_value=t_max,
        value=(t_min, t_max),
        format="MM/DD HH:mm",
        key="cb_time_range",
    )
else:
    time_range = None

lasers = sorted(df["laser"].dropna().unique().tolist()) if "laser" in df.columns else []
sel_lasers = st.sidebar.multiselect("Laser", lasers, default=lasers, key="cb_lasers")

tracks = sorted(df["track"].dropna().unique().tolist()) if "track" in df.columns else []
sel_tracks = st.sidebar.multiselect("Track", tracks, default=tracks, key="cb_tracks") if tracks else []

pass_filter = st.sidebar.radio(
    "OCT pass status",
    ["All", "Pass only", "Fail only"],
    index=0,
    key="cb_pass_filter",
)

hide_dead = st.sidebar.checkbox(
    "Hide zero-variance columns",
    value=True,
    help=f"{len(DEAD_COLS)} columns have a single value across all rows — hidden by default.",
    key="cb_hide_dead",
)

if st.sidebar.button("Reload parquet from disk", key="cb_reload"):
    st.cache_data.clear()
    st.rerun()

filt = df.copy()
if time_range is not None and "last_event_time" in filt.columns:
    t0, t1 = pd.Timestamp(time_range[0]), pd.Timestamp(time_range[1])
    filt = filt[(filt["last_event_time"] >= t0) & (filt["last_event_time"] <= t1)]
if sel_lasers and "laser" in filt.columns:
    filt = filt[filt["laser"].isin(sel_lasers)]
if sel_tracks and "track" in filt.columns:
    filt = filt[filt["track"].isin(sel_tracks)]
if pass_filter == "Pass only" and "oct_pass" in filt.columns:
    filt = filt[filt["oct_pass"]]
elif pass_filter == "Fail only" and "oct_pass" in filt.columns:
    filt = filt[~filt["oct_pass"]]

picker_cols = LIVE_NUM_COLS if hide_dead else NUM_COLS_AVAILABLE

t_sig = f"{time_range[0]}-{time_range[1]}" if time_range else "none"
sig = f"{t_sig}|{tuple(sel_lasers)}|{tuple(sel_tracks)}|{pass_filter}|{hide_dead}|{len(filt)}"

# --- Headline ---------------------------------------------------------------
c1, c2, c3 = st.columns(3)
c1.metric("Rows", f"{len(filt):,}")
c2.metric("Unique serials", f"{filt['serial_number'].nunique():,}" if "serial_number" in filt.columns else "—")
pr = filt["oct_pass"].mean() * 100 if "oct_pass" in filt.columns and len(filt) else 0
c3.metric("Pass rate", f"{pr:.1f}%")

st.caption(f"Source: {parquet_path.name}")

if len(filt) == 0:
    st.warning("No rows match the current filter.")
    st.stop()

# --- Interactive scatter ----------------------------------------------------
st.subheader("Scatter explorer")
st.caption("X/Y can be any parameter or prop-tag numeric column. Color by any categorical column.")

numeric_pickable = [c for c in picker_cols if c in filt.columns and filt[c].notna().any()]

if len(numeric_pickable) >= 2:
    cx, cy, cc = st.columns(3)

    default_x = pick_default(numeric_pickable, "Post.WeldWidth.Mean",
                             pick_default(numeric_pickable, "PowerCal_Core", 0))
    default_y = pick_default(numeric_pickable, "Post.HoleDepth.SumErrorsLengthExcessValue",
                             pick_default(numeric_pickable, "Pre-Z-Measurement_Height",
                                          1 if len(numeric_pickable) > 1 else 0))
    color_options = ["oct_pass"] + [c for c in CAT_COLS_AVAILABLE if c in filt.columns]
    color_options = [c for c in color_options if c in filt.columns or c == "oct_pass"]
    default_c = pick_default(color_options, "oct_pass", 0)

    x_axis = cx.selectbox("X", numeric_pickable,
                          index=numeric_pickable.index(default_x), key="cb_x")
    y_axis = cy.selectbox("Y", numeric_pickable,
                          index=numeric_pickable.index(default_y), key="cb_y")
    color_by = cc.selectbox("Color by", color_options,
                            index=color_options.index(default_c), key="cb_color")

    scatter_df = filt[filt[x_axis].notna() & filt[y_axis].notna()]
    st.caption(
        f"Plotting **{len(scatter_df):,}** of {len(filt):,} filtered rows "
        f"(rows missing X or Y are dropped). "
        f"X has {scatter_df[x_axis].nunique():,} distinct values, "
        f"Y has {scatter_df[y_axis].nunique():,}."
    )

    hover_extra = [c for c in ["serial_number", "weld_number", "laser", "track", "last_event_time"] if c in filt.columns]
    fig = px.scatter(
        scatter_df, x=x_axis, y=y_axis,
        color=scatter_df[color_by].astype(str),
        hover_data=hover_extra or None,
        opacity=0.6,
        render_mode="webgl",  # handles 60k+ points smoothly
    )
    fig.update_traces(marker=dict(size=6))
    fig.update_layout(height=600, legend_title=color_by, margin=dict(l=40, r=20, t=20, b=40))
    st.plotly_chart(fig, width="stretch",
                    key=f"scatter_{sig}_{x_axis}_{y_axis}_{color_by}")
else:
    st.info("Not enough numeric columns to plot.")

# --- Pass vs fail distribution ---------------------------------------------
st.subheader("Pass vs fail distributions")
dist_col = st.selectbox("Feature", numeric_pickable, index=0, key="cb_dist_pick")
if dist_col:
    color_series = filt["oct_pass"].astype(str) if "oct_pass" in filt.columns else None
    fig = px.histogram(
        filt, x=dist_col, color=color_series,
        barmode="overlay", opacity=0.6, nbins=40,
    )
    fig.update_layout(height=400, legend_title="oct_pass", margin=dict(l=40, r=20, t=20, b=40))
    st.plotly_chart(fig, width="stretch", key=f"hist_{sig}_{dist_col}")

# --- Raw preview ------------------------------------------------------------
with st.expander("Raw data (first 500 rows of filtered set)"):
    st.dataframe(filt.head(500), width="stretch", key=f"raw_{sig}")

with st.expander("Column inventory"):
    st.write({
        "parameter (numeric)": PARAM_NUM_AVAIL,
        "prop tag (numeric)": PROPTAG_NUM_AVAIL,
        "categorical": CAT_COLS_AVAILABLE,
        "auto-detected numeric": auto_num,
        "zero-variance (hidden)": DEAD_COLS,
    })
