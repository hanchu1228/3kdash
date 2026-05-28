"""
Pull the PMW1-03 weld JOIN (mos_taskevent x result_prop), pivot parameter_name
and PROP_TAG into wide columns keyed on (serial_number, weld_number), and write
'allparams and prop tags.parquet'. The Combined page reads from this file.

Re-run any time you want to refresh the dataset:
    python build_allparams_parquet.py
"""

import os
from pathlib import Path

import clickhouse_connect
import numpy as np
import pandas as pd

# Local script — reads creds from env vars. Set CH_PASSWORD before running, e.g.
#   PowerShell: $env:CH_PASSWORD = '...'
#   bash:       export CH_PASSWORD='...'
# Or source them from .streamlit/secrets.toml manually.
CH_CONFIG = dict(
    host=os.environ.get("CH_HOST", "fremgsprodchcluster.dbplatform.tesla.com"),
    port=int(os.environ.get("CH_PORT", "8123")),
    username=os.environ.get("CH_USERNAME", "hanchu"),
    password=os.environ["CH_PASSWORD"],
    database=os.environ.get("CH_DATABASE", "peep"),
)

ETL_TIME_FLOOR = "2026-05-21 15:00:00"
ACTOR_LIKE = "EFNV-EN1-PMW1-03%"

PARAMETER_NAMES = [
    "OCT_Result",
    "OCT_Avg_Weld_Depth",
    "OCT_Min_Weld_Depth",
    "OCT_Max_Weld_Depth",
    "OCT_Length_Above_Limits",
    "OCT_Length_Below_Limits",
    "OCT_PostScan",
    "OCT_Recipe",
    "Weld_Recipe",
    "Weld_PF",
    "Weld_Attempts",
    "Laser_ID",
    "PowerCal_Core",
    "PowerCal_Ring",
    "X_Offset",
    "Y_Offset",
    "Z_Offset",
    "Pre-Z-Measurement_Height",
    "Pre-Z-Measurement_Angle",
]

PROP_TAGS = [
    "Post.HoleDepth.SumErrorsLengthExcessValue",
    "In.WeldDepth.SumErrorsLengthExcessValue",
    "Post.WeldWidth.SumErrorsLengthExcessValue",
    "Post.WeldHeight.SumErrorsLength",
    "Post.Quality.SumErrorsLength",
    "Post.AngleSurface.SumErrorsLength",
    "In.ValidPointsPercentage.MeanErrorLimitExcessValue",
    "Post.HoleDepth.Mean",
    "Post.HoleDepth.MinValue",
    "Post.HoleDepth.MaxValue",
    "Post.HoleDepth.StandardDeviation",
    "Post.WeldWidth.Mean",
    "Post.Quality.Mean",
    "Post.Quality.MinValue",
    "Post.Quality.MaxValue",
    "Post.Quality.StandardDeviation",
    "Post.AngleSurface.Mean",
    "Post.AngleSurface.MinValue",
    "Post.AngleSurface.MaxValue",
    "Post.AngleSurface.StandardDeviation",
]


def _quote_list(items):
    return ", ".join(f"'{x}'" for x in items)


SQL = f"""
SELECT
    e.thingname                          AS serial_number,
    e.partnumber                         AS partnumber,
    e.taskresult                         AS taskresult,
    e.actorname                          AS actorname,
    e.parameter_name                     AS parameter_name,
    e.parameter_string_value             AS parameter_string_value,
    e.ETL_TIME                           AS event_etl_time,
    toInt32OrZero(r.PROP_PART)           AS weld_number,
    r.EQUIPMENT                          AS equipment,
    r.PROP_TAG                           AS prop_tag,
    r.PROP_VALUE_FLOAT                   AS prop_value_float
FROM peep.mos_taskevent AS e
INNER JOIN peep.result_prop AS r
       ON r.SERIAL_NUMBER = e.thingname
      AND extract(e.taskname, '([0-9]+)$') = r.PROP_PART
WHERE e.actorname LIKE '{ACTOR_LIKE}'
  AND e.ETL_TIME > '{ETL_TIME_FLOOR}'
  AND e.parameter_name IN ({_quote_list(PARAMETER_NAMES)})
  AND r.PROP_TAG       IN ({_quote_list(PROP_TAGS)})
"""


def fetch_raw() -> pd.DataFrame:
    client = clickhouse_connect.get_client(**CH_CONFIG)
    try:
        df = client.query_df(SQL)
    finally:
        client.close()
    print(f"raw rows: {len(df):,}")
    return df


def pivot(raw: pd.DataFrame) -> pd.DataFrame:
    if raw.empty:
        return raw

    key = ["serial_number", "weld_number"]

    # Per-(serial, weld) scalars (same value across the join fan-out).
    const = (
        raw.groupby(key, as_index=False)
        .agg(
            partnumber=("partnumber", "first"),
            taskresult=("taskresult", "first"),
            actorname=("actorname", "first"),
            equipment=("equipment", "first"),
            last_event_time=("event_etl_time", "max"),
        )
    )

    params = (
        raw.pivot_table(
            index=key,
            columns="parameter_name",
            values="parameter_string_value",
            aggfunc="first",
        )
        .reset_index()
    )
    params.columns.name = None

    tags = (
        raw.pivot_table(
            index=key,
            columns="prop_tag",
            values="prop_value_float",
            aggfunc="max",
        )
        .reset_index()
    )
    tags.columns.name = None

    wide = const.merge(params, on=key, how="left").merge(tags, on=key, how="left")

    # Coerce parameter_string_value columns to numeric where it makes sense.
    for col in PARAMETER_NAMES:
        if col not in wide.columns:
            continue
        coerced = pd.to_numeric(wide[col], errors="coerce")
        if coerced.notna().sum() >= 0.5 * wide[col].notna().sum():
            wide[col] = coerced

    # Derived helpers.
    if "OCT_Result" in wide.columns:
        wide["oct_pass"] = (
            wide["OCT_Result"].astype(str).str.upper().isin(["TRUE", "PASS", "1"])
        )

    # Laser convention: welds 1-7 of each row of 13 -> Laser 1; 8-13 -> Laser 2.
    wide["laser"] = np.where(((wide["weld_number"] - 1) % 13) < 7, 1, 2)

    # Track from the actorname suffix (-01 left, -02 right).
    wide["track"] = wide["actorname"].astype(str).str.extract(r"-(\d{2})$")[0]

    front = [
        "serial_number", "weld_number", "laser", "track",
        "partnumber", "taskresult", "actorname", "equipment", "last_event_time",
    ]
    front = [c for c in front if c in wide.columns]
    rest = [c for c in wide.columns if c not in front]
    return wide[front + rest]


def main():
    out_dir = Path(__file__).parent / "parquets"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "allparams and prop tags.parquet"
    raw = fetch_raw()
    wide = pivot(raw)
    wide.to_parquet(out_path, index=False)
    print(f"wrote: {out_path}")
    print(f"shape: {wide.shape}")
    print(f"columns: {list(wide.columns)}")


if __name__ == "__main__":
    main()
