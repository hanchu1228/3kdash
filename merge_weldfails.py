"""
Join weldfails520.csv with weldfailspeep.csv on (serial_number, weld_number).

- weldfails520:  weld number is embedded in task_name (e.g. 'CCS_Weld_37' -> 37)
- weldfailspeep: weld number is PROP_PART
- Inner join: only rows whose (serial, weld) exists in peep are kept.
- Output keeps every column from 520, plus Laser, PROP_TAG, prop_value from peep.

Note: peep has two rows per weld (In.WeldDepth + Post.HoleDepth), so each 520
row will match twice in the output — one per PROP_TAG.
"""

import pandas as pd

BASE = r"c:\Users\hanchu\OneDrive - Tesla\Desktop\scripts"

df520 = pd.read_csv(f"{BASE}\\weldfails520.csv")
dfpeep = pd.read_csv(f"{BASE}\\weldfailspeep.csv")

df520["weld_number"] = (
    df520["task_name"].str.extract(r"(\d+)$").astype("Int64")
)

dfpeep = dfpeep.rename(columns={
    "SERIAL_NUMBER": "serial_number",
    "PROP_PART": "weld_number",
})
dfpeep["weld_number"] = pd.to_numeric(dfpeep["weld_number"], errors="coerce").astype("Int64")

peep_subset = dfpeep[["serial_number", "weld_number", "Laser", "PROP_TAG", "prop_value"]]

merged = df520.merge(
    peep_subset,
    on=["serial_number", "weld_number"],
    how="inner",
)

out_path = f"{BASE}\\weldfails_merged.csv"
merged.to_csv(out_path, index=False)

print(f"520 rows:    {len(df520):,}")
print(f"peep rows:   {len(dfpeep):,}")
print(f"merged rows: {len(merged):,}")
print(f"wrote: {out_path}")
print()
print(merged.head(10))
