"""
For each row in the Specifications CSV, overwrite LSL/USL with the
LOW_LIMIT/HIGH_LIMIT values from params_2185556-00-D.csv (matched on
Parameter = pb_name).

Rows where the parameter isn't in params keep their original spec LSL/USL.
A diagnostic column 'limits_source' shows whether each row was populated
from params or left as-is.

Output: Specifications-PLV1 Module---populated.csv
"""

from pathlib import Path

import pandas as pd

BASE = Path(r"c:\Users\hanchu\OneDrive - Tesla\Desktop\scripts")
PARAMS_PATH = BASE / "params_2185556-00-D.csv"
SPEC_PATH   = BASE / "Specifications-PLV1 Module---20_05_2026 3ph.csv"
OUT_PATH    = BASE / "Specifications-PLV1 Module---populated.csv"

params = pd.read_csv(PARAMS_PATH)
spec   = pd.read_csv(SPEC_PATH, encoding="utf-8-sig", low_memory=False)

# Spec file is padded with ~1M empty rows from Excel; drop them.
spec = spec[spec["parameter_code"].notna()].reset_index(drop=True)

params_lookup = (
    params[["pb_name", "LOW_LIMIT", "HIGH_LIMIT"]]
    .drop_duplicates(subset=["pb_name"])
    .set_index("pb_name")
)

low_map  = params_lookup["LOW_LIMIT"].to_dict()
high_map = params_lookup["HIGH_LIMIT"].to_dict()

matched_mask = spec["parameter_code"].isin(params_lookup.index)

spec["limits_source"] = "spec_original"
spec.loc[matched_mask, "limits_source"] = "params_csv"

spec.loc[matched_mask, "LSL"] = spec.loc[matched_mask, "parameter_code"].map(low_map)
spec.loc[matched_mask, "USL"] = spec.loc[matched_mask, "parameter_code"].map(high_map)

spec.to_csv(OUT_PATH, index=False)

print(f"Total spec rows:          {len(spec):,}")
print(f"Populated from params:    {matched_mask.sum():,}")
print(f"Left as spec original:    {(~matched_mask).sum():,}")
print(f"Wrote: {OUT_PATH.name}")
print()
print("Sample populated rows:")
print(spec.loc[matched_mask, ["parameter_code", "LSL", "USL", "limits_source"]].head(10).to_string(index=False))
