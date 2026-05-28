"""
Compare PLV1 Module spec file vs params dump for 2185556-00-D.

Mapping between files:
    params.pb_name     <-> spec.Parameter
    params.LOW_LIMIT   <-> spec.LSL
    params.HIGH_LIMIT  <-> spec.USL
    params.EXPECT_VALUE<-> spec.Expected

Per-task params has duplicate rows (one per TASK_ID). We collapse to one row
per parameter using the first set of limits seen (limits should be stable per
parameter; if they aren't, that's its own data-quality flag).
"""

from pathlib import Path

import pandas as pd

BASE = Path(r"c:\Users\hanchu\OneDrive - Tesla\Desktop\scripts")
PARAMS_PATH = BASE / "params_2185556-00-D.csv"
SPEC_PATH   = BASE / "Specifications-PLV1 Module---20_05_2026 3ph.csv"

params = pd.read_csv(PARAMS_PATH)
spec   = pd.read_csv(SPEC_PATH, encoding="utf-8-sig")

# Collapse params to one row per parameter (taking the first occurrence).
params_u = (
    params[["pb_name", "LOW_LIMIT", "HIGH_LIMIT", "EXPECT_VALUE"]]
    .drop_duplicates(subset=["pb_name"])
    .rename(columns={
        "pb_name": "parameter",
        "LOW_LIMIT": "params_LSL",
        "HIGH_LIMIT": "params_USL",
        "EXPECT_VALUE": "params_expected",
    })
)

spec_u = (
    spec[["parameter_code", "LSL", "USL", "Expected"]]
    .drop_duplicates(subset=["parameter_code"])
    .rename(columns={
        "parameter_code": "parameter",
        "LSL": "spec_LSL",
        "USL": "spec_USL",
        "Expected": "spec_expected",
    })
)

params_set = set(params_u["parameter"])
spec_set   = set(spec_u["parameter"])

only_in_params = sorted(params_set - spec_set)
only_in_spec   = sorted(spec_set - params_set)
in_both        = sorted(params_set & spec_set)

merged = params_u.merge(spec_u, on="parameter", how="inner")
merged["params_LSL"]      = pd.to_numeric(merged["params_LSL"],      errors="coerce")
merged["params_USL"]      = pd.to_numeric(merged["params_USL"],      errors="coerce")
merged["params_expected"] = pd.to_numeric(merged["params_expected"], errors="coerce")
merged["spec_LSL"]        = pd.to_numeric(merged["spec_LSL"],        errors="coerce")
merged["spec_USL"]        = pd.to_numeric(merged["spec_USL"],        errors="coerce")
merged["spec_expected"]   = pd.to_numeric(merged["spec_expected"],   errors="coerce")


def vals_match(a, b):
    if pd.isna(a) and pd.isna(b):
        return True
    return a == b


merged["LSL_match"]      = merged.apply(lambda r: vals_match(r["params_LSL"],      r["spec_LSL"]),      axis=1)
merged["USL_match"]      = merged.apply(lambda r: vals_match(r["params_USL"],      r["spec_USL"]),      axis=1)
merged["expected_match"] = merged.apply(lambda r: vals_match(r["params_expected"], r["spec_expected"]), axis=1)

mismatches = merged[~(merged["LSL_match"] & merged["USL_match"] & merged["expected_match"])]


print("=" * 80)
print("SUMMARY")
print("=" * 80)
print(f"Parameters in params: {len(params_set):,}")
print(f"Parameters in spec:   {len(spec_set):,}")
print(f"In both:              {len(in_both):,}")
print(f"Only in params:       {len(only_in_params):,}")
print(f"Only in spec:         {len(only_in_spec):,}")
print(f"Limit/expected mismatches (rows in both, but values differ): {len(mismatches):,}")
print()

print("=" * 80)
print(f"ONLY IN params_2185556-00-D.csv (missing from spec) — {len(only_in_params)}")
print("=" * 80)
for p in only_in_params:
    print(f"  {p}")
print()

print("=" * 80)
print(f"ONLY IN spec (missing from params) — {len(only_in_spec)}")
print("=" * 80)
for p in only_in_spec:
    print(f"  {p}")
print()

print("=" * 80)
print(f"VALUE MISMATCHES — {len(mismatches)}")
print("=" * 80)
if len(mismatches):
    with pd.option_context("display.max_rows", None, "display.width", 200, "display.max_colwidth", 40):
        print(mismatches[[
            "parameter",
            "params_LSL", "spec_LSL", "LSL_match",
            "params_USL", "spec_USL", "USL_match",
            "params_expected", "spec_expected", "expected_match",
        ]].to_string(index=False))


only_in_params_path = BASE / "compare_only_in_params.csv"
only_in_spec_path   = BASE / "compare_only_in_spec.csv"
mismatches_path     = BASE / "compare_value_mismatches.csv"

pd.DataFrame({"parameter": only_in_params}).to_csv(only_in_params_path, index=False)
pd.DataFrame({"parameter": only_in_spec}).to_csv(only_in_spec_path,     index=False)
mismatches.to_csv(mismatches_path, index=False)

print()
print("Wrote:")
print(f"  {only_in_params_path.name}")
print(f"  {only_in_spec_path.name}")
print(f"  {mismatches_path.name}")
