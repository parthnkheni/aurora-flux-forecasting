#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Merge 2-second POES data with 1-minute OMNI solar wind history.

Inputs
------
POES_2s_201401.csv
    Time, E4_0, E4_90, L, MLT, probe  (2-second cadence, L in [3,9])

OMNI_SW_Params_interpolated.csv
    Time, flow_speed, Vx, Vy, Vz, F, BX_GSE, BY_GSE, BZ_GSE,
          BY_GSM, BZ_GSM, proton_density, Pressure, T, E
    (1-minute cadence, interpolated / gap-filled)

Output
------
whole_set_parth_2s_q90.csv
    Time, [4h of OMNI history every 5 minutes] + L, MLT, E4_0, E4_90, probe
"""

import pandas as pd
import numpy as np

# ---------- CONFIG ----------
POES_FILE = "POES_2s_201401.csv"
OMNI_FILE = "OMNI_SW_Params_interpolated.csv"
OUT_FILE  = "whole_set_parth_2s_q90.csv"

HISTORY_MINUTES = 240   # 4 hours back
CADENCE_MIN     = 5     # take every 5th minute in that window

datatype_columns = [
    "flow_speed",
    "Vx", "Vy", "Vz",
    "F",
    "BX_GSE", "BY_GSE", "BZ_GSE",
    "BY_GSM", "BZ_GSM",
    "proton_density",
    "Pressure",
    "T",
    "E",
]

# ---------- LOAD ----------
print(f"[info] loading POES: {POES_FILE}")
poes_data = pd.read_csv(POES_FILE, parse_dates=["Time"])

print(f"[info] loading OMNI: {OMNI_FILE}")
omni_data = pd.read_csv(OMNI_FILE, parse_dates=["Time"])

poes_data = poes_data.sort_values("Time").reset_index(drop=True)
omni_data = omni_data.sort_values("Time").reset_index(drop=True)

omni_minutes = omni_data["Time"].dt.floor("min")
time_to_index = {t: idx for idx, t in enumerate(omni_minutes)}

print(f"[diag] POES rows: {len(poes_data)}")
print(f"[diag] OMNI rows: {len(omni_data)}")
print(f"[diag] OMNI time range: {omni_data['Time'].min()} -> {omni_data['Time'].max()}")

# ---------- MERGE LOOP ----------
output_rows = []

for idx, row in poes_data.iterrows():
    current_time = row["Time"]

    # Match this 2-s sample to its containing minute
    minute_key = current_time.floor("min")
    omni_idx = time_to_index.get(minute_key, None)

    if omni_idx is None:
        continue

    if omni_idx < HISTORY_MINUTES:
        # Not enough 4h history yet
        continue

    # 4h window ending at this minute
    start = omni_idx - HISTORY_MINUTES
    end   = omni_idx + 1  

    sliced = omni_data.iloc[start:end:CADENCE_MIN][datatype_columns]
    if sliced.empty:
        continue

    flattened = []
    for col in datatype_columns:
        flattened.extend(sliced[col].values)

    output_row = [
        current_time.strftime("%Y-%m-%d %H:%M:%S"),
        *flattened,
        row["L"],
        row["MLT"],
        row["E4_0"],
        row["E4_90"],
        row["probe"],
    ]
    output_rows.append(output_row)

    if (idx + 1) % 50000 == 0:
        print(f"[diag] processed {idx+1} POES rows... current kept = {len(output_rows)}")

# ---------- SAVE ----------
print(f"[diag] total merged rows: {len(output_rows)}")

if not output_rows:
    print("[warn] No merged rows created. Check that POES and OMNI time ranges overlap.")
else:
    headers = ["Time"]
    for col in datatype_columns:
        for j in range(-HISTORY_MINUTES, 1, CADENCE_MIN):
            headers.append(f"{col} T{j}")  # e.g., flow_speed T-240

    headers.extend(["L", "MLT", "E4_0", "E4_90", "probe"])

    output_df = pd.DataFrame(output_rows, columns=headers)
    output_df.to_csv(OUT_FILE, index=False)
    print(f"[info] wrote merged dataset to {OUT_FILE}")
