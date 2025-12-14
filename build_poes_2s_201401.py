#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build a 2-second cadence POES CSV with:
    Time, E4_0, E4_90, L, MLT, probe

Design choices (from Luisa's notes):
- Keep POES at native ~2 s cadence (no 1-min downsampling).
- Keep 0-flux values (only < 0 treated as NaN).
- L < 0 set to NaN and in-filled with CubicSpline along each orbit.
- MLT kept as float hours in [0, 24), no interpolation.
- Do NOT drop rows just because flux is NaN here: this keeps a true 2 s grid.
  (You can drop NaNs later when you build the ML dataset.)
- Final CSV is sorted by UT and stacks all satellites.
"""

import numpy as np
import pandas as pd
import glob
import xarray as xr
import pyspedas as pys
from scipy.interpolate import CubicSpline

# ---------------- CONFIG ----------------
YEAR        = "2014"
START_DATE  = "2014-01-01"
END_DATE    = "2014-01-31"
POES_BASE   = "/projectnb/burbsp/big/SATELLITE/poes/processed/ngdc/uncorrected/full"
OUT_CSV     = "POES_2s_201401.csv"

# ---------------- MAIN ----------------
frames = []

day_list = pd.date_range(start=START_DATE, end=END_DATE, freq="D")

for day in day_list:
    ymd = day.strftime("%Y%m%d")
    print(f"Processing day {ymd} ...")

    pattern = f"{POES_BASE}/{YEAR}/**/*{ymd}*.nc"
    nc_files = glob.glob(pattern, recursive=True)

    if not nc_files:
        print(f"  No files found for {ymd}")
        continue

    for nc_path in nc_files:
        print(f"  file: {nc_path}")
        ds = xr.open_dataset(nc_path)

        # Raw variables
        L_pre     = ds["L_IGRF"].values.astype("float64")
        # MLT in hours; keep as float, do NOT make timedelta
        MLT_pre   = (ds["MLT"].values.astype("float32") / 1e9 / 3600.0)
        E4_0_pre  = ds["mep_ele_tel0_flux_e4"].values.astype("float64")
        E4_90_pre = ds["mep_ele_tel90_flux_e4"].values.astype("float64")
        time_arr  = ds["time"].values / 1000.0
        ds.close()

        # Convert times to pandas DateTimeIndex
        time_str = pys.time_string(time_arr, fmt="%Y-%m-%d %H:%M:%S")
        time_idx = pd.to_datetime(time_str)

        # --- Basic cleaning ---

        # Flux: keep zeros(not NaNs), treat negative values as missing
        E4_0_pre[E4_0_pre < 0] = np.nan
        E4_90_pre[E4_90_pre < 0] = np.nan

        # L-shell: negative values -> NaN, then spline-interpolate
        L_pre[L_pre < 0] = np.nan
        L_vals = L_pre.copy()
        ok = ~np.isnan(L_vals)

        if np.count_nonzero(ok) > 1:
            xp = np.where(ok)[0]
            fp = L_vals[ok]
            cs = CubicSpline(xp, fp)
            L_interp = cs(np.arange(len(L_vals))).astype("float32")
        else:
            L_interp = L_vals.astype("float32")

        # Assemble DataFrame for this file
        df_file = pd.DataFrame(
            {
                "E4_0": E4_0_pre,
                "E4_90": E4_90_pre,
                "L": L_interp,
                "MLT": MLT_pre,
            },
            index=time_idx,
        )

        df_file = df_file.sort_index().resample("2S").asfreq()

        # Tag satellite ID (probe)
        probe = nc_path.split("/")[-1].split("_")[1]
        df_file["probe"] = probe

        frames.append(df_file)

if not frames:
    print("No POES rows collected; nothing to write.")
else:
    df_out = pd.concat(frames)
    df_out = df_out.sort_index()
    df_out = df_out.reset_index().rename(columns={"index": "Time"})
    df_out.to_csv(OUT_CSV, index=False)
    print(f"\nWrote {len(df_out)} rows to {OUT_CSV}")
