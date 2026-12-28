#!/usr/bin/env python3
"""Sanity-check wrfinput_d02 ocean SST to catch coastal 0 K / land-mask bugs before wrf.exe."""

import sys
import numpy as np
import xarray as xr


def main() -> None:
    path = sys.argv[1]
    ds = xr.open_dataset(path)
    sst = ds["SST"].isel(Time=0).values
    landmask = ds["LANDMASK"].isel(Time=0).values
    water = landmask == 0

    if not water.any():
        raise RuntimeError("No ocean grid points found in wrfinput_d02!")

    water_sst = sst[water]
    min_k, max_k, mean_k = float(water_sst.min()), float(water_sst.max()), float(water_sst.mean())
    print(
        f"[SST CHECK] Ocean pts={int(water.sum())}: "
        f"min={min_k-273.15:.2f} C, mean={mean_k-273.15:.2f} C, max={max_k-273.15:.2f} C"
    )
    if min_k < 295.0 or max_k > 306.0:
        raise AssertionError(
            f"Coastal SST anomaly detected ({min_k:.2f} K .. {max_k:.2f} K) — aborting before wrf.exe!"
        )
    ds.close()


if __name__ == "__main__":
    main()
