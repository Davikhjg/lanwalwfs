#!/usr/bin/env python3
"""Fetch NOAA CRW 5km SST (PacIOOS ERDDAP, live or historical D-1), extrapolate coast, write WPS Intermediate v5 (lev=200100)."""

import argparse
from datetime import datetime, timedelta
from pathlib import Path
import struct
import tempfile
import numpy as np
import requests
from scipy.ndimage import distance_transform_edt
import xarray as xr

LAT_MIN, LAT_MAX = -17.0, -2.0
LON_MIN, LON_MAX = -44.0, -28.0


def build_erddap_url(t0: datetime, historical: bool) -> str:
    if historical:
        # Use D-1 12:00Z to guarantee zero future data leakage in hindcasts
        sst_day = (t0 - timedelta(days=1)).strftime("%Y-%m-%dT12:00:00Z")
        t_sel = f"({sst_day})"
    else:
        t_sel = "last"
    return (
        "https://pae-paha.pacioos.hawaii.edu/erddap/griddap/dhw_5km.nc"
        f"?CRW_SST[{t_sel}][({LAT_MIN}):1:({LAT_MAX})][({LON_MIN}):1:({LON_MAX})]"
    )


def write_fortran_record(fh, payload: bytes) -> None:
    size = struct.pack(">I", len(payload))
    fh.write(size)
    fh.write(payload)
    fh.write(size)


def write_wps_intermediate_sst(
    out_path: Path,
    hdate: str,
    lats: np.ndarray,
    lons: np.ndarray,
    sst_kelvin: np.ndarray,
) -> None:
    """Write a single 2D SST field in WPS Intermediate Format v5 (big-endian, iproj=0, lev=200100)."""
    ny, nx = sst_kelvin.shape
    dlat = float(np.median(np.diff(lats)))
    dlon = float(np.median(np.diff(lons)))

    with out_path.open("wb") as fh:
        write_fortran_record(fh, struct.pack(">i", 5))
        rec2 = struct.pack(
            ">24sf32s9s25s46sfiii",
            hdate.encode("ascii").ljust(24)[:24],
            0.0,
            b"NOAA CRW 5km".ljust(32),
            b"SST".ljust(9),
            b"K".ljust(25),
            b"NOAA Coral Reef Watch 5km SST".ljust(46),
            200100.0,
            nx,
            ny,
            0,
        )
        write_fortran_record(fh, rec2)
        rec3 = struct.pack(
            ">8sfffff",
            b"SWCORNER",
            float(lats[0]),
            float(lons[0]),
            dlat,
            dlon,
            6367.470,
        )
        write_fortran_record(fh, rec3)
        write_fortran_record(fh, struct.pack(">i", 0))
        slab = np.ascontiguousarray(sst_kelvin, dtype=">f4")
        write_fortran_record(fh, slab.tobytes())


def fill_coastal_nans(arr: np.ndarray) -> np.ndarray:
    mask = ~np.isfinite(arr)
    if mask.all():
        raise RuntimeError("NOAA CRW SST grid contains only NaNs!")
    if not mask.any():
        return arr
    _, indices = distance_transform_edt(mask, return_indices=True)
    return arr[tuple(indices)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-date", required=True, help="YYYYMMDD_HH")
    ap.add_argument("--out-file", required=True)
    ap.add_argument("--historical", action="store_true", help="Fetch D-1 historical CRW 5km SST")
    args = ap.parse_args()

    t0 = datetime.strptime(args.init_date, "%Y%m%d_%H")
    hdate = t0.strftime("%Y-%m-%d_%H:00:00")
    url = build_erddap_url(t0, args.historical)

    import time as _t
    urls = [url, url.replace("pae-paha.pacioos.hawaii.edu/erddap/griddap/dhw_5km.nc", "coastwatch.pfeg.noaa.gov/erddap/griddap/NOAA_DHW.nc")]
    r = None
    last_err = None
    for attempt in range(4):
        for u_try in urls:
            try:
                r = requests.get(u_try, timeout=75)
                if r.status_code == 200 and len(r.content) > 1000:
                    break
            except Exception as e:
                last_err = e
        if r is not None and r.status_code == 200 and len(r.content) > 1000:
            break
        _t.sleep(5 * (attempt + 1))
    if r is None or r.status_code != 200:
        raise RuntimeError(f"Falha NOAA CRW 5km apos retries: {last_err}")
    r.raise_for_status()

    with tempfile.NamedTemporaryFile(suffix=".nc") as tmp:
        tmp.write(r.content)
        tmp.flush()
        ds = xr.open_dataset(tmp.name)
        sst_c = ds["CRW_SST"].isel(time=0).values.astype(np.float64)
        lats = ds["latitude"].values.astype(np.float64)
        lons = ds["longitude"].values.astype(np.float64)
        ds.close()

    if lats[0] > lats[-1]:
        lats = lats[::-1]
        sst_c = sst_c[::-1, :]

    sst_k = fill_coastal_nans(sst_c) + 273.15
    assert 293.0 < float(np.nanmin(sst_k)) < 310.0, f"Unexpected min SST: {np.nanmin(sst_k)}"
    assert 293.0 < float(np.nanmax(sst_k)) < 310.0, f"Unexpected max SST: {np.nanmax(sst_k)}"

    out_path = Path(args.out_file)
    write_wps_intermediate_sst(out_path, hdate, lats, lons, sst_k)
    print(
        f"Wrote {out_path} ({sst_k.shape}, min={sst_k.min()-273.15:.2f} C, "
        f"max={sst_k.max()-273.15:.2f} C, lev=200100, hist={args.historical})"
    )


if __name__ == "__main__":
    main()
