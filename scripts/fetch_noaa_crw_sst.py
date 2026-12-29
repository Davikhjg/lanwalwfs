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

    import socket, time as _t
    import urllib3.util.connection as _u3conn
    _u3conn.allowed_gai_family = lambda: socket.AF_INET  # força IPv4 (evita Errno 101 no Actions)

    t_sel = f"({(t0 - timedelta(days=1)).strftime('%Y-%m-%dT12:00:00Z')})" if args.historical else "last"
    urls = [
        url,
        f"https://coastwatch.pfeg.noaa.gov/erddap/griddap/NOAA_DHW.nc?CRW_SST[{t_sel}][({LAT_MAX}):1:({LAT_MIN})][({LON_MIN}):1:({LON_MAX})]",
        f"https://polarwatch.noaa.gov/erddap/griddap/NOAA_DHW.nc?CRW_SST[{t_sel}][({LAT_MAX}):1:({LAT_MIN})][({LON_MIN}):1:({LON_MAX})]",
    ]
    r = None
    last_err = None
    for attempt in range(3):
        for u_try in urls:
            try:
                resp = requests.get(u_try, timeout=45)
                if resp.status_code == 200 and len(resp.content) > 1000:
                    r = resp
                    break
                last_err = f"HTTP {resp.status_code} ({u_try.split('/')[2]})"
            except Exception as e:
                last_err = e
        if r is not None:
            break
        _t.sleep(4 * (attempt + 1))
    if r is None:
        print(f"[WARN] NOAA CRW 5km indisponivel ({last_err}) — seguindo com a TSM nativa do modelo!")
        return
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
