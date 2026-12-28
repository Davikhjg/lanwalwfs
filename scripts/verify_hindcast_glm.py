#!/usr/bin/env python3
"""Download real GOES-16/19 GLM flashes from AWS S3 for a hindcast window and verify against WRF d02."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import json
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET
import numpy as np
import requests
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap

# GOES-19 became operational GOES-East on April 7, 2025
GOES19_CUTOVER = datetime(2025, 4, 7, 0, 0)

# Approximate bounding boxes for Alagoas macro-regions
REGIONS = {
    "litoral": (-10.50, -8.85, -36.05, -35.10),
    "mata":    (-9.75,  -8.80, -36.40, -35.80),
    "agreste": (-10.25, -9.20, -37.05, -36.15),
    "sertao":  (-10.10, -8.85, -38.30, -37.00),
}

REFD_LEVELS = [20, 25, 30, 35, 40, 45, 50, 55, 60, 65]
REFD_COLORS = [
    "#00e5ff", "#00b0ff", "#00e676", "#76ff03", "#ffea00",
    "#ff9100", "#ff3d00", "#d50000", "#d500f9",
]


def select_goes_bucket(dt: datetime) -> str:
    return "noaa-goes19" if dt >= GOES19_CUTOVER else "noaa-goes16"


def list_glm_keys(session: requests.Session, bucket: str, dt_hour: datetime) -> list[str]:
    prefix = f"GLM-L2-LCFA/{dt_hour.year:04d}/{dt_hour.timetuple().tm_yday:03d}/{dt_hour.hour:02d}/"
    url = f"https://{bucket}.s3.amazonaws.com/?list-type=2&prefix={prefix}"
    r = session.get(url, timeout=30)
    r.raise_for_status()
    root = ET.fromstring(r.text)
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    return [el.text for el in root.findall(".//s3:Key", ns) if el.text and el.text.endswith(".nc")]


def fetch_flashes_from_key(
    bucket: str,
    key: str,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    url = f"https://{bucket}.s3.amazonaws.com/{key}"
    try:
        r = requests.get(url, timeout=20)
        if r.status_code != 200:
            return np.empty(0), np.empty(0)
        with tempfile.NamedTemporaryFile(suffix=".nc") as tmp:
            tmp.write(r.content)
            tmp.flush()
            ds = xr.open_dataset(tmp.name)
            if "flash_lat" not in ds or ds.sizes.get("number_of_flashes", 0) == 0:
                ds.close()
                return np.empty(0), np.empty(0)
            fl_lat = ds["flash_lat"].values
            fl_lon = ds["flash_lon"].values
            ds.close()
        m = (fl_lat >= lat_min) & (fl_lat <= lat_max) & (fl_lon >= lon_min) & (fl_lon <= lon_max)
        return fl_lat[m], fl_lon[m]
    except Exception:
        return np.empty(0), np.empty(0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--init-date", required=True, help="YYYYMMDD_HH")
    ap.add_argument("--run-hours", type=int, required=True)
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = datetime.strptime(args.init_date, "%Y%m%d_%H")
    # Skip first 6h spin-up when run_hours >= 12
    spinup = 6 if args.run_hours >= 12 else 0

    files = sorted(work_dir.glob("wrfout_d02_*"))
    if not files:
        raise FileNotFoundError("No wrfout_d02_* files found!")

    ds0 = xr.open_dataset(files[0])
    xlat = ds0["XLAT"].isel(Time=0).values
    xlong = ds0["XLONG"].isel(Time=0).values
    ds0.close()

    lat_min, lat_max = float(xlat.min()), float(xlat.max())
    lon_min, lon_max = float(xlong.min()), float(xlong.max())

    max_refd = np.zeros_like(xlat)
    max_lpi = np.zeros_like(xlat)
    max_gust = np.zeros_like(xlat)

    for fhr, fp in enumerate(files):
        if fhr < spinup:
            continue
        ds = xr.open_dataset(fp)
        if "REFD_MAX" in ds:
            max_refd = np.maximum(max_refd, ds["REFD_MAX"].isel(Time=0).values)
        ic_k = "IC_FLASHRATE" if "IC_FLASHRATE" in ds else ("ic_flashrate" if "ic_flashrate" in ds else None)
        cg_k = "CG_FLASHRATE" if "CG_FLASHRATE" in ds else ("cg_flashrate" if "cg_flashrate" in ds else None)
        if ic_k or cg_k:
            fr = (ds[ic_k].isel(Time=0).values if ic_k else 0.0) + (ds[cg_k].isel(Time=0).values if cg_k else 0.0)
            max_lpi = np.maximum(max_lpi, fr * 60.0)
        elif "LPI" in ds:
            max_lpi = np.maximum(max_lpi, ds["LPI"].isel(Time=0).values)
        if "WSPD10MAX" in ds:
            max_gust = np.maximum(max_gust, ds["WSPD10MAX"].isel(Time=0).values * 3.6)
        ds.close()

    session = requests.Session()
    all_keys: list[tuple[str, str]] = []
    for h in range(spinup, args.run_hours):
        dt_h = t0 + timedelta(hours=h)
        bucket = select_goes_bucket(dt_h)
        try:
            keys = list_glm_keys(session, bucket, dt_h)
            # Sample every 3rd 20s file (1 file/min) to keep verification fast (~2-3 min)
            # while capturing every thunderstorm cell footprint cleanly
            for k in keys[::3]:
                all_keys.append((bucket, k))
        except Exception as exc:
            print(f"[GLM WARN] Failed listing {bucket} {dt_h}: {exc}")

    lats_list, lons_list = [], []
    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = [
            pool.submit(fetch_flashes_from_key, b, k, lat_min, lat_max, lon_min, lon_max)
            for b, k in all_keys
        ]
        for fut in futs:
            la, lo = fut.result()
            if la.size:
                lats_list.append(la)
                lons_list.append(lo)

    fl_lat = np.concatenate(lats_list) if lats_list else np.empty(0)
    fl_lon = np.concatenate(lons_list) if lons_list else np.empty(0)

    # Regional scorecard (WRF max vs real GLM sampled flashes)
    scorecard = {
        "init_date": args.init_date,
        "window_utc": [
            (t0 + timedelta(hours=spinup)).strftime("%Y-%m-%d %H:00Z"),
            (t0 + timedelta(hours=args.run_hours)).strftime("%Y-%m-%d %H:00Z"),
        ],
        "goes_bucket": select_goes_bucket(t0),
        "glm_files_sampled": len(all_keys),
        "total_d02_flashes_sampled": int(fl_lat.size),
        "regions": {},
    }
    for rname, (la0, la1, lo0, lo1) in REGIONS.items():
        rmask = (xlat >= la0) & (xlat <= la1) & (xlong >= lo0) & (xlong <= lo1)
        fmask = (fl_lat >= la0) & (fl_lat <= la1) & (fl_lon >= lo0) & (fl_lon <= lo1)
        scorecard["regions"][rname] = {
            "glm_flashes_sampled": int(fmask.sum()),
            "wrf_max_refd_dbz": round(float(max_refd[rmask].max()), 1) if rmask.any() else 0.0,
            "wrf_max_lpi": round(float(max_lpi[rmask].max()), 2) if rmask.any() else 0.0,
            "wrf_max_gust_kmh": round(float(max_gust[rmask].max()), 1) if rmask.any() else 0.0,
        }

    (out_dir / "hindcast_scorecard.json").write_text(json.dumps(scorecard, indent=2))

    # Plot verification comparison figure
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), dpi=130, constrained_layout=True)
    cmap_ref = ListedColormap(REFD_COLORS)
    norm_ref = BoundaryNorm(REFD_LEVELS, cmap_ref.N, clip=True)

    im0 = axes[0].pcolormesh(
        xlong, xlat, np.ma.masked_less(max_refd, 20.0),
        cmap=cmap_ref, norm=norm_ref, shading="auto"
    )
    if fl_lat.size:
        axes[0].scatter(fl_lon, fl_lat, s=4, c="black", alpha=0.55, label=f"GLM real ({fl_lat.size})")
        axes[0].legend(loc="lower right", fontsize=8)
    axes[0].set_title(f"WRF Max REFD (dBZ) + Raios GLM Reais\n{args.init_date} (+{spinup}h..+{args.run_hours}h)")
    axes[0].set_xlabel("Longitude")
    axes[0].set_ylabel("Latitude")
    fig.colorbar(im0, ax=axes[0], label="dBZ", shrink=0.8)

    im1 = axes[1].pcolormesh(
        xlong, xlat, np.ma.masked_less(max_lpi, 0.05),
        cmap="plasma", vmin=0.05, vmax=5.0, shading="auto"
    )
    if fl_lat.size:
        axes[1].scatter(fl_lon, fl_lat, s=4, c="cyan", alpha=0.55, label=f"GLM real ({fl_lat.size})")
        axes[1].legend(loc="lower right", fontsize=8)
    axes[1].set_title("WRF Taxa de Raios (flashes/min) + GLM Reais")
    axes[1].set_xlabel("Longitude")
    fig.colorbar(im1, ax=axes[1], label="flashes/min", shrink=0.8)

    fig.savefig(out_dir / "verify_wrf_vs_glm.png", dpi=130)
    plt.close(fig)
    print(f"Saved verify_wrf_vs_glm.png & hindcast_scorecard.json (flashes={fl_lat.size})")


if __name__ == "__main__":
    main()
