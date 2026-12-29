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

GOES19_CUTOVER = datetime(2025, 4, 7, 0, 0)

REGIONS = {
    "litoral": (-10.50, -8.85, -36.05, -35.10),
    "mata":    (-9.75,  -8.80, -36.40, -35.80),
    "agreste": (-10.25, -9.20, -37.05, -36.15),
    "sertao":  (-10.10, -8.85, -38.30, -37.00),
}

ALAGOAS_BORDER = [
    (-35.15, -8.91), (-35.30, -9.15), (-35.50, -9.41), (-35.73, -9.67),
    (-35.89, -9.84), (-36.17, -10.13), (-36.39, -10.50), (-36.58, -10.29),
    (-36.84, -10.19), (-37.00, -9.97), (-37.28, -9.82), (-37.44, -9.75),
    (-37.76, -9.62), (-38.12, -9.38), (-37.98, -9.20), (-37.75, -9.05),
    (-37.55, -9.12), (-37.35, -9.15), (-37.05, -9.28), (-36.60, -9.25),
    (-36.30, -9.20), (-35.95, -8.97), (-35.75, -8.92), (-35.45, -8.84),
    (-35.15, -8.91),
]

MAP_CITIES = {
    "Maceió": (-35.735, -9.666),
    "União": (-36.032, -9.162),
    "Anadia": (-36.304, -9.685),
    "Arapiraca": (-36.661, -9.752),
    "P. Açúcar": (-37.437, -9.748),
    "Delmiro": (-37.995, -9.388),
}

REFD_LEVELS = [20, 25, 30, 35, 40, 45, 50, 55, 60, 65]
REFD_COLORS = [
    "#00e5ff", "#00b0ff", "#00e676", "#76ff03", "#ffea00",
    "#ff9100", "#ff3d00", "#d50000", "#d500f9",
]

RAIN_LEVELS = [5, 10, 20, 35, 50, 75, 100, 150, 200, 300]
RAIN_COLORS = [
    "#b3e5fc", "#4fc3f7", "#0288d1", "#00e676", "#ffea00",
    "#ff9100", "#ff3d00", "#d500f9", "#6a1b9a",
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
    bucket: str, key: str, lat_min: float, lat_max: float, lon_min: float, lon_max: float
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


def draw_alagoas_overlay(ax, border_color: str = "#111111", text_color: str = "#111111") -> None:
    blon = [p[0] for p in ALAGOAS_BORDER]
    blat = [p[1] for p in ALAGOAS_BORDER]
    ax.plot(blon, blat, color=border_color, linewidth=1.6, zorder=5)
    for cname, (clon, clat) in MAP_CITIES.items():
        ax.scatter([clon], [clat], s=18, color=border_color, marker="^", zorder=6)
        ax.text(
            clon + 0.04, clat + 0.03, cname, fontsize=7.5, fontweight="bold",
            color=text_color, zorder=7,
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", alpha=0.65, edgecolor="none"),
        )


LPI_LEVELS = [1.5, 3.0, 8.0, 20.0, 40.0, 80.0, 150.0, 250.0]
LPI_COLORS = ["#fef08a", "#fde047", "#fb923c", "#f97316", "#ef4444", "#d946ef", "#ffffff"]


def compute_lpi_yair2010(ds) -> np.ndarray:
    needed = ("W", "T", "P", "PB", "PH", "PHB", "QCLOUD", "QRAIN", "QICE", "QSNOW", "QGRAUP")
    if not all(k in ds for k in needed):
        return np.zeros_like(ds["XLAT"].isel(Time=0).values, dtype=np.float32)
    w_stag = ds["W"].isel(Time=0).values.astype(np.float32)
    w = 0.5 * (w_stag[:-1] + w_stag[1:])
    ph = ds["PH"].isel(Time=0).values.astype(np.float32) + ds["PHB"].isel(Time=0).values.astype(np.float32)
    dz = np.maximum(1.0, (ph[1:] - ph[:-1]) / 9.81)
    theta = ds["T"].isel(Time=0).values.astype(np.float32) + 300.0
    pres = ds["P"].isel(Time=0).values.astype(np.float32) + ds["PB"].isel(Time=0).values.astype(np.float32)
    tc = theta * np.power(np.maximum(pres, 100.0) / 100000.0, 0.2854) - 273.15
    qc = np.maximum(0.0, ds["QCLOUD"].isel(Time=0).values.astype(np.float32))
    qr = np.maximum(0.0, ds["QRAIN"].isel(Time=0).values.astype(np.float32))
    qi = np.maximum(0.0, ds["QICE"].isel(Time=0).values.astype(np.float32))
    qs = np.maximum(0.0, ds["QSNOW"].isel(Time=0).values.astype(np.float32))
    qg = np.maximum(0.0, ds["QGRAUP"].isel(Time=0).values.astype(np.float32))
    ql = qc + qr
    eps_ig = np.where((qi + qg) > 1e-12, 2.0 * np.sqrt(qi * qg) / (qi + qg + 1e-12), 0.0)
    eps_sg = np.where((qs + qg) > 1e-12, 2.0 * np.sqrt(qs * qg) / (qs + qg + 1e-12), 0.0)
    q_ice_frac = qg * 0.5 * (eps_ig + eps_sg)
    eps = np.where((ql + q_ice_frac) > 1e-12, 2.0 * np.sqrt(ql * q_ice_frac) / (ql + q_ice_frac + 1e-12), 0.0)
    mask = (tc <= 0.0) & (tc >= -20.0)
    w_up = np.maximum(0.0, w)
    num = np.sum(np.where(mask, eps * (w_up ** 2) * dz, 0.0), axis=0)
    den = np.sum(np.where(mask, dz, 0.0), axis=0)
    return np.where(den > 0.0, num / np.maximum(den, 1.0), 0.0).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="")
    ap.add_argument("--grids-npz", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--init-date", required=True, help="YYYYMMDD_HH")
    ap.add_argument("--run-hours", type=int, required=True)
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = datetime.strptime(args.init_date, "%Y%m%d_%H")
    spinup = 6 if args.run_hours >= 12 else 0

    if args.grids_npz:
        z = np.load(args.grids_npz)
        xlat, xlong = z["xlat"], z["xlong"]
        lat_min, lat_max = float(xlat.min()), float(xlat.max())
        lon_min, lon_max = float(xlong.min()), float(xlong.max())
        max_refd = z["max_refd"]
        max_wup = z["max_wup"]
        max_lpi = z["max_lpi"]
        max_gust = z["max_gust"]
        max_flash_min = z["max_flash_min"]
        total_rain = z["total_rain"]
    else:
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
      max_wup = np.zeros_like(xlat)
      max_lpi = np.zeros_like(xlat)
      max_flash_min = np.zeros_like(xlat)
      max_gust = np.zeros_like(xlat)
      rain_start = None
      rain_end = np.zeros_like(xlat)

      for _, fp in enumerate(files):
          ds = xr.open_dataset(fp)
          raw_t = ds["Times"].isel(Time=0).values
          t_str = raw_t.tobytes().decode("utf-8", errors="ignore").strip() if hasattr(raw_t, "tobytes") else str(raw_t)
          fhr_real = (datetime.strptime(t_str[:16], "%Y-%m-%d_%H:%M") - t0).total_seconds() / 3600.0
          if fhr_real < spinup:
              ds.close()
              continue
          if "REFD_MAX" in ds:
              max_refd = np.maximum(max_refd, ds["REFD_MAX"].isel(Time=0).values)
          if "W_UP_MAX" in ds:
              max_wup = np.maximum(max_wup, ds["W_UP_MAX"].isel(Time=0).values)
          max_lpi = np.maximum(max_lpi, compute_lpi_yair2010(ds))
          ic_k = "IC_FLASHRATE" if "IC_FLASHRATE" in ds else ("ic_flashrate" if "ic_flashrate" in ds else None)
          cg_k = "CG_FLASHRATE" if "CG_FLASHRATE" in ds else ("cg_flashrate" if "cg_flashrate" in ds else None)
          if ic_k or cg_k:
              fr = (ds[ic_k].isel(Time=0).values if ic_k else 0.0) + (ds[cg_k].isel(Time=0).values if cg_k else 0.0)
              max_flash_min = np.maximum(max_flash_min, fr * 60.0)
          if "WSPD10MAX" in ds:
              max_gust = np.maximum(max_gust, ds["WSPD10MAX"].isel(Time=0).values * 3.6)
          rain_now = np.zeros_like(xlat)
          for rk in ("RAINC", "RAINNC", "RAINSH"):
              if rk in ds:
                  rain_now = rain_now + ds[rk].isel(Time=0).values
          if rain_start is None:
              rain_start = rain_now.copy()
          rain_end = rain_now.copy()
          ds.close()

      total_rain = np.maximum(0.0, rain_end - (rain_start if rain_start is not None else 0.0))

    session = requests.Session()
    all_keys: list[tuple[str, str]] = []
    for h in range(spinup, args.run_hours):
        dt_h = t0 + timedelta(hours=h)
        bucket = select_goes_bucket(dt_h)
        try:
            keys = list_glm_keys(session, bucket, dt_h)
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

    scorecard = {
        "init_date": args.init_date,
        "window_utc": [
            (t0 + timedelta(hours=spinup)).strftime("%Y-%m-%d %H:00Z"),
            (t0 + timedelta(hours=args.run_hours)).strftime("%Y-%m-%d %H:00Z"),
        ],
        "goes_bucket": select_goes_bucket(t0),
        "glm_files_sampled": len(all_keys),
        "total_d02_flashes_sampled": int(fl_lat.size),
        "d02_max_rain_mm": round(float(total_rain.max()), 1),
        "d02_max_lpi_jkg": round(float(max_lpi.max()), 2),
        "regions": {},
        "cities_rain_mm": {},
    }
    for rname, (la0, la1, lo0, lo1) in REGIONS.items():
        rmask = (xlat >= la0) & (xlat <= la1) & (xlong >= lo0) & (xlong <= lo1)
        fmask = (fl_lat >= la0) & (fl_lat <= la1) & (fl_lon >= lo0) & (fl_lon <= lo1)
        scorecard["regions"][rname] = {
            "glm_flashes_sampled": int(fmask.sum()),
            "wrf_max_refd_dbz": round(float(max_refd[rmask].max()), 1) if rmask.any() else 0.0,
            "wrf_max_wup_ms": round(float(max_wup[rmask].max()), 1) if rmask.any() else 0.0,
            "wrf_max_lpi_jkg": round(float(max_lpi[rmask].max()), 2) if rmask.any() else 0.0,
            "wrf_max_flash_min": round(float(max_flash_min[rmask].max()), 3) if rmask.any() else 0.0,
            "wrf_max_gust_kmh": round(float(max_gust[rmask].max()), 1) if rmask.any() else 0.0,
            "wrf_max_rain_mm": round(float(total_rain[rmask].max()), 1) if rmask.any() else 0.0,
            "wrf_mean_rain_mm": round(float(total_rain[rmask].mean()), 1) if rmask.any() else 0.0,
        }

    ny, nx = xlat.shape
    for cname, (clon, clat) in MAP_CITIES.items():
        dist2 = (xlat - clat) ** 2 + (xlong - clon) ** 2
        iy, ix = np.unravel_index(int(np.argmin(dist2)), xlat.shape)
        box = total_rain[max(0, iy - 2):min(ny, iy + 3), max(0, ix - 2):min(nx, ix + 3)]
        scorecard["cities_rain_mm"][cname] = {
            "point_mm": round(float(total_rain[iy, ix]), 1),
            "box15km_max_mm": round(float(box.max()), 1),
        }

    (out_dir / "hindcast_scorecard.json").write_text(json.dumps(scorecard, indent=2))

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 11.2), dpi=140, constrained_layout=True)
    ax0, ax1, ax2, ax3 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    cmap_ref = ListedColormap(REFD_COLORS)
    norm_ref = BoundaryNorm(REFD_LEVELS, cmap_ref.N, clip=True)
    im0 = ax0.pcolormesh(xlong, xlat, np.ma.masked_less(max_refd, 20.0), cmap=cmap_ref, norm=norm_ref, shading="auto")
    if fl_lat.size:
        ax0.scatter(fl_lon, fl_lat, s=5, c="black", alpha=0.55, label=f"GLM real ({fl_lat.size})", zorder=4)
        ax0.legend(loc="lower right", fontsize=8)
    draw_alagoas_overlay(ax0, "#111111", "#111111")
    ax0.set_title(f"WRF Max REFD (dBZ) + Raios GLM Reais\n{args.init_date} (+{spinup}h..+{args.run_hours}h)")
    ax0.set_ylabel("Latitude")
    fig.colorbar(im0, ax=ax0, label="dBZ", shrink=0.82)

    cmap_lpi = ListedColormap(LPI_COLORS)
    norm_lpi = BoundaryNorm(LPI_LEVELS, cmap_lpi.N, clip=True)
    im1 = ax1.pcolormesh(xlong, xlat, np.ma.masked_less(max_lpi, 1.5), cmap=cmap_lpi, norm=norm_lpi, shading="auto")
    if fl_lat.size:
        ax1.scatter(fl_lon, fl_lat, s=5, c="#00e5ff", alpha=0.70, label=f"GLM real ({fl_lat.size})", zorder=4)
        ax1.legend(loc="lower right", fontsize=8)
    draw_alagoas_overlay(ax1, "#111111", "#111111")
    ax1.set_title(f"WRF LPI Físico Máx (0°C a −20°C) + GLM Reais\n(Máx d02: {max_lpi.max():.1f} J/kg)")
    fig.colorbar(im1, ax=ax1, label="J/kg (Yair et al., 2010)", shrink=0.82)

    im2 = ax2.pcolormesh(xlong, xlat, np.ma.masked_less(max_wup, 4.0), cmap="inferno_r", vmin=4.0, vmax=22.0, shading="auto")
    if fl_lat.size:
        ax2.scatter(fl_lon, fl_lat, s=5, c="#00e5ff", alpha=0.65, label=f"GLM real ({fl_lat.size})", zorder=4)
        ax2.legend(loc="lower right", fontsize=8)
    draw_alagoas_overlay(ax2, "#111111", "#111111")
    ax2.set_title("WRF Corrente Ascendente Máx (W_UP_MAX m/s) + GLM Reais")
    ax2.set_xlabel("Longitude")
    ax2.set_ylabel("Latitude")
    fig.colorbar(im2, ax=ax2, label="m/s (>=11 m/s = núcleo elétrico)", shrink=0.82)

    cmap_rain = ListedColormap(RAIN_COLORS)
    norm_rain = BoundaryNorm(RAIN_LEVELS, cmap_rain.N, clip=True)
    im3 = ax3.pcolormesh(xlong, xlat, np.ma.masked_less(total_rain, 5.0), cmap=cmap_rain, norm=norm_rain, shading="auto")
    draw_alagoas_overlay(ax3, "#111111", "#111111")
    ax3.set_title(f"WRF Chuva Acumulada Total (mm)\n(+{spinup}h..+{args.run_hours}h | Máx d02: {total_rain.max():.0f} mm)")
    ax3.set_xlabel("Longitude")
    fig.colorbar(im3, ax=ax3, label="mm acumulados", shrink=0.82)

    fig.savefig(out_dir / "verify_wrf_vs_glm.png", dpi=140)
    plt.close(fig)
    print(f"Saved verify_wrf_vs_glm.png & hindcast_scorecard.json (flashes={fl_lat.size}, max_rain={total_rain.max():.1f}mm)")


if __name__ == "__main__":
    main()
