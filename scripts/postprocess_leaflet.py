#!/usr/bin/env python3
"""Export georeferenced transparent Leaflet PNG overlays + anchor-city JSON from wrfout_d02 (zero wrf-python)."""

import argparse
import json
from pathlib import Path
import numpy as np
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap

CITIES = {
    "Maceio (Litoral)": (-9.6658, -35.7353),
    "Uniao dos Palmares (Mata)": (-9.1628, -36.0319),
    "Anadia (Agreste)": (-9.6836, -36.3039),
    "Arapiraca (Agreste)": (-9.7525, -36.6611),
    "Delmiro Gouveia (Sertao)": (-9.3886, -37.9992),
}

REFD_LEVELS = [20, 25, 30, 35, 40, 45, 50, 55, 60, 65]
REFD_COLORS = [
    "#00e5ff", "#00b0ff", "#00e676", "#76ff03", "#ffea00",
    "#ff9100", "#ff3d00", "#d50000", "#d500f9",
]


def save_transparent_overlay(
    data: np.ndarray,
    out_png: Path,
    levels: list[float],
    colors: list[str],
    vmin_mask: float,
) -> None:
    masked = np.ma.masked_less(data, vmin_mask)
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(levels, cmap.N, clip=True)

    ny, nx = data.shape
    fig = plt.figure(figsize=(nx / 25.0, ny / 25.0), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.imshow(masked, origin="lower", cmap=cmap, norm=norm, interpolation="nearest", aspect="auto")
    fig.savefig(out_png, transparent=True, dpi=100)
    plt.close(fig)


def nearest_ij(xlat: np.ndarray, xlong: np.ndarray, lat: float, lon: float) -> tuple[int, int]:
    dist2 = (xlat - lat) ** 2 + (xlong - lon) ** 2
    idx = int(np.argmin(dist2))
    return divmod(idx, xlat.shape[1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--init-date", required=True)
    ap.add_argument("--run-hours", type=int, required=True)
    ap.add_argument("--mp-physics", type=int, required=True)
    ap.add_argument("--pbl-physics", type=int, required=True)
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(work_dir.glob("wrfout_d02_*"))
    if not files:
        raise FileNotFoundError("No wrfout_d02_* files found!")

    ds0 = xr.open_dataset(files[0])
    xlat = ds0["XLAT"].isel(Time=0).values
    xlong = ds0["XLONG"].isel(Time=0).values
    bounds = [
        [float(xlat.min()), float(xlong.min())],
        [float(xlat.max()), float(xlong.max())],
    ]
    city_idx = {name: nearest_ij(xlat, xlong, lat, lon) for name, (lat, lon) in CITIES.items()}
    ds0.close()

    series: dict[str, list[dict]] = {name: [] for name in CITIES}
    frames = []
    prev_rain = None

    for fhr, fp in enumerate(files):
        ds = xr.open_dataset(fp)
        raw_t = ds["Times"].isel(Time=0).values
        time_str = raw_t.item().decode("utf-8") if raw_t.ndim == 0 else "".join(c.decode("utf-8") if isinstance(c, (bytes, bytearray)) else str(c) for c in raw_t)

        refd = ds["REFD_MAX"].isel(Time=0).values if "REFD_MAX" in ds else np.zeros_like(xlat)
        lpi = ds["LPI"].isel(Time=0).values if "LPI" in ds else np.zeros_like(xlat)
        gust_kmh = (ds["WSPD10MAX"].isel(Time=0).values * 3.6) if "WSPD10MAX" in ds else np.zeros_like(xlat)
        rain_tot = ds["RAINNC"].isel(Time=0).values + ds["RAINC"].isel(Time=0).values
        rain_1h = np.zeros_like(rain_tot) if prev_rain is None else np.clip(rain_tot - prev_rain, 0.0, None)
        prev_rain = rain_tot.copy()

        ic_k = "IC_FLASHRATE" if "IC_FLASHRATE" in ds else ("ic_flashrate" if "ic_flashrate" in ds else None)
        ic_rate = ds[ic_k].isel(Time=0).values if ic_k else np.zeros_like(xlat)
        cg_k = "CG_FLASHRATE" if "CG_FLASHRATE" in ds else ("cg_flashrate" if "cg_flashrate" in ds else None)
        cg_rate = ds[cg_k].isel(Time=0).values if cg_k else np.zeros_like(xlat)
        t2_c = ds["T2"].isel(Time=0).values - 273.15

        tag = f"f{fhr:02d}"
        save_transparent_overlay(refd, out_dir / f"refd_max_{tag}.png", REFD_LEVELS, REFD_COLORS, 20.0)
        save_transparent_overlay(
            lpi,
            out_dir / f"lpi_{tag}.png",
            [1, 3, 6, 10, 15, 25],
            ["#fff59d", "#ffee58", "#ffa726", "#ef5350", "#ab47bc"],
            1.0,
        )
        save_transparent_overlay(
            gust_kmh,
            out_dir / f"gust_{tag}.png",
            [35, 45, 55, 65, 80, 100],
            ["#80deea", "#26c6da", "#ffca28", "#ff7043", "#d32f2f"],
            35.0,
        )

        frames.append({"fhr": fhr, "utc": time_str, "tag": tag})
        for name, (iy, ix) in city_idx.items():
            sl_y = slice(max(0, iy - 1), iy + 2)
            sl_x = slice(max(0, ix - 1), ix + 2)
            series[name].append({
                "fhr": fhr,
                "utc": time_str,
                "refd_max_dbz": round(float(refd[sl_y, sl_x].max()), 1),
                "lpi": round(float(lpi[sl_y, sl_x].max()), 2),
                "flash_rate_s": round(float((ic_rate[sl_y, sl_x] + cg_rate[sl_y, sl_x]).sum()), 4),
                "gust_kmh": round(float(gust_kmh[sl_y, sl_x].max()), 1),
                "rain_1h_mm": round(float(rain_1h[sl_y, sl_x].max()), 1),
                "t2_c": round(float(t2_c[iy, ix]), 1),
            })
        ds.close()

    summary = {
        "init_date": args.init_date,
        "run_hours": args.run_hours,
        "mp_physics": args.mp_physics,
        "pbl_physics": args.pbl_physics,
        "bounds": bounds,
        "frames": frames,
        "cities": series,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Exported {len(frames)} hourly overlay sets + summary.json to {out_dir}")


if __name__ == "__main__":
    main()
