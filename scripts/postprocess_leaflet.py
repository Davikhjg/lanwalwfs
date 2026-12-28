#!/usr/bin/env python3
import argparse, glob, json, os
from pathlib import Path
import numpy as np
import netCDF4 as nc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

CITIES = {
    "Maceio (Litoral)": (-9.6658, -35.7350),
    "Uniao dos Palmares (Mata)": (-9.1628, -36.0320),
    "Anadia (Agreste)": (-9.6830, -36.3040),
    "Arapiraca (Agreste)": (-9.7525, -36.6611),
    "Pao de Acucar (Sertao)": (-9.7483, -37.4367),
    "Delmiro Gouveia (Sertao)": (-9.3886, -37.9992),
}

# Caixas das 4 macrorregioes de Alagoas (lat_min, lat_max, lon_min, lon_max)
REGIONS = {
    "Litoral":       (-10.50, -8.85, -36.15, -35.10),
    "Zona da Mata":  (-9.60,  -8.85, -36.35, -35.55),
    "Agreste":       (-10.10, -9.20, -37.05, -36.15),
    "Sertao":        (-9.95,  -8.95, -38.12, -37.00),
}

def _save_png(arr, out_path, cmap, norm, vmin_mask):
    fig = plt.figure(figsize=(6, 5.2), dpi=140)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    data = np.ma.masked_less(arr, vmin_mask)
    ax.imshow(data, origin="lower", cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
    fig.savefig(out_path, transparent=True, dpi=140)
    plt.close(fig)

def _decode_time(ds):
    raw = ds.variables["Times"][0]
    if hasattr(raw, "tobytes"):
        return raw.tobytes().decode("utf-8", errors="ignore").strip()
    return "".join(c.decode("utf-8") if isinstance(c, bytes) else str(c) for c in np.atleast_1d(raw)).strip()

def _get_var(ds, names, default=None):
    for n in names:
        if n in ds.variables:
            v = ds.variables[n][0]
            return np.array(v, dtype=np.float32)
    return default

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--init-date", required=True)
    ap.add_argument("--run-hours", type=int, required=True)
    ap.add_argument("--mp-physics", type=int, required=True)
    ap.add_argument("--pbl-physics", type=int, required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.work_dir, "wrfout_d02_*")))
    if not files:
        raise FileNotFoundError(f"Nenhum wrfout_d02_* encontrado em {args.work_dir}")

    # Colormaps
    refd_cmap = ListedColormap(["#00e5ff","#00aaff","#00e676","#76ff03","#ffeb3b","#ff9800","#f44336","#d500f9"])
    refd_norm = BoundaryNorm([20, 25, 30, 35, 40, 45, 50, 55, 65], refd_cmap.N)

    wup_cmap = ListedColormap(["#fde047","#fb923c","#f97316","#ef4444","#d946ef","#a855f7","#ffffff"])
    wup_norm = BoundaryNorm([8, 10, 12, 14, 16, 19, 23, 35], wup_cmap.N)

    gust_cmap = ListedColormap(["#38bdf8","#22c55e","#eab308","#f97316","#ef4444","#a855f7"])
    gust_norm = BoundaryNorm([25, 35, 45, 55, 65, 80, 120], gust_cmap.N)

    with nc.Dataset(files[0]) as d0:
        lats = np.array(d0.variables["XLAT"][0], dtype=np.float32)
        lons = np.array(d0.variables["XLONG"][0], dtype=np.float32)
    bounds = [[float(lats.min()), float(lons.min())], [float(lats.max()), float(lons.max())]]

    city_ij = {}
    for cname, (clat, clon) in CITIES.items():
        dist = (lats - clat) ** 2 + (lons - clon) ** 2
        city_ij[cname] = np.unravel_index(np.argmin(dist), dist.shape)

    reg_masks = {}
    for rname, (la0, la1, lo0, lo1) in REGIONS.items():
        reg_masks[rname] = (lats >= la0) & (lats <= la1) & (lons >= lo0) & (lons <= lo1)

    frames = []
    cities_out = {c: [] for c in CITIES}
    regions_out = {r: [] for r in REGIONS}
    prev_rain = None

    for fhr, fp in enumerate(files):
        with nc.Dataset(fp) as ds:
            utc = _decode_time(ds)
            z0 = np.zeros_like(lats)
            refd = _get_var(ds, ["REFD_MAX", "REFL_10CM"], z0)
            if refd.ndim == 3:
                refd = np.max(refd, axis=0)
            wup = _get_var(ds, ["W_UP_MAX"], z0)
            u10 = _get_var(ds, ["U10"], z0)
            v10 = _get_var(ds, ["V10"], z0)
            wspd_max = _get_var(ds, ["WSPD10MAX"], np.hypot(u10, v10))
            gust = wspd_max * 3.6
            t2 = _get_var(ds, ["T2"], z0 + 298.15) - 273.15
            rainc = _get_var(ds, ["RAINC"], z0)
            rainnc = _get_var(ds, ["RAINNC"], z0)
            rain_tot = rainc + rainnc
            rain_1h = np.zeros_like(rain_tot) if prev_rain is None else np.maximum(0.0, rain_tot - prev_rain)
            prev_rain = rain_tot.copy()
            ic_f = _get_var(ds, ["IC_FLASHRATE", "ic_flashrate"], z0)
            cg_f = _get_var(ds, ["CG_FLASHRATE", "cg_flashrate"], z0)
            fl = np.maximum(0.0, ic_f) + np.maximum(0.0, cg_f)

        tag = f"f{fhr:02d}"
        _save_png(refd, out_dir / f"refd_max_{tag}.png", refd_cmap, refd_norm, 20.0)
        _save_png(wup,  out_dir / f"wup_{tag}.png",      wup_cmap,  wup_norm,  8.0)
        _save_png(gust, out_dir / f"gust_{tag}.png",     gust_cmap, gust_norm, 25.0)
        frames.append({"fhr": fhr, "utc": utc, "tag": tag})

        ny, nx = lats.shape
        for cname, (ci, cj) in city_ij.items():
            i0, i1 = max(0, ci - 2), min(ny, ci + 3)
            j0, j1 = max(0, cj - 2), min(nx, cj + 3)
            cities_out[cname].append({
                "fhr": fhr, "utc": utc,
                "refd_max_dbz": round(float(np.max(refd[i0:i1, j0:j1])), 1),
                "w_up_max_ms":  round(float(np.max(wup[i0:i1, j0:j1])), 1),
                "flash_rate_s": round(float(np.max(fl[i0:i1, j0:j1])), 4),
                "gust_kmh":     round(float(np.max(gust[i0:i1, j0:j1])), 1),
                "rain_1h_mm":   round(float(rain_1h[ci, cj]), 1),
                "t2_c":         round(float(t2[ci, cj]), 1),
            })

        for rname, m in reg_masks.items():
            if not np.any(m):
                continue
            w_reg = wup[m]
            regions_out[rname].append({
                "fhr": fhr, "utc": utc,
                "refd_max_dbz": round(float(np.max(refd[m])), 1),
                "w_up_max_ms":  round(float(np.max(w_reg)), 1),
                "elec_cells":   int(np.sum(w_reg >= 10.0)),
                "flash_rate_s": round(float(np.max(fl[m])), 4),
                "gust_kmh":     round(float(np.max(gust[m])), 1),
                "rain_1h_mm":   round(float(np.max(rain_1h[m])), 1),
            })

    summary = {
        "init_date": args.init_date,
        "run_hours": args.run_hours,
        "mp_physics": args.mp_physics,
        "pbl_physics": args.pbl_physics,
        "bounds": bounds,
        "frames": frames,
        "regions": regions_out,
        "cities": cities_out,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[OK] {len(frames)} quadros (refd_max, wup, gust) + 4 regioes + {len(CITIES)} cidades salvos em {out_dir}")

if __name__ == "__main__":
    main()
