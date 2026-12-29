#!/usr/bin/env python3
import argparse, glob, json, os
from datetime import datetime
from pathlib import Path
import numpy as np
from scipy.ndimage import zoom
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

REGIONS = {
    "Litoral":       (-10.50, -8.85, -36.15, -35.10),
    "Zona da Mata":  (-9.60,  -8.85, -36.35, -35.55),
    "Agreste":       (-10.10, -9.20, -37.05, -36.15),
    "Sertao":        (-9.95,  -8.95, -38.12, -37.00),
}


def _save_png(arr, out_path, cmap, norm, vmin_mask):
    smooth = zoom(arr.astype(np.float32), 3, order=1)
    fig = plt.figure(figsize=(6, 5.2), dpi=180)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    data = np.ma.masked_less(smooth, vmin_mask)
    ax.imshow(data, origin="lower", cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
    fig.savefig(out_path, transparent=True, dpi=180)
    plt.close(fig)


def _decode_time(ds):
    raw = ds.variables["Times"][0]
    if hasattr(raw, "tobytes"):
        return raw.tobytes().decode("utf-8", errors="ignore").strip()
    return "".join(c.decode("utf-8") if isinstance(c, bytes) else str(c) for c in np.atleast_1d(raw)).strip()


def _get_var(ds, names, default=None):
    for n in names:
        if n in ds.variables:
            return np.array(ds.variables[n][0], dtype=np.float32)
    return default


def _compute_lpi_yair2010(ds, z0):
    needed = ("W", "T", "P", "PB", "PH", "PHB", "QCLOUD", "QRAIN", "QICE", "QSNOW", "QGRAUP")
    if not all(k in ds.variables for k in needed):
        return _get_var(ds, ["LPI"], z0)
    w_stag = np.array(ds.variables["W"][0], dtype=np.float32)
    w = 0.5 * (w_stag[:-1] + w_stag[1:])
    ph = np.array(ds.variables["PH"][0], dtype=np.float32) + np.array(ds.variables["PHB"][0], dtype=np.float32)
    dz = np.maximum(1.0, (ph[1:] - ph[:-1]) / 9.81)
    theta = np.array(ds.variables["T"][0], dtype=np.float32) + 300.0
    pres = np.array(ds.variables["P"][0], dtype=np.float32) + np.array(ds.variables["PB"][0], dtype=np.float32)
    tc = theta * np.power(np.maximum(pres, 100.0) / 100000.0, 0.2854) - 273.15
    qc = np.maximum(0.0, np.array(ds.variables["QCLOUD"][0], dtype=np.float32))
    qr = np.maximum(0.0, np.array(ds.variables["QRAIN"][0], dtype=np.float32))
    qi = np.maximum(0.0, np.array(ds.variables["QICE"][0], dtype=np.float32))
    qs = np.maximum(0.0, np.array(ds.variables["QSNOW"][0], dtype=np.float32))
    qg = np.maximum(0.0, np.array(ds.variables["QGRAUP"][0], dtype=np.float32))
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

    t0 = datetime.strptime(args.init_date, "%Y%m%d_%H")

    # Paleta NEXRAD / Radar Doppler (13 faixas suaves 20-66 dBZ)
    refd_cmap = ListedColormap([
        "#00d4ff", "#0099ff", "#00e676", "#00c853", "#76ff03",
        "#ffeb3b", "#ffc107", "#ff9800", "#ff5722", "#e53935",
        "#b71c1c", "#e040fb", "#ffffff"
    ])
    refd_norm = BoundaryNorm([20, 24, 28, 32, 36, 40, 43, 46, 49, 52, 55, 58, 62, 66], refd_cmap.N)

    # Paleta LPI calibrada para Alagoas (1.5 a 250 J/kg)
    lpi_cmap = ListedColormap(["#fef08a", "#fde047", "#fb923c", "#f97316", "#ef4444", "#d946ef", "#ffffff"])
    lpi_norm = BoundaryNorm([1.5, 3.0, 8.0, 20.0, 40.0, 80.0, 150.0, 250.0], lpi_cmap.N)

    wup_cmap = ListedColormap(["#fde047", "#fb923c", "#f97316", "#ef4444", "#d946ef", "#a855f7", "#ffffff"])
    wup_norm = BoundaryNorm([8, 10, 12, 14, 16, 19, 23, 35], wup_cmap.N)

    gust_cmap = ListedColormap(["#38bdf8", "#22c55e", "#eab308", "#f97316", "#ef4444", "#a855f7"])
    gust_norm = BoundaryNorm([25, 35, 45, 55, 65, 80, 120], gust_cmap.N)

    with nc.Dataset(files[0]) as d0:
        lats = np.array(d0.variables["XLAT"][0], dtype=np.float32)
        lons = np.array(d0.variables["XLONG"][0], dtype=np.float32)
    bounds = [[float(lats.min()), float(lons.min())], [float(lats.max()), float(lons.max())]]

    city_ij = {
        cname: np.unravel_index(np.argmin((lats - clat) ** 2 + (lons - clon) ** 2), lats.shape)
        for cname, (clat, clon) in CITIES.items()
    }
    reg_masks = {
        rname: (lats >= la0) & (lats <= la1) & (lons >= lo0) & (lons <= lo1)
        for rname, (la0, la1, lo0, lo1) in REGIONS.items()
    }

    frames = []
    cities_out = {c: [] for c in CITIES}
    regions_out = {r: [] for r in REGIONS}
    prev_rain = None
    rain_f6 = None
    spinup = 6.0 if args.run_hours >= 12 else 0.0
    v_refd = np.zeros_like(lats)
    v_wup = np.zeros_like(lats)
    v_lpi = np.zeros_like(lats)
    v_gust = np.zeros_like(lats)
    v_fl = np.zeros_like(lats)

    for idx, fp in enumerate(files):
        with nc.Dataset(fp) as ds:
            utc = _decode_time(ds)
            dt_f = datetime.strptime(utc[:16], "%Y-%m-%d_%H:%M")
            fhr = round((dt_f - t0).total_seconds() / 3600.0, 2)
            z0 = np.zeros_like(lats)
            refd = _get_var(ds, ["REFD_MAX", "REFL_10CM"], z0)
            if refd.ndim == 3:
                refd = np.max(refd, axis=0)
            wup = _get_var(ds, ["W_UP_MAX"], z0)
            lpi = _compute_lpi_yair2010(ds, z0)
            olr = _get_var(ds, ["OLR"], z0 + 280.0)
            u10 = _get_var(ds, ["U10"], z0)
            v10 = _get_var(ds, ["V10"], z0)
            wspd_max = _get_var(ds, ["WSPD10MAX"], np.hypot(u10, v10))
            gust = wspd_max * 3.6
            t2 = _get_var(ds, ["T2"], z0 + 298.15) - 273.15
            rain_tot = _get_var(ds, ["RAINC"], z0) + _get_var(ds, ["RAINNC"], z0)
            rain_step = np.zeros_like(rain_tot) if prev_rain is None else np.maximum(0.0, rain_tot - prev_rain)
            if rain_f6 is None and fhr >= 6.0:
                rain_f6 = rain_tot.copy()
            prev_rain = rain_tot.copy()
            fl = np.maximum(0.0, _get_var(ds, ["IC_FLASHRATE", "ic_flashrate"], z0)) +                  np.maximum(0.0, _get_var(ds, ["CG_FLASHRATE", "cg_flashrate"], z0))

            if fhr >= spinup:
                v_refd = np.maximum(v_refd, refd)
                v_wup = np.maximum(v_wup, wup)
                v_lpi = np.maximum(v_lpi, lpi)
                v_gust = np.maximum(v_gust, gust)
                v_fl = np.maximum(v_fl, fl * 60.0)

        tag = f"f{idx:03d}"
        _save_png(refd, out_dir / f"refd_max_{tag}.png", refd_cmap, refd_norm, 20.0)
        _save_png(lpi,  out_dir / f"lpi_{tag}.png",      lpi_cmap,  lpi_norm,  1.5)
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
                "lpi_max_jkg":  round(float(np.max(lpi[i0:i1, j0:j1])), 2),
                "olr_min_wm2":  round(float(np.min(olr[i0:i1, j0:j1])), 1),
                "flash_rate_s": round(float(np.max(fl[i0:i1, j0:j1])), 4),
                "gust_kmh":     round(float(np.max(gust[i0:i1, j0:j1])), 1),
                "rain_1h_mm":   round(float(rain_step[ci, cj]), 1),
                "t2_c":         round(float(t2[ci, cj]), 1),
            })

        for rname, m in reg_masks.items():
            if not np.any(m):
                continue
            w_reg, lpi_reg = wup[m], lpi[m]
            regions_out[rname].append({
                "fhr": fhr, "utc": utc,
                "refd_max_dbz": round(float(np.max(refd[m])), 1),
                "w_up_max_ms":  round(float(np.max(w_reg)), 1),
                "lpi_max_jkg":  round(float(np.max(lpi_reg)), 2),
                "lpi_cells":    int(np.sum(lpi_reg >= 3.0)),
                "elec_cells":   int(np.sum(w_reg >= 11.0)),
                "olr_min_wm2":  round(float(np.min(olr[m])), 1),
                "flash_rate_s": round(float(np.max(fl[m])), 4),
                "gust_kmh":     round(float(np.max(gust[m])), 1),
                "rain_1h_mm":   round(float(np.max(rain_step[m])), 1),
            })

    rain_base = rain_f6 if (rain_f6 is not None and args.run_hours >= 12) else 0.0
    rain_acc = np.maximum(0.0, prev_rain - rain_base)
    np.savez_compressed(
        out_dir / "verify_grids.npz",
        xlat=lats, xlong=lons,
        max_refd=v_refd, max_wup=v_wup, max_lpi=v_lpi,
        max_gust=v_gust, max_flash_min=v_fl, total_rain=rain_acc,
    )
    summary = {
        "init_date": args.init_date,
        "run_hours": args.run_hours,
        "mp_physics": args.mp_physics,
        "pbl_physics": args.pbl_physics,
        "has_lpi": True,
        "step_minutes": 30 if len(frames) > args.run_hours + 2 else 60,
        "bounds": bounds,
        "frames": frames,
        "regions_rain_acc": {
            rname: {
                "max_mm": round(float(np.max(rain_acc[m])), 1),
                "mean_mm": round(float(np.mean(rain_acc[m])), 1),
            }
            for rname, m in reg_masks.items() if np.any(m)
        },
        "regions": regions_out,
        "cities": cities_out,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[OK] {len(frames)} quadros Doppler suaves (30m) + LPI calibrado salvos em {out_dir}")


if __name__ == "__main__":
    main()
