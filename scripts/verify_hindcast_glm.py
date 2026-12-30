#!/usr/bin/env python3
"""Fase 1 Multi-Sensor Scientific Verification for Alagoas WRF-ARW 3 km (d02).

Sensors (all free / zero-auth):
  1. GOES-19 GLM (AWS S3)        -> Day/Night stratified lightning, Multi-Scale FSS, SAL, Roebber
  2. CPTEC/INPE MERGE Hourly     -> Exact-window 0.1 deg (~10 km) rain FSS, SAL, 1-SEEPS, regional bias
  3. IEM / AWC METAR Chain       -> SBMO diurnal PBL (T2/Td2/wind) + SBSV -> SBAR -> SBMO frontal check

100% backward-compatible with existing verify_grids.npz & summary.json releases.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET
import numpy as np
import requests
from scipy.ndimage import label, uniform_filter
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap

GOES19_CUTOVER = datetime(2025, 4, 7, 0, 0)
UA = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"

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

RAIN_LEVELS = [1, 5, 10, 20, 35, 50, 75, 100, 150, 250]
RAIN_COLORS = [
    "#e1f5fe", "#b3e5fc", "#4fc3f7", "#0288d1", "#00e676",
    "#ffea00", "#ff9100", "#ff3d00", "#d500f9",
]

LPI_LEVELS = [1.5, 3.0, 8.0, 20.0, 40.0, 80.0, 150.0, 250.0]
LPI_COLORS = ["#fef08a", "#fde047", "#fb923c", "#f97316", "#ef4444", "#d946ef", "#ffffff"]

# UTC hours corresponding to BRT diurnal phases (BRT = UTC - 3)
# Day convective peak: 12-18 BRT => 15-20 UTC (inclusive)
# Night PBL/GLM high-DE: 21-05 BRT => 00-08 UTC (inclusive)
DAY_HOURS_UTC = {15, 16, 17, 18, 19, 20}
NIGHT_HOURS_UTC = {0, 1, 2, 3, 4, 5, 6, 7, 8}


# ---------------------------------------------------------------------------
# 1. GOES-19 GLM (AWS S3) — with UTC hour tagging & NO surface parallax shift
# ---------------------------------------------------------------------------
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
    bucket: str, key: str, hour_utc: int,
    lat_min: float, lat_max: float, lon_min: float, lon_max: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    url = f"https://{bucket}.s3.amazonaws.com/{key}"
    try:
        r = requests.get(url, timeout=20, headers={"User-Agent": UA})
        if r.status_code != 200:
            return np.empty(0), np.empty(0), np.empty(0, dtype=np.int16)
        with tempfile.NamedTemporaryFile(suffix=".nc") as tmp:
            tmp.write(r.content)
            tmp.flush()
            ds = xr.open_dataset(tmp.name)
            if "flash_lat" not in ds or ds.sizes.get("number_of_flashes", 0) == 0:
                ds.close()
                return np.empty(0), np.empty(0), np.empty(0, dtype=np.int16)
            fl_lat = ds["flash_lat"].values
            fl_lon = ds["flash_lon"].values
            ds.close()
        m = (fl_lat >= lat_min) & (fl_lat <= lat_max) & (fl_lon >= lon_min) & (fl_lon <= lon_max)
        n = int(m.sum())
        return fl_lat[m], fl_lon[m], np.full(n, hour_utc, dtype=np.int16)
    except Exception:
        return np.empty(0), np.empty(0), np.empty(0, dtype=np.int16)


def rasterize_flashes(
    fl_lat: np.ndarray, fl_lon: np.ndarray, xlat: np.ndarray, xlong: np.ndarray
) -> np.ndarray:
    """Rasterize GLM flashes onto WRF d02 grid via nearest-index projection."""
    ny, nx = xlat.shape
    grid = np.zeros((ny, nx), dtype=np.float32)
    if fl_lat.size == 0:
        return grid
    lat0, lat1 = float(xlat.min()), float(xlat.max())
    lon0, lon1 = float(xlong.min()), float(xlong.max())
    iy = np.clip(np.round((fl_lat - lat0) / max(lat1 - lat0, 1e-6) * (ny - 1)).astype(int), 0, ny - 1)
    ix = np.clip(np.round((fl_lon - lon0) / max(lon1 - lon0, 1e-6) * (nx - 1)).astype(int), 0, nx - 1)
    np.add.at(grid, (iy, ix), 1.0)
    return grid


# ---------------------------------------------------------------------------
# 2. Spatial Verification Metrics: FSS, SAL (Wernli 2009), Roebber, 1-SEEPS
# ---------------------------------------------------------------------------
def compute_fss_multiscale(
    fcst_bin: np.ndarray, obs_bin: np.ndarray, windows: list[int], grid_km: float
) -> dict:
    """Roberts & Lean (2008) FSS with raw FBS/WFBS exported for exact multi-day pooling."""
    f = fcst_bin.astype(np.float64)
    o = obs_bin.astype(np.float64)
    base_rate_obs = float(o.mean())
    base_rate_fcst = float(f.mean())
    fss_uniform = round(0.5 + 0.5 * base_rate_obs, 4)

    out = {
        "obs_base_rate": round(base_rate_obs, 5),
        "fcst_base_rate": round(base_rate_fcst, 5),
        "fss_uniform": fss_uniform,
        "scales": {},
    }
    for n in windows:
        fn = uniform_filter(f, size=n, mode="constant", cval=0.0)
        on = uniform_filter(o, size=n, mode="constant", cval=0.0)
        fbs = float(np.mean((fn - on) ** 2))
        wfbs = float(np.mean(fn ** 2 + on ** 2))
        fss = (1.0 - fbs / wfbs) if wfbs > 1e-12 else None
        key = f"{int(round(n * grid_km))}km"
        out["scales"][key] = {
            "n_cells": n,
            "fss": round(fss, 4) if fss is not None else None,
            "fbs": round(fbs, 6),
            "wfbs": round(wfbs, 6),
            "skillful": bool(fss is not None and fss >= fss_uniform),
        }
    return out


def compute_roebber_neighborhood(
    fcst_bin: np.ndarray, obs_bin: np.ndarray, n_cells: int = 5
) -> dict:
    """Neighborhood contingency metrics (POD, SR, FAR, CSI, FBI) for Roebber diagrams."""
    f_nb = uniform_filter(fcst_bin.astype(np.float32), size=n_cells, mode="constant", cval=0.0) > 0
    o_nb = uniform_filter(obs_bin.astype(np.float32), size=n_cells, mode="constant", cval=0.0) > 0
    hits = int(np.sum(f_nb & o_nb))
    misses = int(np.sum((~f_nb) & o_nb))
    fa = int(np.sum(f_nb & (~o_nb)))
    cn = int(np.sum((~f_nb) & (~o_nb)))
    pod = hits / (hits + misses) if (hits + misses) > 0 else None
    sr = hits / (hits + fa) if (hits + fa) > 0 else None
    far = fa / (hits + fa) if (hits + fa) > 0 else None
    csi = hits / (hits + misses + fa) if (hits + misses + fa) > 0 else None
    fbi = (hits + fa) / (hits + misses) if (hits + misses) > 0 else None
    return {
        "n_cells": n_cells,
        "hits": hits, "misses": misses, "false_alarms": fa, "correct_negatives": cn,
        "pod": round(pod, 4) if pod is not None else None,
        "sr": round(sr, 4) if sr is not None else None,
        "far": round(far, 4) if far is not None else None,
        "csi": round(csi, 4) if csi is not None else None,
        "fbi": round(fbi, 4) if fbi is not None else None,
    }


def _sal_objects(field: np.ndarray, thresh: float):
    """Identify contiguous objects above threshold and compute Wernli et al. (2009) stats."""
    f = np.maximum(0.0, field.astype(np.float64))
    mask = f >= thresh
    labeled, nobj = label(mask)
    if nobj == 0:
        return 0.0, None, 0.0, 0
    ny, nx = f.shape
    yy, xx = np.indices((ny, nx), dtype=np.float64)
    total_r = 0.0
    v_sum = 0.0
    cx_sum = 0.0
    cy_sum = 0.0
    obj_r, obj_cx, obj_cy = [], [], []
    for k in range(1, nobj + 1):
        om = labeled == k
        vals = f[om]
        rk = float(vals.sum())
        rmax = float(vals.max())
        if rk <= 0 or rmax <= 0:
            continue
        vk = rk / rmax
        cxk = float((xx[om] * vals).sum() / rk)
        cyk = float((yy[om] * vals).sum() / rk)
        total_r += rk
        v_sum += rk * vk
        cx_sum += rk * cxk
        cy_sum += rk * cyk
        obj_r.append(rk)
        obj_cx.append(cxk)
        obj_cy.append(cyk)
    if total_r <= 0:
        return 0.0, None, 0.0, 0
    v_norm = v_sum / total_r
    cx_tot = cx_sum / total_r
    cy_tot = cy_sum / total_r
    r_dist = sum(
        rk * np.hypot(cxk - cx_tot, cyk - cy_tot)
        for rk, cxk, cyk in zip(obj_r, obj_cx, obj_cy)
    ) / total_r
    return v_norm, (cx_tot, cy_tot), r_dist, len(obj_r)


def compute_sal(fcst: np.ndarray, obs: np.ndarray, f_thresh: float, o_thresh: float) -> dict:
    """Wernli et al. (2009) Structure-Amplitude-Location (SAL) verification."""
    f = np.maximum(0.0, fcst.astype(np.float64))
    o = np.maximum(0.0, obs.astype(np.float64))
    mf, mo = float(f.mean()), float(o.mean())
    if (mf + mo) < 1e-9:
        return {"S": None, "A": 0.0, "L": None, "L1": None, "L2": None, "n_obj_fcst": 0, "n_obj_obs": 0}
    amp = (mf - mo) / (0.5 * (mf + mo))
    vf, cf, rf, nf = _sal_objects(f, f_thresh)
    vo, co, ro, no = _sal_objects(o, o_thresh)
    if nf == 0 or no == 0 or cf is None or co is None:
        return {
            "S": None, "A": round(amp, 4), "L": None, "L1": None, "L2": None,
            "n_obj_fcst": nf, "n_obj_obs": no,
        }
    struct = (vf - vo) / (0.5 * (vf + vo)) if (vf + vo) > 1e-9 else 0.0
    ny, nx = f.shape
    d_max = float(np.hypot(ny, nx))
    l1 = float(np.hypot(cf[0] - co[0], cf[1] - co[1]) / d_max)
    l2 = float(2.0 * abs(rf - ro) / d_max)
    loc = l1 + l2
    return {
        "S": round(struct, 4),
        "A": round(amp, 4),
        "L": round(loc, 4),
        "L1": round(l1, 4),
        "L2": round(l2, 4),
        "n_obj_fcst": nf,
        "n_obj_obs": no,
    }


def compute_one_minus_seeps(fcst_mm: np.ndarray, obs_mm: np.ndarray, dry_thresh: float = 0.2) -> dict:
    """ECMWF-style 1-SEEPS on 3 categories (Dry <0.2mm, Light, Heavy >67th wet percentile)."""
    f = fcst_mm.ravel()
    o = obs_mm.ravel()
    wet_o = o[o >= dry_thresh]
    p1 = float(np.mean(o < dry_thresh))
    if p1 < 0.05 or p1 > 0.95 or wet_o.size < 10:
        return {"one_minus_seeps": None, "p1_dry": round(p1, 4), "heavy_thresh_mm": None}
    heavy_thr = float(np.percentile(wet_o, 66.67))
    heavy_thr = max(heavy_thr, dry_thresh + 0.5)
    p3 = (1.0 - p1) / 3.0

    def cat(arr):
        c = np.zeros(arr.size, dtype=int)
        c[(arr >= dry_thresh) & (arr < heavy_thr)] = 1
        c[arr >= heavy_thr] = 2
        return c

    cf, co = cat(f), cat(o)
    # Standard Rodwell et al. (2010) SEEPS scoring matrix S[fcst, obs]
    s_mat = np.array([
        [0.0,                 1.0 / (1.0 - p1),              4.0 / (1.0 - p1)],
        [1.0 / p1,            0.0,                           3.0 / (1.0 - p1)],
        [1.0 / p1 + 3.0 / (2.0 + p1), 3.0 / (2.0 + p1),      0.0],
    ], dtype=np.float64) * 0.5
    # Exact symmetric form: average penalty over all grid points
    err = float(np.mean(s_mat[cf, co]))
    return {
        "one_minus_seeps": round(1.0 - err, 4),
        "p1_dry": round(p1, 4),
        "heavy_thresh_mm": round(heavy_thr, 2),
        "p3_heavy": round(p3, 4),
    }


# ---------------------------------------------------------------------------
# 3. CPTEC/INPE MERGE Hourly GRIB2 (0.1 deg, exact WRF accumulation window)
# ---------------------------------------------------------------------------
def _fetch_merge_hour(dt_utc: datetime, lat_min: float, lat_max: float, lon_min: float, lon_max: float):
    url = (
        f"https://ftp.cptec.inpe.br/modelos/tempo/MERGE/GPM/HOURLY/"
        f"{dt_utc.year:04d}/{dt_utc.month:02d}/{dt_utc.day:02d}/"
        f"MERGE_CPTEC_{dt_utc.strftime('%Y%m%d%H')}.grib2"
    )
    try:
        r = requests.get(url, timeout=20, headers={"User-Agent": UA})
        if r.status_code != 200 or len(r.content) < 1000:
            return None
        with tempfile.NamedTemporaryFile(suffix=".grib2") as tmp:
            tmp.write(r.content)
            tmp.flush()
            ds = xr.open_dataset(
                tmp.name, engine="cfgrib",
                backend_kwargs={"indexpath": ""},
            )
            var_name = next((v for v in ("rdp", "prec", "tp", "prate") if v in ds.data_vars), list(ds.data_vars)[0])
            lats = ds["latitude"].values.astype(np.float64)
            lons = ds["longitude"].values.astype(np.float64)
            lons = np.where(lons > 180.0, lons - 360.0, lons)
            rdp = np.nan_to_num(ds[var_name].values.astype(np.float32), nan=0.0)
            if rdp.ndim > 2:
                rdp = rdp.reshape(-1, rdp.shape[-2], rdp.shape[-1])[0]
            ds.close()
        la_idx = np.where((lats >= lat_min - 0.1) & (lats <= lat_max + 0.1))[0]
        lo_idx = np.where((lons >= lon_min - 0.1) & (lons <= lon_max + 0.1))[0]
        if la_idx.size == 0 or lo_idx.size == 0:
            return None
        sub = rdp[np.ix_(la_idx, lo_idx)]
        return lats[la_idx], lons[lo_idx], np.maximum(0.0, sub)
    except Exception as exc:
        if not getattr(_fetch_merge_hour, "_logged_err", False):
            _fetch_merge_hour._logged_err = True
            print(f"[MERGE WARN] {url} -> {type(exc).__name__}: {exc}")
        return None


def fetch_merge_window(
    t_start: datetime, t_end: datetime,
    lat_min: float, lat_max: float, lon_min: float, lon_max: float,
):
    """Download & accumulate CPTEC MERGE hourly GRIB2 over [t_start+1h .. t_end]."""
    hours = []
    cur = t_start + timedelta(hours=1)
    while cur <= t_end:
        hours.append(cur)
        cur += timedelta(hours=1)
    if not hours:
        return None, None, None, 0, 0

    results = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_fetch_merge_hour, dt, lat_min, lat_max, lon_min, lon_max) for dt in hours]
        for fut in futs:
            res = fut.result()
            if res is not None:
                results.append(res)

    if not results:
        return None, None, None, 0, len(hours)
    m_lats, m_lons, acc = results[0][0], results[0][1], np.zeros_like(results[0][2], dtype=np.float32)
    for _, _, arr in results:
        if arr.shape == acc.shape:
            acc += arr
    return m_lats, m_lons, acc, len(results), len(hours)


def upscale_wrf_to_merge(
    wrf_rain: np.ndarray, xlat: np.ndarray, xlong: np.ndarray,
    m_lats: np.ndarray, m_lons: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Conservative area-average of 3 km WRF rain onto 0.1 deg MERGE cells."""
    ny_m, nx_m = m_lats.size, m_lons.size
    sum_grid = np.zeros((ny_m, nx_m), dtype=np.float64)
    cnt_grid = np.zeros((ny_m, nx_m), dtype=np.int32)
    dlat = float(abs(m_lats[1] - m_lats[0])) if ny_m > 1 else 0.1
    dlon = float(abs(m_lons[1] - m_lons[0])) if nx_m > 1 else 0.1
    iy = np.round((xlat - m_lats[0]) / dlat).astype(int)
    ix = np.round((xlong - m_lons[0]) / dlon).astype(int)
    valid = (iy >= 0) & (iy < ny_m) & (ix >= 0) & (ix < nx_m)
    np.add.at(sum_grid, (iy[valid], ix[valid]), wrf_rain[valid])
    np.add.at(cnt_grid, (iy[valid], ix[valid]), 1)
    mask = cnt_grid > 0
    out = np.zeros((ny_m, nx_m), dtype=np.float32)
    out[mask] = (sum_grid[mask] / cnt_grid[mask]).astype(np.float32)
    return out, mask


# ---------------------------------------------------------------------------
# 4. METAR Surface & Frontal Chain (IEM ASOS primary, AWC JSON fallback)
# ---------------------------------------------------------------------------
def fetch_metar_iem(station: str, t_start: datetime, t_end: datetime) -> list[dict]:
    """Fetch hourly METAR observations from Iowa Environmental Mesonet archive."""
    t_end_pad = t_end + timedelta(days=1)
    url = (
        f"https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?"
        f"station={station}&data=tmpc&data=dwpc&data=sknt&data=drct&data=alti&data=wxcodes"
        f"&year1={t_start.year}&month1={t_start.month}&day1={t_start.day}"
        f"&year2={t_end_pad.year}&month2={t_end_pad.month}&day2={t_end_pad.day}"
        f"&tz=Etc%2FUTC&format=onlycomma&latlon=no&elev=no&missing=M&trace=T&direct=no&report_type=3"
    )
    rows = []
    try:
        r = requests.get(url, timeout=20, headers={"User-Agent": UA})
        if r.status_code != 200:
            return rows
        lines = r.text.strip().splitlines()
        if len(lines) < 2:
            return rows
        for line in lines[1:]:
            parts = line.split(",")
            if len(parts) < 8:
                continue
            try:
                dt = datetime.strptime(parts[1][:16], "%Y-%m-%d %H:%M")
            except Exception:
                continue
            if dt < t_start or dt > t_end:
                continue
            def _f(v):
                return float(v) if v not in ("M", "", "None") else None
            alti_in = _f(parts[6])
            qnh_hpa = round(alti_in * 33.8639, 1) if alti_in is not None else None
            sknt = _f(parts[4])
            rows.append({
                "utc": dt.strftime("%Y-%m-%d %H:%M"),
                "hour_utc": dt.hour,
                "t2_c": _f(parts[2]),
                "td2_c": _f(parts[3]),
                "wspd_kmh": round(sknt * 1.852, 1) if sknt is not None else None,
                "wdir_deg": _f(parts[5]),
                "qnh_hpa": qnh_hpa,
                "wx": parts[7] if parts[7] not in ("M", "") else "",
            })
    except Exception:
        pass
    if rows:
        return rows
    # Fallback: AviationWeather.gov JSON API (covers last ~48-72h reliably including SBAR)
    try:
        hours_back = max(24, min(96, int((datetime.now(timezone.utc).replace(tzinfo=None) - t_start).total_seconds() / 3600) + 6))
        awc_url = f"https://aviationweather.gov/api/data/metar?ids={station}&hours={hours_back}&format=json"
        r = requests.get(awc_url, timeout=20, headers={"User-Agent": UA})
        if r.status_code == 200 and r.text.strip().startswith("["):
            for item in r.json():
                rt = item.get("reportTime") or ""
                try:
                    dt = datetime.strptime(rt[:16], "%Y-%m-%dT%H:%M")
                except Exception:
                    continue
                if dt < t_start or dt > t_end:
                    continue
                wspd_kt = item.get("wspd")
                rows.append({
                    "utc": dt.strftime("%Y-%m-%d %H:%M"),
                    "hour_utc": dt.hour,
                    "t2_c": float(item["temp"]) if item.get("temp") is not None else None,
                    "td2_c": float(item["dewp"]) if item.get("dewp") is not None else None,
                    "wspd_kmh": round(float(wspd_kt) * 1.852, 1) if isinstance(wspd_kt, (int, float)) else None,
                    "wdir_deg": float(item["wdir"]) if isinstance(item.get("wdir"), (int, float)) else None,
                    "qnh_hpa": float(item["altim"]) if item.get("altim") is not None else None,
                    "wx": str(item.get("wxString") or ""),
                })
            rows.sort(key=lambda x: x["utc"])
    except Exception:
        pass
    return rows




def fetch_metar_chain_batch(
    stations: tuple[str, ...], t_start: datetime, t_end: datetime
) -> dict[str, list[dict]]:
    """Fetch all stations in ONE IEM request (avoids 1 req/s IP throttle) with backoff + AWC batch fallback."""
    import random, time
    out: dict[str, list[dict]] = {st: [] for st in stations}
    t_end_pad = t_end + timedelta(days=1)
    st_params = "&".join(f"station={st}" for st in stations)
    url = (
        f"https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?"
        f"{st_params}&data=tmpc&data=dwpc&data=sknt&data=drct&data=alti&data=wxcodes"
        f"&year1={t_start.year}&month1={t_start.month}&day1={t_start.day}"
        f"&year2={t_end_pad.year}&month2={t_end_pad.month}&day2={t_end_pad.day}"
        f"&tz=Etc%2FUTC&format=onlycomma&latlon=no&elev=no&missing=M&trace=T&direct=no&report_type=3"
    )
    def _f(v):
        return float(v) if v not in ("M", "", "None") else None

    for attempt in range(4):
        try:
            r = requests.get(url, timeout=25, headers={"User-Agent": UA})
            if r.status_code == 200:
                lines = r.text.strip().splitlines()
                for line in lines[1:]:
                    parts = line.split(",")
                    if len(parts) < 8:
                        continue
                    st = parts[0].strip().upper()
                    if st not in out:
                        continue
                    try:
                        dt = datetime.strptime(parts[1][:16], "%Y-%m-%d %H:%M")
                    except Exception:
                        continue
                    if dt < t_start or dt > t_end:
                        continue
                    alti_in = _f(parts[6])
                    sknt = _f(parts[4])
                    out[st].append({
                        "utc": dt.strftime("%Y-%m-%d %H:%M"),
                        "hour_utc": dt.hour,
                        "t2_c": _f(parts[2]),
                        "td2_c": _f(parts[3]),
                        "wspd_kmh": round(sknt * 1.852, 1) if sknt is not None else None,
                        "wdir_deg": _f(parts[5]),
                        "qnh_hpa": round(alti_in * 33.8639, 1) if alti_in is not None else None,
                        "wx": parts[7] if parts[7] not in ("M", "") else "",
                    })
                break
            if r.status_code in (429, 503):
                time.sleep((2 ** attempt) * 1.5 + random.uniform(0.3, 1.2))
            else:
                print(f"[METAR IEM WARN] HTTP {r.status_code}")
                break
        except Exception as exc:
            print(f"[METAR IEM WARN] attempt {attempt+1}: {exc}")
            time.sleep(2.0 + attempt)

    missing = [st for st in stations if not out[st]]
    age_days = (datetime.now(timezone.utc).replace(tzinfo=None) - t_start).total_seconds() / 86400.0
    if missing and age_days <= 29:
        try:
            date_iso = (t_end + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
            awc_url = (
                f"https://aviationweather.gov/api/data/metar?"
                f"ids={','.join(missing)}&date={date_iso}&hours={max(28, int((t_end - t_start).total_seconds() // 3600) + 4)}&format=json"
            )
            r = requests.get(awc_url, timeout=25, headers={"User-Agent": UA})
            if r.status_code == 200 and r.text.strip().startswith("["):
                for item in r.json():
                    st = (item.get("icaoId") or "").upper()
                    if st not in out:
                        continue
                    rt = (item.get("reportTime") or "").replace(" ", "T")
                    try:
                        dt = datetime.strptime(rt[:16], "%Y-%m-%dT%H:%M")
                    except Exception:
                        continue
                    if dt < t_start or dt > t_end:
                        continue
                    wspd_kt = item.get("wspd")
                    out[st].append({
                        "utc": dt.strftime("%Y-%m-%d %H:%M"),
                        "hour_utc": dt.hour,
                        "t2_c": float(item["temp"]) if item.get("temp") is not None else None,
                        "td2_c": float(item["dewp"]) if item.get("dewp") is not None else None,
                        "wspd_kmh": round(float(wspd_kt) * 1.852, 1) if isinstance(wspd_kt, (int, float)) else None,
                        "wdir_deg": float(item["wdir"]) if isinstance(item.get("wdir"), (int, float)) else None,
                        "qnh_hpa": float(item["altim"]) if item.get("altim") is not None else None,
                        "wx": str(item.get("wxString") or ""),
                    })
                for st in missing:
                    out[st].sort(key=lambda x: x["utc"])
        except Exception as exc:
            print(f"[METAR AWC WARN] {exc}")
    return out


def analyze_frontal_chain(chain: dict[str, list[dict]]) -> dict:
    """Detect S/SW wind shifts, QNH rises (>=2 hPa), and TS/RA codes along SBSV -> SBAR -> SBMO."""
    summary = {}
    frontal_hits = 0
    for st in ("SBSV", "SBAR", "SBMO"):
        obs = chain.get(st, [])
        if not obs:
            summary[st] = {"n_obs": 0}
            continue
        qnhs = [o["qnh_hpa"] for o in obs if o["qnh_hpa"] is not None]
        wdirs = [o["wdir_deg"] for o in obs if o["wdir_deg"] is not None]
        wxs = [o["wx"] for o in obs if o["wx"]]
        qnh_jump = round(max(qnhs) - min(qnhs), 1) if len(qnhs) >= 2 else 0.0
        has_south_wind = any(155.0 <= d <= 235.0 for d in wdirs)
        has_ts = any("TS" in w for w in wxs)
        has_ra = any("RA" in w or "SH" in w for w in wxs)
        if has_south_wind and (qnh_jump >= 2.0 or has_ra):
            frontal_hits += 1
        summary[st] = {
            "n_obs": len(obs),
            "qnh_range_hpa": qnh_jump,
            "south_wind_detected": has_south_wind,
            "metar_ts": has_ts,
            "metar_ra": has_ra,
        }
    return {
        "stations": summary,
        "frontal_signal_score": frontal_hits,
        "likely_frontal_passage": frontal_hits >= 2,
    }


def evaluate_sbmo_pbl(sbmo_obs: list[dict], summary_data: dict | None) -> dict:
    """Compare WRF Maceió/SBMO hourly T2 (and Td2 if present) against real SBMO METAR."""
    if not sbmo_obs or not summary_data:
        return {"matched_hours": 0}
    cities = summary_data.get("cities", {})
    wrf_maceio = []
    for k, v in cities.items():
        if k.lower().startswith("maceio") or k.lower().startswith("maceió"):
            wrf_maceio = v
            break
    if not wrf_maceio:
        return {"matched_hours": 0}

    wrf_by_key = {}
    for row in wrf_maceio:
        u_full = str(row.get("utc", "")).replace("T", " ").replace("_", " ")
        u = u_full[:13]
        if u not in wrf_by_key or u_full[14:16] == "00":
            wrf_by_key[u] = row

    pairs_t2, pairs_t2_day, pairs_t2_night = [], [], []
    pairs_td2 = []
    series_plot = []
    for ob in sbmo_obs:
        k = ob["utc"][:13]
        w = wrf_by_key.get(k)
        if not w:
            continue
        hr = ob["hour_utc"]
        wt = w.get("t2_c")
        ot = ob.get("t2_c")
        wtd = w.get("td2_c")
        otd = ob.get("td2_c")
        if wt is not None and ot is not None:
            diff = float(wt) - float(ot)
            pairs_t2.append(diff)
            if hr in DAY_HOURS_UTC:
                pairs_t2_day.append(diff)
            elif hr in NIGHT_HOURS_UTC:
                pairs_t2_night.append(diff)
            series_plot.append({
                "utc": ob["utc"], "wrf_t2": float(wt), "obs_t2": float(ot),
                "wrf_td2": float(wtd) if wtd is not None else None,
                "obs_td2": float(otd) if otd is not None else None,
            })
        if wtd is not None and otd is not None:
            pairs_td2.append(float(wtd) - float(otd))

    def _stats(arr):
        if not arr:
            return {"bias": None, "mae": None, "n": 0}
        a = np.array(arr, dtype=np.float64)
        return {"bias": round(float(a.mean()), 2), "mae": round(float(np.abs(a).mean()), 2), "n": int(a.size)}

    return {
        "matched_hours": len(pairs_t2),
        "t2_all": _stats(pairs_t2),
        "t2_day_12_18brt": _stats(pairs_t2_day),
        "t2_night_21_05brt": _stats(pairs_t2_night),
        "td2_all": _stats(pairs_td2),
        "_series": series_plot,
    }


def infer_synoptic_regime(
    cli_regime: str, cli_coupled: str,
    total_flashes: int, merge_mean_al: float | None,
    frontal_info: dict, t0: datetime,
) -> dict:
    """Assign 1 of 5 peer-reviewed Alagoas regimes + multi-system coupling flag."""
    if cli_regime != "auto":
        coupled = cli_coupled == "true"
        return {"regime": cli_regime, "coupled": coupled, "source": "manual_override"}

    likely_front = bool(frontal_info.get("likely_frontal_passage"))
    rain_sig = (merge_mean_al or 0.0) >= 2.0
    flash_sig = total_flashes >= 20
    summer = t0.month in (11, 12, 1, 2, 3, 4)

    if likely_front and flash_sig and summer:
        return {"regime": "VCAN_CAN", "coupled": True, "source": "auto_heuristic_coupled_front_vcan"}
    if likely_front:
        return {"regime": "SISTEMA_FRONTAL", "coupled": False, "source": "auto_heuristic_metar_chain"}
    if flash_sig and summer:
        return {"regime": "VCAN_CAN", "coupled": False, "source": "auto_heuristic_summer_glm"}
    if rain_sig and not flash_sig:
        return {"regime": "POA_DOL", "coupled": False, "source": "auto_heuristic_warm_rain"}
    if not rain_sig and not flash_sig:
        return {"regime": "SECO_ALISIOS", "coupled": False, "source": "auto_heuristic_dry"}
    return {"regime": "ZCIT_VCMN", "coupled": False, "source": "auto_heuristic_other_convective"}


# ---------------------------------------------------------------------------
# 5. Drawing & LPI helpers
# ---------------------------------------------------------------------------
def draw_alagoas_overlay(ax, border_color: str = "#111111", text_color: str = "#111111") -> None:
    blon = [p[0] for p in ALAGOAS_BORDER]
    blat = [p[1] for p in ALAGOAS_BORDER]
    ax.plot(blon, blat, color=border_color, linewidth=1.4, zorder=5)
    for cname, (clon, clat) in MAP_CITIES.items():
        ax.scatter([clon], [clat], s=14, color=border_color, marker="^", zorder=6)
        ax.text(
            clon + 0.04, clat + 0.03, cname, fontsize=7.0, fontweight="bold",
            color=text_color, zorder=7,
            bbox=dict(boxstyle="round,pad=0.10", facecolor="white", alpha=0.65, edgecolor="none"),
        )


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
    ap.add_argument("--summary-json", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--init-date", required=True, help="YYYYMMDD_HH")
    ap.add_argument("--run-hours", type=int, required=True)
    ap.add_argument(
        "--regime", default="auto",
        choices=["auto", "VCAN_CAN", "SISTEMA_FRONTAL", "POA_DOL", "ZCIT_VCMN", "SECO_ALISIOS"],
    )
    ap.add_argument("--coupled", default="auto", choices=["auto", "true", "false"])
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = datetime.strptime(args.init_date, "%Y%m%d_%H")
    spinup = 6 if args.run_hours >= 12 else 0
    t_start = t0 + timedelta(hours=spinup)
    t_end = t0 + timedelta(hours=args.run_hours)

    summary_data = None
    if args.summary_json and Path(args.summary_json).exists():
        summary_data = json.loads(Path(args.summary_json).read_text(encoding="utf-8"))

    # --- Load WRF grids ---
    max_lpi_day = None
    max_lpi_night = None
    if args.grids_npz:
        z = np.load(args.grids_npz)
        xlat, xlong = z["xlat"], z["xlong"]
        max_refd = z["max_refd"]
        max_wup = z["max_wup"]
        max_lpi = z["max_lpi"]
        max_gust = z["max_gust"]
        max_flash_min = z["max_flash_min"]
        total_rain = z["total_rain"]
        if "max_lpi_day" in z:
            max_lpi_day = z["max_lpi_day"]
        if "max_lpi_night" in z:
            max_lpi_night = z["max_lpi_night"]
    else:
        files = sorted(work_dir.glob("wrfout_d02_*"))
        if not files:
            raise FileNotFoundError("No wrfout_d02_* files found!")
        ds0 = xr.open_dataset(files[0])
        xlat = ds0["XLAT"].isel(Time=0).values
        xlong = ds0["XLONG"].isel(Time=0).values
        ds0.close()
        max_refd = np.zeros_like(xlat)
        max_wup = np.zeros_like(xlat)
        max_lpi = np.zeros_like(xlat)
        max_lpi_day = np.zeros_like(xlat)
        max_lpi_night = np.zeros_like(xlat)
        max_flash_min = np.zeros_like(xlat)
        max_gust = np.zeros_like(xlat)
        rain_start = None
        rain_end = np.zeros_like(xlat)
        for fp in files:
            ds = xr.open_dataset(fp)
            raw_t = ds["Times"].isel(Time=0).values
            t_str = raw_t.tobytes().decode("utf-8", errors="ignore").strip() if hasattr(raw_t, "tobytes") else str(raw_t)
            dt_f = datetime.strptime(t_str[:16], "%Y-%m-%d_%H:%M")
            fhr_real = (dt_f - t0).total_seconds() / 3600.0
            if fhr_real < spinup:
                ds.close()
                continue
            if "REFD_MAX" in ds:
                max_refd = np.maximum(max_refd, ds["REFD_MAX"].isel(Time=0).values)
            if "W_UP_MAX" in ds:
                max_wup = np.maximum(max_wup, ds["W_UP_MAX"].isel(Time=0).values)
            lpi_now = compute_lpi_yair2010(ds)
            max_lpi = np.maximum(max_lpi, lpi_now)
            if dt_f.hour in DAY_HOURS_UTC:
                max_lpi_day = np.maximum(max_lpi_day, lpi_now)
            elif dt_f.hour in NIGHT_HOURS_UTC:
                max_lpi_night = np.maximum(max_lpi_night, lpi_now)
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

    lat_min, lat_max = float(xlat.min()), float(xlat.max())
    lon_min, lon_max = float(xlong.min()), float(xlong.max())

    # --- Sensor 1: GOES-19 GLM ---
    session = requests.Session()
    session.headers.update({"User-Agent": UA})
    all_keys: list[tuple[str, str, int]] = []
    for h in range(spinup, args.run_hours):
        dt_h = t0 + timedelta(hours=h)
        bucket = select_goes_bucket(dt_h)
        try:
            keys = list_glm_keys(session, bucket, dt_h)
            for k in keys[::3]:
                all_keys.append((bucket, k, dt_h.hour))
        except Exception as exc:
            print(f"[GLM WARN] Failed listing {bucket} {dt_h}: {exc}")

    lats_list, lons_list, hrs_list = [], [], []
    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = [
            pool.submit(fetch_flashes_from_key, b, k, hr, lat_min, lat_max, lon_min, lon_max)
            for b, k, hr in all_keys
        ]
        for fut in futs:
            la, lo, hr = fut.result()
            if la.size:
                lats_list.append(la)
                lons_list.append(lo)
                hrs_list.append(hr)

    fl_lat = np.concatenate(lats_list) if lats_list else np.empty(0)
    fl_lon = np.concatenate(lons_list) if lons_list else np.empty(0)
    fl_hr = np.concatenate(hrs_list) if hrs_list else np.empty(0, dtype=np.int16)

    day_mask = np.isin(fl_hr, list(DAY_HOURS_UTC))
    night_mask = np.isin(fl_hr, list(NIGHT_HOURS_UTC))

    glm_grid_all = rasterize_flashes(fl_lat, fl_lon, xlat, xlong)
    glm_grid_day = rasterize_flashes(fl_lat[day_mask], fl_lon[day_mask], xlat, xlong)
    glm_grid_night = rasterize_flashes(fl_lat[night_mask], fl_lon[night_mask], xlat, xlong)

    # GLM spatial metrics (LPI >= 1.5 J/kg vs GLM >= 1 flash)
    fss_glm_all = compute_fss_multiscale(max_lpi >= 1.5, glm_grid_all >= 1.0, [3, 5, 9, 15], grid_km=3.0)
    sal_glm_all = compute_sal(max_lpi, uniform_filter(glm_grid_all, size=3), f_thresh=1.5, o_thresh=0.1)
    roebber_glm_15km = compute_roebber_neighborhood(max_lpi >= 1.5, glm_grid_all >= 1.0, n_cells=5)

    glm_diurnal = {
        "day_12_18brt_flashes": int(day_mask.sum()),
        "night_21_05brt_flashes": int(night_mask.sum()),
        "other_hours_flashes": int(fl_lat.size - day_mask.sum() - night_mask.sum()),
    }
    if max_lpi_day is not None:
        glm_diurnal["fss_day"] = compute_fss_multiscale(max_lpi_day >= 1.5, glm_grid_day >= 1.0, [3, 5, 9], grid_km=3.0)
    if max_lpi_night is not None:
        glm_diurnal["fss_night"] = compute_fss_multiscale(max_lpi_night >= 1.5, glm_grid_night >= 1.0, [3, 5, 9], grid_km=3.0)

    # --- Sensor 2: CPTEC/INPE MERGE Hourly GRIB2 ---
    m_lats, m_lons, merge_acc, m_ok, m_tot = fetch_merge_window(
        t_start, t_end, lat_min, lat_max, lon_min, lon_max
    )
    merge_section: dict = {"available": False, "hours_ok": m_ok, "hours_expected": m_tot}
    wrf_10km = None
    merge_mean_al = None
    if merge_acc is not None and m_ok >= max(1, int(0.75 * m_tot)):
        wrf_10km, valid_m = upscale_wrf_to_merge(total_rain, xlat, xlong, m_lats, m_lons)
        mlon2d, mlat2d = np.meshgrid(m_lons, m_lats)
        al_mask = valid_m & (mlat2d >= -10.50) & (mlat2d <= -8.80) & (mlon2d >= -38.30) & (mlon2d <= -35.10)
        merge_mean_al = float(merge_acc[al_mask].mean()) if al_mask.any() else float(merge_acc[valid_m].mean())
        wrf_mean_al = float(wrf_10km[al_mask].mean()) if al_mask.any() else float(wrf_10km[valid_m].mean())

        reg_rain = {}
        for rname, (la0, la1, lo0, lo1) in REGIONS.items():
            rm = valid_m & (mlat2d >= la0) & (mlat2d <= la1) & (mlon2d >= lo0) & (mlon2d <= lo1)
            if rm.any():
                w_m = float(wrf_10km[rm].mean())
                o_m = float(merge_acc[rm].mean())
                reg_rain[rname] = {
                    "merge_mean_mm": round(o_m, 1),
                    "merge_max_mm": round(float(merge_acc[rm].max()), 1),
                    "wrf_10km_mean_mm": round(w_m, 1),
                    "bias_mm": round(w_m - o_m, 1),
                }

        merge_section = {
            "available": True,
            "hours_ok": m_ok,
            "hours_expected": m_tot,
            "alagoas_merge_mean_mm": round(merge_mean_al, 2),
            "alagoas_wrf10km_mean_mm": round(wrf_mean_al, 2),
            "alagoas_bias_mm": round(wrf_mean_al - merge_mean_al, 2),
            "d02_merge_max_mm": round(float(merge_acc[valid_m].max()), 1),
            "fss_1mm": compute_fss_multiscale(wrf_10km >= 1.0, merge_acc >= 1.0, [1, 2, 3], grid_km=11.0),
            "fss_5mm": compute_fss_multiscale(wrf_10km >= 5.0, merge_acc >= 5.0, [1, 2, 3], grid_km=11.0),
            "fss_20mm": compute_fss_multiscale(wrf_10km >= 20.0, merge_acc >= 20.0, [1, 2, 3], grid_km=11.0),
            "sal_rain_1mm": compute_sal(wrf_10km * valid_m, merge_acc * valid_m, f_thresh=1.0, o_thresh=1.0),
            "seeps": compute_one_minus_seeps(wrf_10km[valid_m], merge_acc[valid_m]),
            "regions": reg_rain,
        }

    # --- Sensor 3: METAR Chain (SBSV -> SBAR -> SBMO) ---
    metar_chain = fetch_metar_chain_batch(("SBSV", "SBAR", "SBMO", "SBRF"), t_start, t_end)

    frontal_info = analyze_frontal_chain(metar_chain)
    sbmo_pbl = evaluate_sbmo_pbl(metar_chain.get("SBMO", []), summary_data)
    sbmo_series = sbmo_pbl.pop("_series", [])

    synoptic_regime = infer_synoptic_regime(
        args.regime, args.coupled, int(fl_lat.size), merge_mean_al, frontal_info, t0
    )

    # --- Assemble backward-compatible + Fase 1 Scorecard JSON ---
    scorecard = {
        "schema_version": "fase1_multisensor_v1",
        "init_date": args.init_date,
        "window_utc": [
            t_start.strftime("%Y-%m-%d %H:00Z"),
            t_end.strftime("%Y-%m-%d %H:00Z"),
        ],
        "synoptic_regime": synoptic_regime,
        "goes_bucket": select_goes_bucket(t0),
        "glm_files_sampled": len(all_keys),
        "total_d02_flashes_sampled": int(fl_lat.size),
        "glm_diurnal": glm_diurnal,
        "fss_glm": fss_glm_all,
        "sal_glm": sal_glm_all,
        "roebber_glm_15km": roebber_glm_15km,
        "merge_rain": merge_section,
        "metar_sbmo_pbl": sbmo_pbl,
        "frontal_chain_sbsv_sbar_sbmo": frontal_info,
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
            "glm_day_flashes": int((fmask & day_mask).sum()),
            "glm_night_flashes": int((fmask & night_mask).sum()),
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

    (out_dir / "hindcast_scorecard.json").write_text(json.dumps(scorecard, indent=2), encoding="utf-8")

    # --- 6-Panel Visual Scorecard PNG ---
    fig, axes = plt.subplots(2, 3, figsize=(18.5, 11.2), dpi=135, constrained_layout=True)
    ax0, ax1, ax2 = axes[0, 0], axes[0, 1], axes[0, 2]
    ax3, ax4, ax5 = axes[1, 0], axes[1, 1], axes[1, 2]

    reg_tag = f"{synoptic_regime['regime']}" + (" + ACOPLADO" if synoptic_regime["coupled"] else "")
    fig.suptitle(
        f"Auditoria Multi-Sensor Fase 1 — WRF d02 ({args.init_date}, +{spinup}h..+{args.run_hours}h) | Regime: {reg_tag}",
        fontsize=13, fontweight="bold",
    )

    # Panel 1: REFD + GLM Day/Night
    cmap_ref = ListedColormap(REFD_COLORS)
    norm_ref = BoundaryNorm(REFD_LEVELS, cmap_ref.N, clip=True)
    im0 = ax0.pcolormesh(xlong, xlat, np.ma.masked_less(max_refd, 20.0), cmap=cmap_ref, norm=norm_ref, shading="auto")
    if day_mask.any():
        ax0.scatter(fl_lon[day_mask], fl_lat[day_mask], s=6, c="#111111", alpha=0.65, label=f"GLM Dia ({day_mask.sum()})", zorder=4)
    if night_mask.any():
        ax0.scatter(fl_lon[night_mask], fl_lat[night_mask], s=6, c="#00e5ff", alpha=0.75, label=f"GLM Noite ({night_mask.sum()})", zorder=4)
    other_m = (~day_mask) & (~night_mask)
    if other_m.any():
        ax0.scatter(fl_lon[other_m], fl_lat[other_m], s=5, c="#7c3aed", alpha=0.55, label=f"GLM Outros ({other_m.sum()})", zorder=4)
    if fl_lat.size:
        ax0.legend(loc="lower right", fontsize=7.5)
    draw_alagoas_overlay(ax0)
    ax0.set_title(f"WRF Max REFD + GLM Dia/Noite (n={fl_lat.size})")
    ax0.set_ylabel("Latitude")
    fig.colorbar(im0, ax=ax0, label="dBZ", shrink=0.80)

    # Panel 2: LPI + FSS/SAL summary
    cmap_lpi = ListedColormap(LPI_COLORS)
    norm_lpi = BoundaryNorm(LPI_LEVELS, cmap_lpi.N, clip=True)
    im1 = ax1.pcolormesh(xlong, xlat, np.ma.masked_less(max_lpi, 1.5), cmap=cmap_lpi, norm=norm_lpi, shading="auto")
    if fl_lat.size:
        ax1.scatter(fl_lon, fl_lat, s=5, c="#00e5ff", alpha=0.7, zorder=4)
    draw_alagoas_overlay(ax1)
    fss15 = fss_glm_all["scales"].get("15km", {}).get("fss")
    sal_s, sal_a, sal_l = sal_glm_all["S"], sal_glm_all["A"], sal_glm_all["L"]
    ax1.set_title(
        f"WRF LPI Máx ({max_lpi.max():.1f} J/kg) vs GLM\n"
        f"FSS(15km)={fss15 if fss15 is not None else 'N/A'} | SAL=({sal_s},{sal_a},{sal_l})"
    )
    fig.colorbar(im1, ax=ax1, label="LPI (J/kg)", shrink=0.80)

    # Panel 3: WRF Rain 3 km
    cmap_rain = ListedColormap(RAIN_COLORS)
    norm_rain = BoundaryNorm(RAIN_LEVELS, cmap_rain.N, clip=True)
    im2 = ax2.pcolormesh(xlong, xlat, np.ma.masked_less(total_rain, 1.0), cmap=cmap_rain, norm=norm_rain, shading="auto")
    draw_alagoas_overlay(ax2)
    ax2.set_title(f"WRF 3 km Chuva Acumulada\n(Máx d02: {total_rain.max():.1f} mm)")
    fig.colorbar(im2, ax=ax2, label="mm", shrink=0.80)

    # Panel 4: CPTEC MERGE 10 km Real
    if merge_section.get("available") and merge_acc is not None:
        mlon2d, mlat2d = np.meshgrid(m_lons, m_lats)
        im3 = ax3.pcolormesh(mlon2d, mlat2d, np.ma.masked_less(merge_acc, 1.0), cmap=cmap_rain, norm=norm_rain, shading="auto")
        ax3.set_xlim(lon_min, lon_max)
        ax3.set_ylim(lat_min, lat_max)
        draw_alagoas_overlay(ax3)
        seeps_v = merge_section["seeps"]["one_minus_seeps"]
        ax3.set_title(
            f"CPTEC MERGE 10 km Real ({m_ok}/{m_tot}h)\n"
            f"Viés AL: {merge_section['alagoas_bias_mm']:+.1f} mm | 1-SEEPS: {seeps_v}"
        )
        fig.colorbar(im3, ax=ax3, label="mm", shrink=0.80)
    else:
        ax3.text(0.5, 0.5, f"CPTEC MERGE indisponível\n({m_ok}/{m_tot}h)", ha="center", va="center", transform=ax3.transAxes)
        ax3.set_title("CPTEC MERGE 10 km Real")
    ax3.set_xlabel("Longitude")
    ax3.set_ylabel("Latitude")

    # Panel 5: Multi-Scale FSS Curves (GLM + MERGE)
    g_x, g_y = [], []
    for k, v in fss_glm_all["scales"].items():
        if v["fss"] is not None:
            g_x.append(int(k.replace("km", "")))
            g_y.append(v["fss"])
    if g_x:
        ax4.plot(g_x, g_y, "o-", color="#0B4F6C", linewidth=2.2, label="GLM vs LPI ≥ 1.5")
        ax4.axhline(fss_glm_all["fss_uniform"], color="#0B4F6C", linestyle="--", alpha=0.55, label=f"FSS_unif GLM ({fss_glm_all['fss_uniform']:.2f})")
    if merge_section.get("available"):
        m_x, m_y = [], []
        for k, v in merge_section["fss_5mm"]["scales"].items():
            if v["fss"] is not None:
                m_x.append(int(k.replace("km", "")))
                m_y.append(v["fss"])
        if m_x:
            ax4.plot(m_x, m_y, "s-", color="#B45309", linewidth=2.2, label="MERGE vs WRF ≥ 5mm")
            ax4.axhline(merge_section["fss_5mm"]["fss_uniform"], color="#B45309", linestyle=":", alpha=0.55, label="FSS_unif MERGE")
    ax4.set_ylim(0.0, 1.05)
    ax4.set_xlabel("Escala da janela (km)")
    ax4.set_ylabel("Fractions Skill Score (FSS)")
    ax4.set_title("Curva FSS Multiescala (sem dupla penalidade)")
    ax4.grid(True, alpha=0.3)
    ax4.legend(loc="lower right", fontsize=7.5)

    # Panel 6: SBMO Diurnal PBL Cycle (WRF vs METAR) + Frontal Chain
    if sbmo_series:
        xs = list(range(len(sbmo_series)))
        labels = [r["utc"][11:16] for r in sbmo_series]
        ax5.plot(xs, [r["obs_t2"] for r in sbmo_series], "o-", color="#0F172A", linewidth=2, label="METAR SBMO T2")
        ax5.plot(xs, [r["wrf_t2"] for r in sbmo_series], "s--", color="#2563EB", linewidth=2, label="WRF Maceió T2")
        obs_td = [r["obs_td2"] for r in sbmo_series]
        if any(v is not None for v in obs_td):
            ax5.plot(xs, obs_td, ".:", color="#059669", linewidth=1.6, label="METAR SBMO Td2")
        step = max(1, len(xs) // 6)
        ax5.set_xticks(xs[::step])
        ax5.set_xticklabels(labels[::step], fontsize=8)
        b_all = sbmo_pbl["t2_all"]["bias"]
        b_ngt = sbmo_pbl["t2_night_21_05brt"]["bias"]
        ax5.set_title(f"Ciclo PBL SBMO (T2 viés: {b_all} °C | Noite: {b_ngt} °C)")
        ax5.set_ylabel("Temperatura (°C)")
        ax5.set_xlabel("Hora UTC")
        ax5.grid(True, alpha=0.3)
        ax5.legend(loc="best", fontsize=7.5)
    else:
        chain_txt = "\n".join(
            f"{st}: n={d.get('n_obs',0)}, ΔQNH={d.get('qnh_range_hpa',0)} hPa, Sul={d.get('south_wind_detected',False)}"
            for st, d in frontal_info["stations"].items()
        )
        ax5.text(0.08, 0.55, f"Cadeia Frontal METAR:\n{chain_txt}\n\n(Passe --summary-json p/ curva T2 SBMO)", fontsize=9, va="center", transform=ax5.transAxes)
        ax5.set_title("Cadeia Frontal SBSV → SBAR → SBMO")
        ax5.axis("off")

    fig.savefig(out_dir / "verify_wrf_vs_glm.png", dpi=135)
    plt.close(fig)
    print(
        f"[OK] Fase 1 concluída: GLM={fl_lat.size} (Dia={day_mask.sum()}, Noite={night_mask.sum()}), "
        f"MERGE={m_ok}/{m_tot}h, SBMO_match={sbmo_pbl['matched_hours']}h, Regime={reg_tag}"
    )


if __name__ == "__main__":
    main()