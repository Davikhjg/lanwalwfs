#!/usr/bin/env python3
"""Download DWD ICON Global (13 km, v1 Open Data), regrid to NEB 0.125 deg via CDO, and prep GRIB2 for WPS ungrib."""
import argparse
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

BASES = [
    "https://opendata.dwd.de/weather/nwp/v1/m/icon",
    "https://s3.us-west-2.amazonaws.com/us-west-2.opendata.source.coop/bkr/icon/icon",
]
BASE = BASES[0]
GRID_XML_URL = "http://icon-downloads.mpimet.mpg.de/dwd_grids.xml"
UA = {"User-Agent": "Alagoas-WRF-ICON/1.0"}

PLEVS = [100000, 95000, 92500, 90000, 85000, 80000, 70000, 60000, 50000, 40000, 30000, 25000, 20000, 15000, 10000, 7000, 5000]
PVARS = ["T", "U", "V", "RELHUM", "FI"]
SFC_VARS = ["T_2M", "RELHUM_2M", "U_10M", "V_10M", "PS", "PMSL", "T_G"]
INV_VARS = ["FR_LAND", "HSURF"]

# Map 4 ICON soil depths to Noah 4 layers (top_cm, bot_cm, icon_lv1_m, thickness_mm_for_w_so)
SOIL_T = [
    ("0.02", 0, 10),
    ("0.18", 10, 40),
    ("0.54", 40, 100),
    ("1.62", 100, 200),
]
SOIL_W = [
    ("0.01", 0, 10, 20.0),
    ("0.09", 10, 40, 180.0),
    ("0.27", 40, 100, 540.0),
    ("0.81", 100, 200, 1620.0),
]

TARGET_GRID_TXT = """gridtype = lonlat
xsize    = 145
ysize    = 129
xfirst   = -45.0
xinc     = 0.125
yfirst   = -17.0
yinc     = 0.125
"""


def _http_get(url: str, dest: Path, retries: int = 6) -> None:
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=45) as r:
                data = r.read()
            if len(data) < 64:
                raise RuntimeError(f"Short read ({len(data)} bytes) for {url}")
            dest.write_bytes(data)
            return
        except Exception as e:
            last_err = e
            time.sleep(2 * attempt)
    raise RuntimeError(f"Failed downloading {url}: {last_err}")


def _url_exists(url: str) -> bool:
    try:
        req = urllib.request.Request(url, headers=UA, method="HEAD")
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status == 200
    except Exception:
        return False


def _run_token(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H%%3A00")


def _cycle_available(base_url: str, dt: datetime, run_hours: int) -> bool:
    rtok = _run_token(dt)
    p_sfc = f"{base_url}/p/T_2M/r/{rtok}/s/PT{run_hours:03d}H00M.grib2"
    p_pl  = f"{base_url}/p/T/lvt1/100/lv1/50000/r/{rtok}/s/PT{run_hours:03d}H00M.grib2"
    return _url_exists(p_sfc) and _url_exists(p_pl)


def resolve_cycle(init_arg: str, run_hours: int) -> tuple[datetime, str]:
    if init_arg.lower() != "latest":
        dt = datetime.strptime(init_arg, "%Y%m%d_%H").replace(tzinfo=timezone.utc)
        for base_url in BASES:
            if _cycle_available(base_url, dt, run_hours):
                return dt, base_url
        raise RuntimeError(f"ICON cycle {init_arg} (f{run_hours:03d}) not found on DWD or Source Coop archive.")
    now = datetime.now(timezone.utc)
    base_h = (now.hour // 12) * 12
    cand = now.replace(hour=base_h, minute=0, second=0, microsecond=0)
    for _ in range(4):
        for base_url in BASES:
            if _cycle_available(base_url, cand, run_hours):
                return cand, base_url
        cand -= timedelta(hours=12)
    raise RuntimeError("No complete ICON 00Z/12Z cycle found on opendata.dwd.de or Source Coop archive.")


def _find_grid_url() -> str:
    import re
    req = urllib.request.Request(GRID_XML_URL, headers=UA)
    xml_txt = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", errors="ignore")
    m = re.search(r'(https?://[^"<\s]*icon_grid_0026_R03B07_G\.nc(?:\.bz2)?)', xml_txt)
    if m:
        return m.group(1).replace("https://icon-downloads.mpimet.mpg.de", "http://icon-downloads.mpimet.mpg.de")
    return "http://icon-downloads.mpimet.mpg.de/grids/public/edzw/icon_grid_0026_R03B07_G.nc"


def ensure_weights(cache_dir: Path, sample_url: str) -> tuple[Path, Path, Path]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    target_txt = cache_dir / "target_neb.txt"
    target_txt.write_text(TARGET_GRID_TXT, encoding="utf-8")
    grid_nc = cache_dir / "icon_grid_0026_R03B07_G.nc"
    weights_con = cache_dir / "weights_neb_r3b07_con.nc"
    weights_nn = cache_dir / "weights_neb_r3b07_nn.nc"

    if not weights_con.exists() or weights_con.stat().st_size < 10000 or not weights_nn.exists():
        if not grid_nc.exists() or grid_nc.stat().st_size < 1000000:
            gurl = _find_grid_url()
            print(f"[ICON] Downloading R3B07 grid: {gurl}", file=sys.stderr)
            if gurl.endswith(".bz2"):
                bz2_path = cache_dir / "icon_grid_0026_R03B07_G.nc.bz2"
                _http_get(gurl, bz2_path)
                subprocess.run(["bunzip2", "-f", str(bz2_path)], check=True)
            else:
                _http_get(gurl, grid_nc)
        sample_f = cache_dir / "sample_t2m.grib2"
        _http_get(sample_url, sample_f)
        print(f"[ICON] Generating NEB 0.125 deg CDO weights (gencon + gennn)...", file=sys.stderr)
        subprocess.run(["cdo", "-s", f"gencon,{target_txt}", f"-setgrid,{grid_nc}", str(sample_f), str(weights_con)], check=True)
        subprocess.run(["cdo", "-s", f"gennn,{target_txt}",  f"-setgrid,{grid_nc}", str(sample_f), str(weights_nn)], check=True)
        sample_f.unlink(missing_ok=True)
    return target_txt, grid_nc, (weights_con, weights_nn)

def _process_one(task: tuple, target_txt: Path, grid_nc: Path, weights_pair: tuple, tmp_dir: Path) -> Path:
    idx, url, kind, meta = task
    weights_con, weights_nn = weights_pair
    weights_nc = weights_nn if kind in ("inv", "fr_land") else weights_con
    raw_f = tmp_dir / f"raw_{idx:04d}.grib2"
    rem_f = tmp_dir / f"rem_{idx:04d}.grib2"
    out_f = tmp_dir / f"out_{idx:04d}.grib2"
    _http_get(url, raw_f)

    if kind == "w_so":
        top_cm, bot_cm, thick_mm = meta
        expr = f"-setrtoc,-1e9,0.03,0.03 -setrtoc,0.48,1e9,0.48 -divc,{thick_mm}"
        cmd = [
            "cdo", "-s", "-f", "grb2",
            *expr.split(),
            f"-remap,{target_txt},{weights_nc}",
            f"-setgrid,{grid_nc}",
            str(raw_f), str(rem_f),
        ]
        subprocess.run(cmd, check=True, stderr=subprocess.DEVNULL)
        subprocess.run([
            "grib_set", "-r", "-s",
            f"packingType=grid_simple,discipline=2,parameterCategory=3,parameterNumber=20,"
            f"typeOfFirstFixedSurface=106,scaleFactorOfFirstFixedSurface=2,scaledValueOfFirstFixedSurface={top_cm},"
            f"typeOfSecondFixedSurface=106,scaleFactorOfSecondFixedSurface=2,scaledValueOfSecondFixedSurface={bot_cm}",
            str(rem_f), str(out_f),
        ], check=True)
    elif kind == "t_so":
        top_cm, bot_cm = meta
        subprocess.run([
            "cdo", "-s", "-f", "grb2",
            f"-remap,{target_txt},{weights_nc}",
            f"-setgrid,{grid_nc}",
            str(raw_f), str(rem_f),
        ], check=True, stderr=subprocess.DEVNULL)
        subprocess.run([
            "grib_set", "-r", "-s",
            f"packingType=grid_simple,discipline=2,parameterCategory=3,parameterNumber=18,"
            f"typeOfFirstFixedSurface=106,scaleFactorOfFirstFixedSurface=2,scaledValueOfFirstFixedSurface={top_cm},"
            f"typeOfSecondFixedSurface=106,scaleFactorOfSecondFixedSurface=2,scaledValueOfSecondFixedSurface={bot_cm}",
            str(rem_f), str(out_f),
        ], check=True)
    elif kind == "fi":
        subprocess.run([
            "cdo", "-s", "-f", "grb2",
            "-divc,9.80665",
            f"-remap,{target_txt},{weights_nc}",
            f"-setgrid,{grid_nc}",
            str(raw_f), str(rem_f),
        ], check=True, stderr=subprocess.DEVNULL)
        subprocess.run([
            "grib_set", "-r", "-s",
            "packingType=grid_simple,discipline=0,parameterCategory=3,parameterNumber=5",
            str(rem_f), str(out_f),
        ], check=True)
    else:
        cdo_ops = ["-gec,0.5"] if kind == "fr_land" else []
        subprocess.run([
            "cdo", "-s", "-f", "grb2",
            *cdo_ops,
            f"-remap,{target_txt},{weights_nc}",
            f"-setgrid,{grid_nc}",
            str(raw_f), str(rem_f),
        ], check=True, stderr=subprocess.DEVNULL)
        set_args = "packingType=grid_simple"
        if kind in ("inv", "fr_land"):
            step_h = meta
            set_args += f",stepUnits=1,forecastTime={step_h}"
        subprocess.run(["grib_set", "-r", "-s", set_args, str(rem_f), str(out_f)], check=True)

    raw_f.unlink(missing_ok=True)
    rem_f.unlink(missing_ok=True)
    return out_f


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-date", default="latest")
    ap.add_argument("--run-hours", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cache-dir", default="work/icon_cache")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dt0, base = resolve_cycle(args.init_date, args.run_hours)
    init_str = dt0.strftime("%Y%m%d_%H")
    rtok = _run_token(dt0)
    print(f"[ICON] Resolved cycle {init_str} UTC from {base}", file=sys.stderr)

    sample_url = f"{base}/p/T_2M/r/{rtok}/s/PT000H00M.grib2"
    target_txt, grid_nc, weights_nc = ensure_weights(Path(args.cache_dir), sample_url)

    steps = list(range(0, args.run_hours + 1, 3))
    for fhr in steps:
        t0_step = time.time()
        tasks = []
        idx = 0
        st = f"PT{fhr:03d}H00M.grib2"
        for pv in PVARS:
            for lev in PLEVS:
                tasks.append((idx, f"{base}/p/{pv}/lvt1/100/lv1/{lev}/r/{rtok}/s/{st}", "fi" if pv == "FI" else "std", None))
                idx += 1
        for sv in SFC_VARS:
            tasks.append((idx, f"{base}/p/{sv}/r/{rtok}/s/{st}", "std", None))
            idx += 1
        for iv in INV_VARS:
            tasks.append((idx, f"{base}/p/{iv}/r/{rtok}/s/PT000H00M.grib2", "fr_land" if iv == "FR_LAND" else "inv", fhr))
            idx += 1
        for lv_m, tc, bc in SOIL_T:
            tasks.append((idx, f"{base}/p/T_SO/lvt1/106/lv1/{lv_m}/r/{rtok}/s/{st}", "t_so", (tc, bc)))
            idx += 1
        for lv_m, tc, bc, thick in SOIL_W:
            tasks.append((idx, f"{base}/p/W_SO/lvt1/106/lv1/{lv_m}/r/{rtok}/s/{st}", "w_so", (tc, bc, thick)))
            idx += 1

        step_file = out_dir / f"icon.f{fhr:03d}.grib2"
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            done_files = []
            with ThreadPoolExecutor(max_workers=4) as pool:
                futs = [pool.submit(_process_one, t, target_txt, grid_nc, weights_nc, td_path) for t in tasks]
                for fut in as_completed(futs):
                    done_files.append(fut.result())
            done_files.sort()
            with step_file.open("wb") as fout:
                for df in done_files:
                    fout.write(df.read_bytes())
        print(f"[ICON] f{fhr:03d}: {len(tasks)} fields -> {step_file.stat().st_size/1e6:.1f} MB in {time.time()-t0_step:.1f}s", file=sys.stderr)

    print(init_str)


if __name__ == "__main__":
    main()
