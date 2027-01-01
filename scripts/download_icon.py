#!/usr/bin/env python3
"""Download DWD ICON Global (13 km, v1 Open Data), regrid to NEB 0.125 deg via CDO, and prep GRIB2 for WPS ungrib."""
import argparse
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Source Coop (AWS us-west-2) first: faster from GitHub Actions runners and avoids opendata.dwd.de 503s.
BASES = [
    "https://s3.us-west-2.amazonaws.com/us-west-2.opendata.source.coop/bkr/icon/icon",
    "https://opendata.dwd.de/weather/nwp/v1/m/icon",
]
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


def _http_get(url_or_rel: str, dest: Path, primary_base: str | None = None, retries: int = 3) -> None:
    if url_or_rel.startswith("http://") or url_or_rel.startswith("https://"):
        urls = [url_or_rel]
    else:
        ordered = [primary_base] + [b for b in BASES if b != primary_base] if primary_base else list(BASES)
        urls = [f"{b}{url_or_rel}" for b in ordered]

    last_err = None
    for url in urls:
        for attempt in range(1, retries + 1):
            try:
                req = urllib.request.Request(url, headers=UA)
                with urllib.request.urlopen(req, timeout=25) as r:
                    data = r.read()
                if len(data) < 64:
                    raise RuntimeError(f"Short read ({len(data)} bytes) for {url}")
                dest.write_bytes(data)
                return
            except Exception as e:
                last_err = e
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"Failed downloading {url_or_rel} across mirrors: {last_err}")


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
    p_pl = f"{base_url}/p/T/lvt1/100/lv1/50000/r/{rtok}/s/PT{run_hours:03d}H00M.grib2"
    return _url_exists(p_sfc) and _url_exists(p_pl)


def resolve_cycle(init_arg: str, run_hours: int) -> tuple[datetime, str]:
    if init_arg.lower() != "latest":
        dt = datetime.strptime(init_arg, "%Y%m%d_%H").replace(tzinfo=timezone.utc)
        for base_url in BASES:
            if _cycle_available(base_url, dt, run_hours):
                return dt, base_url
        raise RuntimeError(f"ICON cycle {init_arg} (f{run_hours:03d}) not found on Source Coop or DWD.")
    now = datetime.now(timezone.utc)
    base_h = (now.hour // 12) * 12
    cand = now.replace(hour=base_h, minute=0, second=0, microsecond=0)
    for _ in range(4):
        for base_url in BASES:
            if _cycle_available(base_url, cand, run_hours):
                return cand, base_url
        cand -= timedelta(hours=12)
    raise RuntimeError("No complete ICON 00Z/12Z cycle found on Source Coop or opendata.dwd.de.")


def _find_grid_url() -> str:
    import re
    req = urllib.request.Request(GRID_XML_URL, headers=UA)
    xml_txt = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", errors="ignore")
    m = re.search(r'(https?://[^"<\s]*icon_grid_0026_R03B07_G\.nc(?:\.bz2)?)', xml_txt)
    if m:
        return m.group(1).replace("https://icon-downloads.mpimet.mpg.de", "http://icon-downloads.mpimet.mpg.de")
    return "http://icon-downloads.mpimet.mpg.de/grids/public/edzw/icon_grid_0026_R03B07_G.nc"


def ensure_weights(cache_dir: Path, sample_rel: str, primary_base: str) -> tuple[Path, Path, tuple[Path, Path]]:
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
        _http_get(sample_rel, sample_f, primary_base=primary_base)
        print("[ICON] Generating NEB 0.125 deg CDO weights (gencon + gennn)...", file=sys.stderr)
        subprocess.run(["cdo", "-s", f"gencon,{target_txt}", f"-setgrid,{grid_nc}", str(sample_f), str(weights_con)], check=True)
        subprocess.run(["cdo", "-s", f"gennn,{target_txt}", f"-setgrid,{grid_nc}", str(sample_f), str(weights_nn)], check=True)
        sample_f.unlink(missing_ok=True)
    return target_txt, grid_nc, (weights_con, weights_nn)


def _cdo_and_pack(raw_f: Path, kind: str, meta, target_txt: Path, grid_nc: Path, weights_pair: tuple[Path, Path], out_f: Path) -> Path:
    weights_con, weights_nn = weights_pair
    weights_nc = weights_nn if kind in ("inv", "fr_land") else weights_con
    rem_f = out_f.with_suffix(".rem.grib2")

    if kind == "w_so":
        top_cm, bot_cm, thick_mm = meta
        expr = f"-setrtoc,-1e9,0.03,0.03 -setrtoc,0.48,1e9,0.48 -divc,{thick_mm}"
        subprocess.run([
            "cdo", "-s", "-f", "grb2",
            *expr.split(),
            f"-remap,{target_txt},{weights_nc}",
            f"-setgrid,{grid_nc}",
            str(raw_f), str(rem_f),
        ], check=True, stderr=subprocess.DEVNULL)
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
        subprocess.run(["grib_set", "-r", "-s", "packingType=grid_simple", str(rem_f), str(out_f)], check=True)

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

    sample_rel = f"/p/T_2M/r/{rtok}/s/PT000H00M.grib2"
    target_txt, grid_nc, weights_nc = ensure_weights(Path(args.cache_dir), sample_rel, base)

    # Download and regrid invariant fields (FR_LAND, HSURF) ONCE for the entire run
    inv_dir = Path(tempfile.mkdtemp(prefix="icon_inv_"))
    inv_base_files: list[Path] = []
    try:
        for iv in INV_VARS:
            raw_inv = inv_dir / f"raw_{iv}.grib2"
            out_inv = inv_dir / f"base_{iv}.grib2"
            _http_get(f"/p/{iv}/r/{rtok}/s/PT000H00M.grib2", raw_inv, primary_base=base)
            _cdo_and_pack(raw_inv, "fr_land" if iv == "FR_LAND" else "inv", None, target_txt, grid_nc, weights_nc, out_inv)
            inv_base_files.append(out_inv)

        steps = list(range(0, args.run_hours + 1, 3))
        for fhr in steps:
            t0_step = time.time()
            st = f"PT{fhr:03d}H00M.grib2"
            step_file = out_dir / f"icon.f{fhr:03d}.grib2"

            with tempfile.TemporaryDirectory() as td:
                td_path = Path(td)

                # 1) Build download list (100 fields; invariants already cached)
                dl_jobs: list[tuple[str, Path]] = []
                pl_groups: dict[str, list[Path]] = {pv: [] for pv in PVARS}
                for pv in PVARS:
                    for lev in PLEVS:
                        p = td_path / f"pl_{pv}_{lev}.grib2"
                        pl_groups[pv].append(p)
                        dl_jobs.append((f"/p/{pv}/lvt1/100/lv1/{lev}/r/{rtok}/s/{st}", p))

                single_jobs: list[tuple[str, Path, str, object]] = []
                for sv in SFC_VARS:
                    p = td_path / f"sfc_{sv}.grib2"
                    dl_jobs.append((f"/p/{sv}/r/{rtok}/s/{st}", p))
                    single_jobs.append((f"sfc_{sv}", p, "std", None))
                for lv_m, tc, bc in SOIL_T:
                    p = td_path / f"tso_{tc}_{bc}.grib2"
                    dl_jobs.append((f"/p/T_SO/lvt1/106/lv1/{lv_m}/r/{rtok}/s/{st}", p))
                    single_jobs.append((f"tso_{tc}_{bc}", p, "t_so", (tc, bc)))
                for lv_m, tc, bc, thick in SOIL_W:
                    p = td_path / f"wso_{tc}_{bc}.grib2"
                    dl_jobs.append((f"/p/W_SO/lvt1/106/lv1/{lv_m}/r/{rtok}/s/{st}", p))
                    single_jobs.append((f"wso_{tc}_{bc}", p, "w_so", (tc, bc, thick)))

                # Parallel HTTP downloads (12 workers) with per-file mirror fallback
                with ThreadPoolExecutor(max_workers=12) as dl_pool:
                    futs = [dl_pool.submit(_http_get, rel, dest, base) for rel, dest in dl_jobs]
                    for fut in as_completed(futs):
                        fut.result()

                # 2) Concatenate 17 pressure levels per variable -> 5 CDO jobs instead of 85
                cdo_jobs: list[tuple[int, Path, str, object, Path]] = []
                job_idx = 0
                for pv in PVARS:
                    cat_f = td_path / f"cat_{pv}.grib2"
                    with cat_f.open("wb") as fout:
                        for lev_f in pl_groups[pv]:
                            fout.write(lev_f.read_bytes())
                            lev_f.unlink(missing_ok=True)
                    out_f = td_path / f"out_{job_idx:03d}_{pv}.grib2"
                    cdo_jobs.append((job_idx, cat_f, "fi" if pv == "FI" else "std", None, out_f))
                    job_idx += 1

                for tag, raw_f, kind, meta in single_jobs:
                    out_f = td_path / f"out_{job_idx:03d}_{tag}.grib2"
                    cdo_jobs.append((job_idx, raw_f, kind, meta, out_f))
                    job_idx += 1

                # Parallel CDO remap (4 workers = 4 vCPUs, 20 CDO calls per step)
                done_files: list[Path] = []
                with ThreadPoolExecutor(max_workers=4) as cdo_pool:
                    futs = [
                        cdo_pool.submit(_cdo_and_pack, raw_f, kind, meta, target_txt, grid_nc, weights_nc, out_f)
                        for _, raw_f, kind, meta, out_f in cdo_jobs
                    ]
                    for fut in as_completed(futs):
                        done_files.append(fut.result())

                # Stamp forecastTime on pre-regridded invariants for this step
                for k, base_inv in enumerate(inv_base_files):
                    inv_step_f = td_path / f"out_99{k}_inv.grib2"
                    subprocess.run(
                        ["grib_set", "-r", "-s", f"stepUnits=1,forecastTime={fhr}", str(base_inv), str(inv_step_f)],
                        check=True,
                    )
                    done_files.append(inv_step_f)

                done_files.sort()
                with step_file.open("wb") as fout:
                    for df in done_files:
                        fout.write(df.read_bytes())

            print(f"[ICON] f{fhr:03d}: {len(dl_jobs) + len(inv_base_files)} fields -> {step_file.stat().st_size/1e6:.1f} MB in {time.time()-t0_step:.1f}s", file=sys.stderr)
    finally:
        shutil.rmtree(inv_dir, ignore_errors=True)

    print(init_str)


if __name__ == "__main__":
    main()
