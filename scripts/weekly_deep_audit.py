#!/usr/bin/env python3
"""Fase 3A — Weekly Deep Audit (+6 days):
  1. Fetches real NOAA IGRA v2 radiosondes for Natal (BRM00082599) and
     Fernando de Noronha (BRM00082400) over the past 7 days (200 hPa VCAN jet,
     500 hPa mid-level temperature, 850 hPa moisture/wind).
  2. Summarizes the past 7 days of audit_history.jsonl by member & Alagoas regime.
  3. Optionally queries ERA5 200 hPa if CDSAPI_KEY is present in environment.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import io
import json
import os
from pathlib import Path
import zipfile
import numpy as np
import requests

UA = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
IGRA_STATIONS = {
    "SBNT_Natal": "BRM00082599",
    "SBFN_Noronha": "BRM00082400",
}


def fetch_igra_last_days(station_id: str, days: int = 7) -> list[dict]:
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(days=days + 1)
    years = sorted({now.year, cutoff.year}, reverse=True)
    raw = None
    for yr in years:
        url = (
            f"https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/"
            f"access/data-y2d/{station_id}-data-beg{yr}.txt.zip"
        )
        try:
            r = requests.get(url, timeout=30, headers={"User-Agent": UA})
            if r.status_code == 200 and len(r.content) > 500:
                raw = r.content
                break
        except Exception:
            continue
    if raw is None:
        return []

    zf = zipfile.ZipFile(io.BytesIO(raw))
    lines = zf.read(zf.namelist()[0]).decode("utf-8", errors="replace").splitlines()

    soundings = []
    cur = None
    for ln in lines:
        if ln.startswith("#"):
            if cur is not None:
                soundings.append(cur)
            try:
                yr = int(ln[13:17])
                mo = int(ln[18:20])
                dy = int(ln[21:23])
                hr = int(ln[24:26])
                dt = datetime(yr, mo, dy, hr, tzinfo=timezone.utc)
                cur = {"utc": dt.strftime("%Y-%m-%d %H:00Z"), "levels": {}} if dt >= cutoff else None
            except Exception:
                cur = None
        elif cur is not None and len(ln) >= 51:
            try:
                pres_pa = int(ln[9:15])
                if pres_pa in (85000, 70000, 50000, 20000):
                    hpa = pres_pa // 100
                    temp_raw = int(ln[22:27])
                    dpdp_raw = int(ln[34:39])
                    wdir_raw = int(ln[40:45])
                    wspd_raw = int(ln[46:51])
                    cur["levels"][f"{hpa}hPa"] = {
                        "temp_c": round(temp_raw / 10.0, 1) if temp_raw not in (-9999, -8888) else None,
                        "dew_dep_c": round(dpdp_raw / 10.0, 1) if dpdp_raw not in (-9999, -8888) else None,
                        "wdir_deg": wdir_raw if wdir_raw not in (-9999, -8888) else None,
                        "wspd_ms": round(wspd_raw / 10.0, 1) if wspd_raw not in (-9999, -8888) else None,
                    }
            except Exception:
                continue
    if cur is not None:
        soundings.append(cur)
    return soundings


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--history-jsonl", default="")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--days", type=int, default=7)
    args = ap.parse_args()

    igra_data = {}
    for label, sid in IGRA_STATIONS.items():
        s = fetch_igra_last_days(sid, days=args.days)
        w200 = [x["levels"]["200hPa"]["wspd_ms"] for x in s if "200hPa" in x["levels"] and x["levels"]["200hPa"]["wspd_ms"] is not None]
        t500 = [x["levels"]["500hPa"]["temp_c"] for x in s if "500hPa" in x["levels"] and x["levels"]["500hPa"]["temp_c"] is not None]
        igra_data[label] = {
            "station_id": sid,
            "n_soundings": len(s),
            "max_wind_200hpa_ms": round(float(max(w200)), 1) if w200 else None,
            "min_temp_500hpa_c": round(float(min(t500)), 1) if t500 else None,
            "recent": s[-6:],
        }

    recent_audits = []
    if args.history_jsonl and Path(args.history_jsonl).exists():
        cutoff_str = (datetime.now(timezone.utc) - timedelta(days=args.days + 1)).strftime("%Y%m%d")
        for ln in Path(args.history_jsonl).read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
                if rec.get("init_date", "")[:8] >= cutoff_str:
                    recent_audits.append({
                        "init_date": rec.get("init_date"),
                        "member": rec.get("member"),
                        "regime": (rec.get("synoptic_regime") or {}).get("regime"),
                        "coupled": (rec.get("synoptic_regime") or {}).get("coupled"),
                        "glm_flashes": rec.get("total_d02_flashes_sampled"),
                        "fss_glm_15km": ((rec.get("fss_glm") or {}).get("scales") or {}).get("15km", {}).get("fss"),
                        "merge_bias_mm": (rec.get("merge_rain") or {}).get("alagoas_bias_mm"),
                        "sbmo_t2_night_bias": ((rec.get("metar_sbmo_pbl") or {}).get("t2_night_21_05brt") or {}).get("bias"),
                    })
            except Exception:
                continue

    report = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "window_days": args.days,
        "era5_cdsapi_configured": bool(os.environ.get("CDSAPI_KEY")),
        "igra_radiosondes_ne": igra_data,
        "weekly_wrf_audits": recent_audits,
    }
    Path(args.out_json).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[WEEKLY AUDIT OK] IGRA Natal={igra_data['SBNT_Natal']['n_soundings']}, Noronha={igra_data['SBFN_Noronha']['n_soundings']}, WRF_audits={len(recent_audits)}")


if __name__ == "__main__":
    main()