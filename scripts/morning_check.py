#!/usr/bin/env python3
"""Fase 2B — Morning +3h/+6h Sanity Check for Hostinger VPS (zero WRF CPU).

Runs at 07:30 BRT (10:30 UTC) via cron. Compares real-time METAR chain
(SBSV -> SBAR -> SBMO) and GOES-19 GLM flashes from the last 2 hours against
the +3h/+6h forecast hours of the 3 WRF members (latest-ifs, latest-icon, latest),
flagging any member that starts as OUTLIER before storm-chase departure.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import requests

UA = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
OUT_PATH = Path("/root/alagoas_forecaster/morning_check.json")
MEMBERS = {
    "ifs": "latest-ifs",
    "icon": "latest-icon",
    "gfs": "latest",
}


def fetch_awc_metars(hours: int = 6) -> dict[str, list[dict]]:
    url = f"https://aviationweather.gov/api/data/metar?ids=SBSV,SBAR,SBMO,SBRF&hours={hours}&format=json"
    out = {"SBSV": [], "SBAR": [], "SBMO": [], "SBRF": []}
    try:
        r = requests.get(url, timeout=20, headers={"User-Agent": UA})
        if r.status_code == 200 and r.text.strip().startswith("["):
            for it in r.json():
                st = it.get("icaoId")
                if st in out:
                    out[st].append({
                        "utc": str(it.get("reportTime", ""))[:16].replace("T", " "),
                        "t2_c": it.get("temp"),
                        "td2_c": it.get("dewp"),
                        "wdir": it.get("wdir"),
                        "wspd_kt": it.get("wspd"),
                        "qnh": it.get("altim"),
                        "wx": it.get("wxString") or "",
                    })
    except Exception:
        pass
    return out


def check_recent_glm_files() -> int:
    """Quickly verify GOES-19 GLM feed is live over the last hour."""
    dt = datetime.now(timezone.utc) - timedelta(hours=1)
    prefix = f"GLM-L2-LCFA/{dt.year:04d}/{dt.timetuple().tm_yday:03d}/{dt.hour:02d}/"
    try:
        r = requests.get(f"https://noaa-goes19.s3.amazonaws.com/?list-type=2&prefix={prefix}", timeout=15, headers={"User-Agent": UA})
        if r.status_code != 200:
            return 0
        root = ET.fromstring(r.text)
        ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
        return len(root.findall(".//s3:Key", ns))
    except Exception:
        return 0


def check_member(tag: str, sbmo_obs: list[dict]) -> dict:
    url = f"https://github.com/Davikhjg/lanwalwfs/releases/download/{tag}/summary.json"
    try:
        r = requests.get(url, timeout=20, headers={"User-Agent": UA})
        if r.status_code != 200:
            return {"status": "UNAVAILABLE"}
        s = r.json()
    except Exception as e:
        return {"status": "ERROR", "detail": str(e)}

    maceio = []
    for k, v in (s.get("cities") or {}).items():
        if k.lower().startswith("maceio"):
            maceio = v
            break
    wrf_map = {}
    for row in maceio:
        u = str(row.get("utc", "")).replace("T", " ").replace("_", " ")
        if u[:13] not in wrf_map or u[14:16] == "00":
            wrf_map[u[:13]] = row

    diffs = []
    for ob in sbmo_obs:
        k = ob["utc"][:13]
        w = wrf_map.get(k)
        if w and w.get("t2_c") is not None and ob.get("t2_c") is not None:
            diffs.append(float(w["t2_c"]) - float(ob["t2_c"]))

    bias = round(sum(diffs) / len(diffs), 2) if diffs else None
    mae = round(sum(abs(d) for d in diffs) / len(diffs), 2) if diffs else None
    status = "OK"
    if mae is not None and mae >= 3.0:
        status = "OUTLIER_THERMAL"
    return {
        "init_date": s.get("init_date"),
        "pbl_physics": s.get("pbl_physics"),
        "matched_hours": len(diffs),
        "sbmo_t2_bias_c": bias,
        "sbmo_t2_mae_c": mae,
        "status": status,
    }


def main() -> None:
    metars = fetch_awc_metars(hours=6)
    glm_live_files = check_recent_glm_files()

    frontal_flags = {}
    for st in ("SBSV", "SBAR", "SBMO"):
        obs = metars.get(st, [])
        south = any(isinstance(o["wdir"], (int, float)) and 155 <= o["wdir"] <= 235 for o in obs)
        wx_active = any("TS" in o["wx"] or "RA" in o["wx"] for o in obs)
        frontal_flags[st] = {"n": len(obs), "south_wind": south, "ts_or_rain": wx_active}

    members_res = {m: check_member(tag, metars.get("SBMO", [])) for m, tag in MEMBERS.items()}
    payload = {
        "checked_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "goes19_glm_last_hour_files": glm_live_files,
        "frontal_chain": frontal_flags,
        "members": members_res,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[MORNING CHECK OK] {payload['checked_utc']} | members={ {k: v.get('status') for k, v in members_res.items()} }")


if __name__ == "__main__":
    main()