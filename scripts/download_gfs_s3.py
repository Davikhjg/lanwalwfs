#!/usr/bin/env python3
"""Download mandatory GFS 0.25 deg GRIB2 messages from NOAA AWS S3 via .idx byte-range (works for live & 2021+ hindcasts)."""

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
import re
import sys
import requests

BUCKET = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"

KEEP_PATTERNS = [
    re.compile(r":(TMP|UGRD|VGRD|RH|HGT):\d+(\.\d+)? mb:"),
    re.compile(r":(TMP|RH):2 m above ground:"),
    re.compile(r":(UGRD|VGRD):10 m above ground:"),
    re.compile(r":(PRES|TMP|HGT|ICEC|LAND|LANDN|WEASD):surface:"),
    re.compile(r":(MSLET|PRMSL):mean sea level:"),
    re.compile(r":(SOILW|TSOIL):(0-0\.1|0\.1-0\.4|0\.4-1|1-2) m below ground:"),
]


def resolve_latest_cycle(session: requests.Session, run_hours: int) -> str:
    now = datetime.now(timezone.utc)
    base_h = (now.hour // 12) * 12
    cand = now.replace(hour=base_h, minute=0, second=0, microsecond=0)
    for _ in range(6):
        ymd, hh = cand.strftime("%Y%m%d"), cand.strftime("%H")
        idx_url = f"{BUCKET}/gfs.{ymd}/{hh}/atmos/gfs.t{hh}z.pgrb2.0p25.f{run_hours:03d}.idx"
        r = session.head(idx_url, timeout=15)
        if r.status_code == 200:
            return f"{ymd}_{hh}"
        cand -= timedelta(hours=12)
    raise RuntimeError(f"Could not locate an available 00Z/12Z GFS run (f{run_hours:03d}) on AWS S3.")


def match_line(line: str) -> bool:
    return any(p.search(line) for p in KEEP_PATTERNS)


def download_fhour(session: requests.Session, ymd: str, hh: str, fhr: int, out_path: Path) -> None:
    base = f"{BUCKET}/gfs.{ymd}/{hh}/atmos/gfs.t{hh}z.pgrb2.0p25.f{fhr:03d}"
    idx_resp = session.get(f"{base}.idx", timeout=30)
    idx_resp.raise_for_status()
    lines = [ln for ln in idx_resp.text.strip().splitlines() if ln.strip()]

    offsets = [int(ln.split(":")[1]) for ln in lines]
    ranges = []
    for i, ln in enumerate(lines):
        if match_line(ln):
            start = offsets[i]
            end = (offsets[i + 1] - 1) if (i + 1) < len(offsets) else ""
            if ranges and ranges[-1][1] != "" and start == ranges[-1][1] + 1:
                ranges[-1] = (ranges[-1][0], end)
            else:
                ranges.append((start, end))

    if not ranges:
        raise RuntimeError(f"No GRIB2 messages matched for {base}")

    with out_path.open("wb") as fh:
        for start, end in ranges:
            hdr = {"Range": f"bytes={start}-{end}"}
            r = session.get(base, headers=hdr, timeout=60)
            r.raise_for_status()
            fh.write(r.content)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-date", required=True, help="YYYYMMDD_HH or 'latest'")
    ap.add_argument("--run-hours", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    session = requests.Session()
    init_date = resolve_latest_cycle(session, args.run_hours) if args.init_date == "latest" else args.init_date
    ymd, hh = init_date.split("_")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for fhr in range(0, args.run_hours + 1, 3):
        out_file = out_dir / f"gfs.{ymd}{hh}.f{fhr:03d}.grib2"
        print(f"[GFS S3] Downloading f{fhr:03d} -> {out_file.name}", file=sys.stderr)
        download_fhour(session, ymd, hh, fhr, out_file)

    print(init_date)


if __name__ == "__main__":
    main()
