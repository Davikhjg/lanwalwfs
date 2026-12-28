#!/usr/bin/env python3
"""Download ECMWF IFS 0.25 deg Open Data via .index byte-range, unpack CCSDS->simple, and patch soil headers for WPS."""

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import struct
import subprocess
import sys
import time
import requests

BASE_URL = "https://data.ecmwf.int/forecasts"
KEEP_PL = {"t", "u", "v", "r", "gh"}
KEEP_SFC = {"2t", "2d", "10u", "10v", "sp", "msl", "skt", "lsm"}
KEEP_SOL = {"sot", "vsw"}
SOIL_MAP = {(0, 1): (0, 7), (1, 2): (7, 28), (2, 3): (28, 100), (3, 4): (100, 289)}


def stream_for_hh(hh: str) -> str:
    return "oper" if hh in ("00", "12") else "scda"


def build_urls(ymd: str, hh: str, fhr: int) -> tuple[str, str]:
    st = stream_for_hh(hh)
    prefix = f"{BASE_URL}/{ymd}/{hh}z/ifs/0p25/{st}/{ymd}{hh}0000-{fhr}h-{st}-fc"
    return f"{prefix}.index", f"{prefix}.grib2"


def resolve_latest_cycle(session: requests.Session, run_hours: int) -> str:
    now = datetime.now(timezone.utc)
    for delta_h in range(0, 60, 6):
        dt = (now - timedelta(hours=delta_h)).replace(minute=0, second=0, microsecond=0)
        hh_int = (dt.hour // 12) * 12
        dt = dt.replace(hour=hh_int)
        ymd, hh = dt.strftime("%Y%m%d"), f"{hh_int:02d}"
        idx_url, _ = build_urls(ymd, hh, run_hours)
        try:
            r = session.head(idx_url, timeout=15)
            if r.status_code == 200:
                return f"{ymd}_{hh}"
        except Exception:
            pass
    raise RuntimeError("No recent ECMWF IFS 0.25 Open Data 00Z/12Z cycle found.")


def wanted(entry: dict) -> bool:
    lt, p = entry.get("levtype"), entry.get("param")
    return (lt == "pl" and p in KEEP_PL) or (lt == "sfc" and p in KEEP_SFC) or (lt == "sol" and p in KEEP_SOL)


def patch_grib2_inplace(path: Path) -> int:
    data = bytearray(path.read_bytes())
    pos, total, n_patched = 0, len(data), 0
    while pos < total:
        if data[pos:pos + 4] != b"GRIB":
            raise ValueError(f"Invalid GRIB magic at byte {pos} in {path}")
        msg_len = struct.unpack(">Q", data[pos + 8:pos + 16])[0]
        disc = data[pos + 6]
        spos, end_pos = pos + 16, pos + msg_len
        while spos < end_pos - 4:
            if data[spos:spos + 4] == b"7777":
                break
            slen, snum = struct.unpack(">IB", data[spos:spos + 5])
            if snum == 4:
                cat, num = data[spos + 9], data[spos + 10]
                t1 = data[spos + 22]
                v1 = struct.unpack(">I", data[spos + 24:spos + 28])[0]
                t2 = data[spos + 28]
                v2 = struct.unpack(">I", data[spos + 30:spos + 34])[0]
                if t1 == 151 and t2 == 151 and (v1, v2) in SOIL_MAP:
                    d1, d2 = SOIL_MAP[(v1, v2)]
                    if (disc, cat, num) == (2, 3, 18):
                        data[pos + 6], data[spos + 9], data[spos + 10] = 0, 0, 0
                    elif (disc, cat, num) == (2, 0, 25):
                        data[pos + 6], data[spos + 9], data[spos + 10] = 2, 0, 192
                    data[spos + 22], data[spos + 23] = 106, 2
                    data[spos + 24:spos + 28] = struct.pack(">I", d1)
                    data[spos + 28], data[spos + 29] = 106, 2
                    data[spos + 30:spos + 34] = struct.pack(">I", d2)
                    n_patched += 1
                elif (disc, cat, num, t1) == (0, 0, 17, 1):
                    data[spos + 10] = 0
                    n_patched += 1
            spos += slen
        pos = end_pos
    path.write_bytes(data)
    return n_patched


def fetch_range(session: requests.Session, url: str, start: int, end: int) -> bytes:
    expected = end - start + 1
    for attempt in range(4):
        try:
            r = session.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=45)
            r.raise_for_status()
            if len(r.content) == expected:
                return r.content
        except Exception:
            if attempt == 3:
                raise
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Short read on {url} bytes={start}-{end}")


def download_fhour(session: requests.Session, ymd: str, hh: str, fhr: int, out_dir: Path) -> None:
    idx_url, grib_url = build_urls(ymd, hh, fhr)
    r = session.get(idx_url, timeout=30)
    r.raise_for_status()
    entries = [json.loads(ln) for ln in r.text.splitlines() if ln.strip().startswith("{")]
    selected = sorted([e for e in entries if wanted(e)], key=lambda e: e["_offset"])
    if len(selected) < 80:
        raise RuntimeError(f"Unexpected IFS message count ({len(selected)}) for f{fhr:03d}")

    ranges: list[list[int]] = []
    for e in selected:
        s, e_end = e["_offset"], e["_offset"] + e["_length"] - 1
        if ranges and s == ranges[-1][1] + 1:
            ranges[-1][1] = e_end
        else:
            ranges.append([s, e_end])

    raw_path = out_dir / f"raw_ifs_f{fhr:03d}.grib2"
    final_path = out_dir / f"ifs.{ymd}_{hh}.f{fhr:03d}.grib2"
    with raw_path.open("wb") as fh:
        for s, e_end in ranges:
            fh.write(fetch_range(session, grib_url, s, e_end))

    subprocess.run(
        ["grib_set", "-r", "-s", "packingType=grid_simple", str(raw_path), str(final_path)],
        check=True,
    )
    raw_path.unlink(missing_ok=True)
    n_patched = patch_grib2_inplace(final_path)
    print(f"[IFS] f{fhr:03d}: {len(selected)} msgs ({len(ranges)} ranges), patched={n_patched}, size={final_path.stat().st_size/1e6:.1f} MB", file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-date", required=True)
    ap.add_argument("--run-hours", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    init = resolve_latest_cycle(session, args.run_hours) if args.init_date.lower() == "latest" else args.init_date
    ymd, hh = init.split("_")
    for fhr in range(0, args.run_hours + 1, 3):
        download_fhour(session, ymd, hh, fhr, out_dir)
    print(init)


if __name__ == "__main__":
    main()
