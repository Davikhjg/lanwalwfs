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
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE_URLS = [
    "https://data.ecmwf.int/forecasts",
    "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com",
]
BASE_URL = BASE_URLS[0]
KEEP_PL = {"t", "u", "v", "r", "gh"}
KEEP_SFC = {"2t", "2d", "10u", "10v", "sp", "msl", "skt", "lsm"}
KEEP_SOL = {"sot", "vsw"}
SOIL_MAP = {(0, 1): (0, 7), (1, 2): (7, 28), (2, 3): (28, 100), (3, 4): (100, 289)}


def stream_for_hh(hh: str) -> str:
    return "oper" if hh in ("00", "12") else "scda"


RES_CANDIDATES = ("ifs/0p1", "ifs/0p25", "0p25", "0p4-beta")


def build_url_pairs(ymd: str, hh: str, fhr: int, res: str = "ifs/0p1", base_url: str = BASE_URL) -> list[tuple[str, str]]:
    st = stream_for_hh(hh)
    sub = res if "/" in res or res in ("0p25", "0p4-beta") else f"ifs/{res}"
    prefix = f"{base_url}/{ymd}/{hh}z/{sub}/{st}/{ymd}{hh}0000-{fhr}h-{st}-fc"
    if sub.endswith("0p1"):
        return [(f"{prefix}-sfc.index", f"{prefix}-sfc.grib2"), (f"{prefix}-pl.index", f"{prefix}-pl.grib2")]
    return [(f"{prefix}.index", f"{prefix}.grib2")]


def _pairs_available(session: requests.Session, pairs: list[tuple[str, str]]) -> bool:
    try:
        return all(session.head(idx_u, timeout=15).status_code == 200 for idx_u, _ in pairs)
    except Exception:
        return False


def resolve_latest_cycle(session: requests.Session, run_hours: int) -> tuple[str, str, str]:
    now = datetime.now(timezone.utc)
    for res in ("0p1", "0p25"):
        for delta_h in range(0, 60, 6):
            dt = (now - timedelta(hours=delta_h)).replace(minute=0, second=0, microsecond=0)
            hh_int = (dt.hour // 12) * 12
            dt = dt.replace(hour=hh_int)
            ymd, hh = dt.strftime("%Y%m%d"), f"{hh_int:02d}"
            for base_url in BASE_URLS:
                if _pairs_available(session, build_url_pairs(ymd, hh, run_hours, res, base_url)):
                    print(f"[IFS] Using {res} from {base_url} for cycle {ymd}_{hh}", file=sys.stderr)
                    return f"{ymd}_{hh}", res, base_url
    raise RuntimeError("No recent ECMWF IFS 0.1/0.25 Open Data 00Z/12Z cycle found.")


def resolve_explicit_cycle(session: requests.Session, init: str, run_hours: int) -> tuple[str, str]:
    ymd, hh = init.split("_")
    for res in RES_CANDIDATES:
        for base_url in BASE_URLS:
            if _pairs_available(session, build_url_pairs(ymd, hh, run_hours, res, base_url)):
                print(f"[IFS] Using {res} from {base_url} for cycle {init}", file=sys.stderr)
                return res, base_url
    raise RuntimeError(f"ECMWF IFS cycle {init} (f{run_hours:03d}) not found on ECMWF portal or AWS S3 archive.")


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


def download_fhour(session: requests.Session, ymd: str, hh: str, fhr: int, out_dir: Path, res: str = "0p1", base_url: str = BASE_URL) -> None:
    raw_path = out_dir / f"raw_ifs_f{fhr:03d}.grib2"
    final_path = out_dir / f"ifs.{ymd}_{hh}.f{fhr:03d}.grib2"
    tot_msgs, tot_ranges = 0, 0
    with raw_path.open("wb") as fh:
        for idx_url, grib_url in build_url_pairs(ymd, hh, fhr, res, base_url):
            r = session.get(idx_url, timeout=30)
            r.raise_for_status()
            entries = [json.loads(ln) for ln in r.text.splitlines() if ln.strip().startswith("{")]
            selected = sorted([e for e in entries if wanted(e)], key=lambda e: e["_offset"])
            ranges: list[list[int]] = []
            for e in selected:
                s, e_end = e["_offset"], e["_offset"] + e["_length"] - 1
                if ranges and s == ranges[-1][1] + 1:
                    ranges[-1][1] = e_end
                else:
                    ranges.append([s, e_end])
            for s, e_end in ranges:
                fh.write(fetch_range(session, grib_url, s, e_end))
            tot_msgs += len(selected)
            tot_ranges += len(ranges)
    if tot_msgs < 50:
        raise RuntimeError(f"Unexpected IFS message count ({tot_msgs}) for f{fhr:03d}")

    subprocess.run(
        ["grib_set", "-r", "-s", "packingType=grid_simple", str(raw_path), str(final_path)],
        check=True,
    )
    raw_path.unlink(missing_ok=True)
    n_patched = patch_grib2_inplace(final_path)
    print(f"[IFS-{res}] f{fhr:03d}: {tot_msgs} msgs ({tot_ranges} ranges), patched={n_patched}, size={final_path.stat().st_size/1e6:.1f} MB", file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-date", required=True)
    ap.add_argument("--run-hours", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    _retry = Retry(
        total=10,
        backoff_factor=2.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("HEAD", "GET"),
        raise_on_status=False,
    )
    _adapter = HTTPAdapter(max_retries=_retry)
    session.mount("https://", _adapter)
    session.mount("http://", _adapter)
    if args.init_date.lower() == "latest":
        init, res, base_url = resolve_latest_cycle(session, args.run_hours)
    else:
        init = args.init_date
        res, base_url = resolve_explicit_cycle(session, init, args.run_hours)
    ymd, hh = init.split("_")
    for fhr in range(0, args.run_hours + 1, 3):
        download_fhour(session, ymd, hh, fhr, out_dir, res=res, base_url=base_url)
    print(init)


if __name__ == "__main__":
    main()
