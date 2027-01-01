#!/usr/bin/env python3
"""Download ECMWF IFS 0.1/0.25 deg Open Data via .index byte-range (AWS S3 first, parallel), unpack CCSDS->simple, and patch soil headers for WPS."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
import json
import mmap
from pathlib import Path
import struct
import subprocess
import sys
import threading
import time
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# AWS S3 first: faster and avoids data.ecmwf.int 429 rate-limits on byte-range requests.
BASE_URLS = [
    "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com",
    "https://data.ecmwf.int/forecasts",
]
KEEP_PL = {"t", "u", "v", "r", "gh"}
KEEP_SFC = {"2t", "2d", "10u", "10v", "sp", "msl", "skt", "lsm"}
KEEP_SOL = {"sot", "vsw"}
SOIL_MAP = {(0, 1): (0, 7), (1, 2): (7, 28), (2, 3): (28, 100), (3, 4): (100, 289)}
RES_CANDIDATES = ("ifs/0p1", "ifs/0p25", "0p25", "0p4-beta")

_tls = threading.local()


def get_session() -> requests.Session:
    s = getattr(_tls, "session", None)
    if s is None:
        s = requests.Session()
        retry = Retry(
            total=4,
            backoff_factor=1.5,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("HEAD", "GET"),
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=16)
        s.mount("https://", adapter)
        s.mount("http://", adapter)
        _tls.session = s
    return s


def stream_for_hh(hh: str) -> str:
    return "oper" if hh in ("00", "12") else "scda"


def build_rel_pairs(ymd: str, hh: str, fhr: int, res: str = "ifs/0p1") -> list[tuple[str, str]]:
    st = stream_for_hh(hh)
    sub = res if "/" in res or res in ("0p25", "0p4-beta") else f"ifs/{res}"
    prefix = f"/{ymd}/{hh}z/{sub}/{st}/{ymd}{hh}0000-{fhr}h-{st}-fc"
    if sub.endswith("0p1"):
        return [(f"{prefix}-sfc.index", f"{prefix}-sfc.grib2"), (f"{prefix}-pl.index", f"{prefix}-pl.grib2")]
    return [(f"{prefix}.index", f"{prefix}.grib2")]


def _ordered_bases(primary_base: str) -> list[str]:
    return [primary_base] + [b for b in BASE_URLS if b != primary_base]


def _pairs_available(session: requests.Session, rel_pairs: list[tuple[str, str]], base_url: str) -> bool:
    try:
        return all(session.head(f"{base_url}{idx_rel}", timeout=15).status_code == 200 for idx_rel, _ in rel_pairs)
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
            rel_pairs = build_rel_pairs(ymd, hh, run_hours, res)
            for base_url in BASE_URLS:
                if _pairs_available(session, rel_pairs, base_url):
                    print(f"[IFS] Using {res} from {base_url} for cycle {ymd}_{hh}", file=sys.stderr)
                    return f"{ymd}_{hh}", res, base_url
    raise RuntimeError("No recent ECMWF IFS 0.1/0.25 Open Data 00Z/12Z cycle found.")


def resolve_explicit_cycle(session: requests.Session, init: str, run_hours: int) -> tuple[str, str]:
    ymd, hh = init.split("_")
    for res in RES_CANDIDATES:
        rel_pairs = build_rel_pairs(ymd, hh, run_hours, res)
        for base_url in BASE_URLS:
            if _pairs_available(session, rel_pairs, base_url):
                print(f"[IFS] Using {res} from {base_url} for cycle {init}", file=sys.stderr)
                return res, base_url
    raise RuntimeError(f"ECMWF IFS cycle {init} (f{run_hours:03d}) not found on AWS S3 or ECMWF portal.")


def wanted(entry: dict) -> bool:
    lt, p = entry.get("levtype"), entry.get("param")
    return (lt == "pl" and p in KEEP_PL) or (lt == "sfc" and p in KEEP_SFC) or (lt == "sol" and p in KEEP_SOL)


def patch_grib2_inplace(path: Path) -> int:
    n_patched = 0
    with path.open("r+b") as fh:
        with mmap.mmap(fh.fileno(), 0) as data:
            pos, total = 0, len(data)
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
    return n_patched


def fetch_index_text(idx_rel: str, primary_base: str) -> str:
    session = get_session()
    last_err = None
    for base in _ordered_bases(primary_base):
        url = f"{base}{idx_rel}"
        for attempt in range(3):
            try:
                r = session.get(url, timeout=25)
                r.raise_for_status()
                return r.text
            except Exception as e:
                last_err = e
                time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"Failed fetching index {idx_rel}: {last_err}")


def fetch_range(grib_rel: str, start: int, end: int, primary_base: str) -> bytes:
    session = get_session()
    expected = end - start + 1
    last_err = None
    for base in _ordered_bases(primary_base):
        url = f"{base}{grib_rel}"
        for attempt in range(3):
            try:
                r = session.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=35)
                r.raise_for_status()
                if len(r.content) == expected:
                    return r.content
                raise RuntimeError(f"Short read {len(r.content)}/{expected}")
            except Exception as e:
                last_err = e
                time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"Failed range {grib_rel} bytes={start}-{end}: {last_err}")


def download_fhour(ymd: str, hh: str, fhr: int, out_dir: Path, res: str = "0p1", base_url: str = BASE_URLS[0]) -> None:
    t0 = time.time()
    raw_path = out_dir / f"raw_ifs_f{fhr:03d}.grib2"
    final_path = out_dir / f"ifs.{ymd}_{hh}.f{fhr:03d}.grib2"

    range_tasks: list[tuple[int, str, int, int]] = []
    tot_msgs = 0
    order_idx = 0
    for idx_rel, grib_rel in build_rel_pairs(ymd, hh, fhr, res):
        txt = fetch_index_text(idx_rel, base_url)
        entries = [json.loads(ln) for ln in txt.splitlines() if ln.strip().startswith("{")]
        selected = sorted([e for e in entries if wanted(e)], key=lambda e: e["_offset"])
        ranges: list[list[int]] = []
        for e in selected:
            s, e_end = e["_offset"], e["_offset"] + e["_length"] - 1
            if ranges and s == ranges[-1][1] + 1:
                ranges[-1][1] = e_end
            else:
                ranges.append([s, e_end])
        for s, e_end in ranges:
            range_tasks.append((order_idx, grib_rel, s, e_end))
            order_idx += 1
        tot_msgs += len(selected)

    if tot_msgs < 50:
        raise RuntimeError(f"Unexpected IFS message count ({tot_msgs}) for f{fhr:03d}")

    chunks: dict[int, bytes] = {}
    with ThreadPoolExecutor(max_workers=4) as rpool:
        futs = {
            rpool.submit(fetch_range, grib_rel, s, e_end, base_url): idx
            for idx, grib_rel, s, e_end in range_tasks
        }
        for fut in as_completed(futs):
            chunks[futs[fut]] = fut.result()

    with raw_path.open("wb") as fh:
        for idx in range(len(range_tasks)):
            fh.write(chunks.pop(idx))

    subprocess.run(
        ["grib_set", "-r", "-s", "packingType=grid_simple", str(raw_path), str(final_path)],
        check=True,
    )
    raw_path.unlink(missing_ok=True)
    n_patched = patch_grib2_inplace(final_path)
    print(
        f"[IFS-{res}] f{fhr:03d}: {tot_msgs} msgs ({len(range_tasks)} ranges), patched={n_patched}, "
        f"size={final_path.stat().st_size/1e6:.1f} MB in {time.time()-t0:.1f}s",
        file=sys.stderr,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-date", required=True)
    ap.add_argument("--run-hours", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    session = get_session()
    if args.init_date.lower() == "latest":
        init, res, base_url = resolve_latest_cycle(session, args.run_hours)
    else:
        init = args.init_date
        res, base_url = resolve_explicit_cycle(session, init, args.run_hours)
    ymd, hh = init.split("_")

    steps = list(range(0, args.run_hours + 1, 3))
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(download_fhour, ymd, hh, fhr, out_dir, res, base_url) for fhr in steps]
        for fut in as_completed(futs):
            fut.result()

    print(init)


if __name__ == "__main__":
    main()
