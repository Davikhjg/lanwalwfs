#!/usr/bin/env python3
"""Re-score GitHub Releases offline from verify_grids.npz + summary.json using verify_hindcast_glm.py."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

REPO = "Davikhjg/lanwalwfs"
UA = {"User-Agent": "AlagoasBench/1.0"}


def _download(url: str, dest: Path, required: bool = True) -> bool:
    for attempt in range(4):
        try:
            with urlopen(Request(url, headers=UA), timeout=60) as resp:
                dest.write_bytes(resp.read())
            return True
        except HTTPError as e:
            if e.code == 404 and not required:
                return False
            if attempt == 3:
                if required:
                    raise
                return False
        except Exception:
            if attempt == 3:
                if required:
                    raise
                return False
        time.sleep(2 * (attempt + 1))
    return False


def _parse_init_date(tag: str) -> str:
    for p in tag.split("-"):
        if len(p) == 11 and p[8] == "_" and p[:8].isdigit() and p[9:].isdigit():
            return p
    raise ValueError(f"Não foi possível extrair init_date de: {tag}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--out-root", default="/tmp/wrf_rescore")
    ap.add_argument("--run-hours", type=int, default=30)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    verify_py = Path(__file__).resolve().parent / "verify_hindcast_glm.py"
    out_root = Path(args.out_root)
    rows = []

    for tag in args.tags:
        print(f"\n=== [{tag}] ===")
        work = out_root / tag
        work.mkdir(parents=True, exist_ok=True)
        sc_path = work / "hindcast_scorecard.json"
        init_date = _parse_init_date(tag)

        if not sc_path.exists() or args.force:
            base = f"https://github.com/{REPO}/releases/download/{tag}"
            npz_path = work / "verify_grids.npz"
            sum_path = work / "summary.json"
            if not npz_path.exists():
                if not _download(f"{base}/verify_grids.npz", npz_path, required=False):
                    print("  [SKIP] sem verify_grids.npz")
                    continue
            has_sum = sum_path.exists() or _download(f"{base}/summary.json", sum_path, required=False)

            run_hours = args.run_hours
            if has_sum:
                try:
                    run_hours = int(json.loads(sum_path.read_text()).get("run_hours", run_hours))
                except Exception:
                    pass

            cmd = [
                sys.executable, str(verify_py),
                "--grids-npz", str(npz_path),
                "--out-dir", str(work),
                "--init-date", init_date,
                "--run-hours", str(run_hours),
            ]
            if has_sum:
                cmd += ["--summary-json", str(sum_path)]
            subprocess.run(cmd, check=True)
        else:
            print("  [CACHE] usando hindcast_scorecard.json já calculado")

        sc = json.loads(sc_path.read_text())
        fg = sc.get("fss_glm", {}).get("scales", {})
        rb = sc.get("roebber_glm_15km", {})
        sal = sc.get("sal_glm", {})
        mg = sc.get("merge_rain", {})
        mf = mg.get("fss_5mm", {}).get("scales", {}) if isinstance(mg, dict) else {}
        sb = sc.get("metar_sbmo_pbl", {})
        rows.append({
            "tag": tag.replace(f"hindcast-{init_date}-", ""),
            "fss9": fg.get("9km", {}).get("fss"),
            "fss15": fg.get("15km", {}).get("fss"),
            "fss45": fg.get("45km", {}).get("fss"),
            "csi": rb.get("csi"),
            "pod": rb.get("pod"),
            "far": rb.get("far"),
            "fbi": rb.get("fbi"),
            "A": sal.get("A"),
            "S": sal.get("S"),
            "L": sal.get("L"),
            "m_fss": mf.get("30km", {}).get("fss") or mf.get("10km", {}).get("fss"),
            "merge": f"{mg.get('hours_ok', 0)}/{mg.get('hours_expected', 0)}",
            "sbmo": sb.get("matched_hours", 0),
        })

    if rows:
        print("\n=== TABELA COMPARATIVA OFFLINE (20261227_00) ===")
        hdr = f"{'tag':<13} {'FSS9':>6} {'FSS15':>6} {'FSS45':>6} {'CSI':>6} {'POD':>6} {'FAR':>6} {'FBI':>6} {'A':>6} {'S':>6} {'L':>6} {'MERGE':>6} {'SBMO':>4}"
        print(hdr)
        print("-" * len(hdr))
        fmt = lambda v: f"{v:6.3f}" if isinstance(v, (int, float)) else f"{'—':>6}"
        for r in rows:
            print(
                f"{r['tag']:<13} {fmt(r['fss9'])} {fmt(r['fss15'])} {fmt(r['fss45'])} "
                f"{fmt(r['csi'])} {fmt(r['pod'])} {fmt(r['far'])} {fmt(r['fbi'])} "
                f"{fmt(r['A'])} {fmt(r['S'])} {fmt(r['L'])} {r['merge']:>6} {r['sbmo']:>4}"
            )


if __name__ == "__main__":
    main()
