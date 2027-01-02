#!/usr/bin/env python3
"""Render namelist.wps and namelist.input from templates."""

import argparse
from datetime import datetime, timedelta
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-date", required=True, help="YYYYMMDD_HH")
    ap.add_argument("--run-hours", type=int, required=True)
    ap.add_argument("--mp-physics", type=int, default=8)
    ap.add_argument("--pbl-physics", type=int, default=2)
    ap.add_argument("--icloud-bl", type=int, default=1)
    ap.add_argument("--use-noaa-sst", default="true")
    ap.add_argument("--num-metgrid-levels", type=int, default=34)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    t0 = datetime.strptime(args.init_date, "%Y%m%d_%H")
    t1 = t0 + timedelta(hours=args.run_hours)
    use_sst = str(args.use_noaa_sst).lower() in ("true", "1", "yes")

    sfclay = 5 if args.pbl_physics == 5 else (2 if args.pbl_physics == 2 else 1)
    if args.pbl_physics == 5:
        pbl_extra = (
            " shcu_physics                        = 0,   0,\n"
            " ishallow                            = 0,\n"
            " bl_mynn_edmf                        = 1,   1,\n"
            " bl_mynn_mixlength                   = 2,   2,\n"
            " bl_mynn_edmf_mom                    = 1,   1,\n"
            " bl_mynn_cloudmix                    = 1,   1,\n"
            " bl_mynn_tkeadvect                   = .false., .false.,\n"
            f" icloud_bl                           = {args.icloud_bl},\n"
        )
    elif args.pbl_physics == 1:
        pbl_extra = " ysu_topdown_pblmix                  = 1,\n"
    else:
        pbl_extra = ""

    run_days = args.run_hours // 24
    run_hours_mod = args.run_hours % 24

    repo_root = Path(__file__).resolve().parent.parent
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    wps_tpl = (repo_root / "config" / "namelist.wps.template").read_text()
    constants_line = " constants_name = './SST_CRW'," if (use_sst and (out_dir / "SST_CRW").exists()) else ""
    wps_out = (
        wps_tpl.replace("{{START_DATE}}", t0.strftime("%Y-%m-%d_%H:00:00"))
        .replace("{{END_DATE}}", t1.strftime("%Y-%m-%d_%H:00:00"))
        .replace("{{CONSTANTS_LINE}}", constants_line)
    )
    (out_dir / "namelist.wps").write_text(wps_out)

    wrf_tpl = (repo_root / "config" / "namelist.input.template").read_text()
    replacements = {
        "{{RUN_DAYS}}": str(run_days),
        "{{RUN_HOURS_MOD}}": str(run_hours_mod),
        "{{SY}}": f"{t0.year:04d}",
        "{{SM}}": f"{t0.month:02d}",
        "{{SD}}": f"{t0.day:02d}",
        "{{SH}}": f"{t0.hour:02d}",
        "{{EY}}": f"{t1.year:04d}",
        "{{EM}}": f"{t1.month:02d}",
        "{{ED}}": f"{t1.day:02d}",
        "{{EH}}": f"{t1.hour:02d}",
        "{{MP}}": str(args.mp_physics),
        "{{PBL}}": str(args.pbl_physics),
        "{{SFCLAY}}": str(sfclay),
        "{{PBL_EXTRA}}": pbl_extra,
        "{{NUM_METGRID_LEVELS}}": str(args.num_metgrid_levels),
    }
    wrf_out = wrf_tpl
    for k, v in replacements.items():
        wrf_out = wrf_out.replace(k, v)
    (out_dir / "namelist.input").write_text(wrf_out)


if __name__ == "__main__":
    main()
