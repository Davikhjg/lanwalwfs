#!/usr/bin/env python3
"""Download historical DWD ICON Global (0.125 deg) from Open-Meteo AWS S3 and write WPS Intermediate FILE:YYYY-MM-DD_HH."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
import struct
import sys
import time
import numpy as np
import s3fs
from omfiles import OmFileReader

N_LAT, N_LON = 1441, 2879
CHUNK_H = 253
LAT0_IDX, LAT1_IDX = 584, 713   # -17.0 .. -1.0 (129 pts, step 0.125)
LON0_IDX, LON1_IDX = 1080, 1225 # -45.0 .. -27.0 (145 pts, step 0.125)
NY, NX = LAT1_IDX - LAT0_IDX, LON1_IDX - LON0_IDX
START_LAT, START_LON, DDEG = -17.0, -45.0, 0.125

PLEVS_HPA = [1000, 950, 925, 900, 850, 800, 700, 600, 500, 400, 300, 250, 200, 150, 100, 70, 50]


def _rec(fh, payload: bytes) -> None:
    n = len(payload)
    fh.write(struct.pack(">i", n))
    fh.write(payload)
    fh.write(struct.pack(">i", n))


def write_wps_slab(fh, hdate: str, xfcst: float, field: str, units: str, desc: str, xlvl: float, slab: np.ndarray) -> None:
    arr = np.asarray(slab, dtype=">f4")
    assert arr.shape == (NY, NX), f"Expected {(NY, NX)}, got {arr.shape}"
    _rec(fh, struct.pack(">i", 5))
    hdr = struct.pack(
        ">24sf32s9s25s46sfiii",
        hdate.ljust(24)[:24].encode("ascii"),
        float(xfcst),
        "ICON_OPENMETEO_S3".ljust(32)[:32].encode("ascii"),
        field.ljust(9)[:9].encode("ascii"),
        units.ljust(25)[:25].encode("ascii"),
        desc.ljust(46)[:46].encode("ascii"),
        float(xlvl),
        NX,
        NY,
        0,
    )
    _rec(fh, hdr)
    proj = struct.pack(">8sfffff", b"SWCORNER", START_LAT, START_LON, DDEG, DDEG, 6371.229)
    _rec(fh, proj)
    _rec(fh, struct.pack(">i", 0))
    _rec(fh, arr.tobytes())


def _fill_nan(a: np.ndarray, fallback: float | np.ndarray) -> np.ndarray:
    a = np.array(a, dtype=np.float32, copy=True)
    m = ~np.isfinite(a)
    if np.any(m):
        if np.ndim(fallback) == 0:
            a[m] = float(fallback)
        else:
            a[m] = np.asarray(fallback, dtype=np.float32)[m]
    return a


def _read_var_neb(var: str, times_unix: list[int]) -> np.ndarray:
    """Read (nt, NY, NX) cutout for a single Open-Meteo dwd_icon variable across chunk boundaries."""
    by_chunk: dict[int, list[tuple[int, int]]] = {}
    for ti, ts in enumerate(times_unix):
        ch = ts // (CHUNK_H * 3600)
        off = (ts % (CHUNK_H * 3600)) // 3600
        by_chunk.setdefault(ch, []).append((ti, off))

    out = np.empty((len(times_unix), NY, NX), dtype=np.float32)
    fs = s3fs.S3FileSystem(anon=True)
    for ch, pairs in by_chunk.items():
        path = f"openmeteo/data/dwd_icon/{var}/chunk_{ch}.om"
        offs = [p[1] for p in pairs]
        t_min, t_max = min(offs), max(offs) + 1
        for attempt in range(5):
            try:
                r = OmFileReader.from_fsspec(fs, path)
                if getattr(r, 'ndim', 2) == 3:
                    block = np.asarray(r[LAT0_IDX:LAT1_IDX, LON0_IDX:LON0_IDX + NX, t_min:t_max], dtype=np.float32)
                else:
                    block = np.empty((NY, NX, t_max - t_min), dtype=np.float32)
                    for yi, lat_i in enumerate(range(LAT0_IDX, LAT1_IDX)):
                        i0 = lat_i * N_LON + LON0_IDX
                        block[yi] = r[i0 : i0 + NX, t_min:t_max]
                for ti, off in pairs:
                    out[ti] = block[:, :, off - t_min]
                break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(1.5 * (attempt + 1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-date", required=True)
    ap.add_argument("--run-hours", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    dt0 = datetime.strptime(args.init_date, "%Y%m%d_%H").replace(tzinfo=timezone.utc)
    steps = list(range(0, args.run_hours + 1, 3))
    dts = [dt0 + timedelta(hours=h) for h in steps]
    times_unix = [int(d.timestamp()) for d in dts]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    fs = s3fs.S3FileSystem(anon=True)
    hsurf = np.asarray(
        OmFileReader.from_fsspec(fs, "openmeteo/data/dwd_icon/static/HSURF.om")[LAT0_IDX:LAT1_IDX, LON0_IDX:LON1_IDX],
        dtype=np.float32,
    )
    hsurf = _fill_nan(hsurf, 0.0)

    sfc_vars = [
        "temperature_2m", "relative_humidity_2m", "pressure_msl",
        "wind_u_component_10m", "wind_v_component_10m",
        "soil_temperature_0cm", "soil_temperature_6cm", "soil_temperature_18cm", "soil_temperature_54cm",
        "soil_moisture_0_to_1cm", "soil_moisture_1_to_3cm", "soil_moisture_9_to_27cm", "soil_moisture_27_to_81cm",
    ]
    pl_vars = []
    for p in PLEVS_HPA:
        for base in ("temperature", "relative_humidity", "wind_u_component", "wind_v_component", "geopotential_height"):
            pl_vars.append(f"{base}_{p}hPa")

    all_vars = sfc_vars + pl_vars
    print(f"[ICON-OM] Downloading {len(all_vars)} vars x {len(steps)} steps for {args.init_date}...", file=sys.stderr)
    data: dict[str, np.ndarray] = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = {pool.submit(_read_var_neb, v, times_unix): v for v in all_vars}
        for fut in as_completed(futs):
            v = futs[fut]
            data[v] = fut.result()

    for ti, (h, dt) in enumerate(zip(steps, dts)):
        hdate = dt.strftime("%Y-%m-%d_%H:00:00")
        fpath = out_dir / f"FILE:{dt.strftime('%Y-%m-%d_%H')}"
        t2k = _fill_nan(data["temperature_2m"][ti] + 273.15, 298.15)
        rh2 = np.clip(_fill_nan(data["relative_humidity_2m"][ti], 75.0), 0.0, 100.0)
        pmsl = _fill_nan(data["pressure_msl"][ti] * 100.0, 101325.0)
        u10 = _fill_nan(data["wind_u_component_10m"][ti], 0.0)
        v10 = _fill_nan(data["wind_v_component_10m"][ti], 0.0)
        psfc = pmsl * np.power(np.maximum(0.5, 1.0 - 0.0065 * hsurf / np.maximum(200.0, t2k + 0.0065 * hsurf)), 5.25588)

        sm0_raw = data["soil_moisture_0_to_1cm"][ti]
        landsea = np.where(np.isfinite(sm0_raw) & (sm0_raw > 0.001), 1.0, 0.0).astype(np.float32)
        skint = _fill_nan(data["soil_temperature_0cm"][ti] + 273.15, t2k)

        st1 = _fill_nan(data["soil_temperature_0cm"][ti] + 273.15, t2k)
        st2 = _fill_nan(data["soil_temperature_6cm"][ti] + 273.15, st1)
        st3 = _fill_nan(data["soil_temperature_18cm"][ti] + 273.15, st2)
        st4 = _fill_nan(data["soil_temperature_54cm"][ti] + 273.15, st3)

        sm1 = np.clip(_fill_nan(data["soil_moisture_1_to_3cm"][ti], 0.25), 0.03, 0.48)
        sm2 = np.clip(_fill_nan(data["soil_moisture_9_to_27cm"][ti], 0.25), 0.03, 0.48)
        sm3 = np.clip(_fill_nan(data["soil_moisture_27_to_81cm"][ti], 0.25), 0.03, 0.48)
        sm4 = sm3.copy()

        with fpath.open("wb") as fh:
            write_wps_slab(fh, hdate, h, "TT", "K", "2-m Temperature", 200100.0, t2k)
            write_wps_slab(fh, hdate, h, "RH", "%", "2-m Relative Humidity", 200100.0, rh2)
            write_wps_slab(fh, hdate, h, "UU", "m s-1", "10-m U Wind", 200100.0, u10)
            write_wps_slab(fh, hdate, h, "VV", "m s-1", "10-m V Wind", 200100.0, v10)
            write_wps_slab(fh, hdate, h, "PSFC", "Pa", "Surface Pressure", 200100.0, psfc)
            write_wps_slab(fh, hdate, h, "PMSL", "Pa", "Sea-Level Pressure", 201300.0, pmsl)
            write_wps_slab(fh, hdate, h, "SKINTEMP", "K", "Skin Temperature", 200100.0, skint)
            write_wps_slab(fh, hdate, h, "SOILHGT", "m", "Terrain Height", 200100.0, hsurf)
            write_wps_slab(fh, hdate, h, "LANDSEA", "proprtn", "Land/Sea Mask", 200100.0, landsea)
            write_wps_slab(fh, hdate, h, "ST000010", "K", "Soil Temp 0-10 cm", 200100.0, st1)
            write_wps_slab(fh, hdate, h, "ST010040", "K", "Soil Temp 10-40 cm", 200100.0, st2)
            write_wps_slab(fh, hdate, h, "ST040100", "K", "Soil Temp 40-100 cm", 200100.0, st3)
            write_wps_slab(fh, hdate, h, "ST100200", "K", "Soil Temp 100-200 cm", 200100.0, st4)
            write_wps_slab(fh, hdate, h, "SM000010", "m3 m-3", "Soil Moist 0-10 cm", 200100.0, sm1)
            write_wps_slab(fh, hdate, h, "SM010040", "m3 m-3", "Soil Moist 10-40 cm", 200100.0, sm2)
            write_wps_slab(fh, hdate, h, "SM040100", "m3 m-3", "Soil Moist 40-100 cm", 200100.0, sm3)
            write_wps_slab(fh, hdate, h, "SM100200", "m3 m-3", "Soil Moist 100-200 cm", 200100.0, sm4)

            for p in PLEVS_HPA:
                lvl = float(p * 100)
                write_wps_slab(fh, hdate, h, "TT", "K", "Temperature", lvl, _fill_nan(data[f"temperature_{p}hPa"][ti] + 273.15, 250.0))
                write_wps_slab(fh, hdate, h, "RH", "%", "Relative Humidity", lvl, np.clip(_fill_nan(data[f"relative_humidity_{p}hPa"][ti], 50.0), 0.0, 100.0))
                write_wps_slab(fh, hdate, h, "UU", "m s-1", "U Wind", lvl, _fill_nan(data[f"wind_u_component_{p}hPa"][ti], 0.0))
                write_wps_slab(fh, hdate, h, "VV", "m s-1", "V Wind", lvl, _fill_nan(data[f"wind_v_component_{p}hPa"][ti], 0.0))
                write_wps_slab(fh, hdate, h, "GHT", "m", "Geopotential Height", lvl, _fill_nan(data[f"geopotential_height_{p}hPa"][ti], 0.0))

    print(f"[ICON-OM] Wrote {len(steps)} WPS Intermediate FILE:* files in {time.time()-t0:.1f}s", file=sys.stderr)
    print(args.init_date)


if __name__ == "__main__":
    main()
