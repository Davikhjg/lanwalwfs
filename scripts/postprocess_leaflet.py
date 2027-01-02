#!/usr/bin/env python3
import argparse, glob, json, os
from datetime import datetime
from pathlib import Path
import numpy as np
from scipy.ndimage import zoom, gaussian_filter
import netCDF4 as nc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, PowerNorm

CITIES = {
    "Maceio (Litoral)": (-9.6658, -35.7350),
    "Uniao dos Palmares (Mata)": (-9.1628, -36.0320),
    "Anadia (Agreste)": (-9.6830, -36.3040),
    "Arapiraca (Agreste)": (-9.7525, -36.6611),
    "Pao de Acucar (Sertao)": (-9.7483, -37.4367),
    "Delmiro Gouveia (Sertao)": (-9.3886, -37.9992),
}

REGIONS = {
    "Litoral":       (-10.50, -8.85, -36.15, -35.10),
    "Zona da Mata":  (-9.60,  -8.85, -36.35, -35.55),
    "Agreste":       (-10.10, -9.20, -37.05, -36.15),
    "Sertao":        (-9.95,  -8.95, -38.12, -37.00),
}


def _make_rgba_cmap(stops, vmin, vmax, gamma=1.0):
    if gamma == 1.0:
        nodes = [((v - vmin) / (vmax - vmin), col) for v, col in stops]
        norm = Normalize(vmin=vmin, vmax=vmax, clip=True)
    else:
        nodes = [(((v - vmin) / (vmax - vmin)) ** gamma, col) for v, col in stops]
        norm = PowerNorm(gamma=gamma, vmin=vmin, vmax=vmax, clip=True)
    return LinearSegmentedColormap.from_list("wrf_rgba", nodes, N=256), norm


def _save_png(arr, out_path, cmap, norm, vmin_mask=None, dpi=180, vmax_mask=None):
    a = np.nan_to_num(arr.astype(np.float32), nan=0.0)
    lo = float(np.min(a)) if a.size else 0.0
    hi = float(np.max(a)) if a.size else 0.0
    smooth = gaussian_filter(zoom(a, 4, order=1), sigma=0.75)
    if hi > lo:
        smooth = np.clip(smooth, lo, hi)
    fig = plt.figure(figsize=(6, 5.2), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    data = smooth
    if vmin_mask is not None:
        data = np.ma.masked_less(data, vmin_mask)
    if vmax_mask is not None:
        data = np.ma.masked_greater(data, vmax_mask)
    ax.imshow(data, origin="lower", cmap=cmap, norm=norm, aspect="auto", interpolation="bilinear")
    fig.savefig(out_path, transparent=True, dpi=dpi)
    plt.close(fig)


def _decode_time(ds):
    raw = ds.variables["Times"][0]
    if hasattr(raw, "tobytes"):
        return raw.tobytes().decode("utf-8", errors="ignore").strip()
    return "".join(c.decode("utf-8") if isinstance(c, bytes) else str(c) for c in np.atleast_1d(raw)).strip()


def _get_var(ds, names, default=None):
    for n in names:
        if n in ds.variables:
            return np.array(ds.variables[n][0], dtype=np.float32)
    return default


def _compute_lpi_yair2010(ds, z0):
    needed = ("W", "T", "P", "PB", "PH", "PHB", "QCLOUD", "QRAIN", "QICE", "QSNOW", "QGRAUP")
    if not all(k in ds.variables for k in needed):
        return _get_var(ds, ["LPI"], z0)
    w_stag = np.array(ds.variables["W"][0], dtype=np.float32)
    w = 0.5 * (w_stag[:-1] + w_stag[1:])
    ph = np.array(ds.variables["PH"][0], dtype=np.float32) + np.array(ds.variables["PHB"][0], dtype=np.float32)
    dz = np.maximum(1.0, (ph[1:] - ph[:-1]) / 9.81)
    theta = np.array(ds.variables["T"][0], dtype=np.float32) + 300.0
    pres = np.array(ds.variables["P"][0], dtype=np.float32) + np.array(ds.variables["PB"][0], dtype=np.float32)
    tc = theta * np.power(np.maximum(pres, 100.0) / 100000.0, 0.2854) - 273.15
    qc = np.maximum(0.0, np.array(ds.variables["QCLOUD"][0], dtype=np.float32))
    qr = np.maximum(0.0, np.array(ds.variables["QRAIN"][0], dtype=np.float32))
    qi = np.maximum(0.0, np.array(ds.variables["QICE"][0], dtype=np.float32))
    qs = np.maximum(0.0, np.array(ds.variables["QSNOW"][0], dtype=np.float32))
    qg = np.maximum(0.0, np.array(ds.variables["QGRAUP"][0], dtype=np.float32))
    ql = qc + qr
    eps_ig = np.where((qi + qg) > 1e-12, 2.0 * np.sqrt(qi * qg) / (qi + qg + 1e-12), 0.0)
    eps_sg = np.where((qs + qg) > 1e-12, 2.0 * np.sqrt(qs * qg) / (qs + qg + 1e-12), 0.0)
    q_ice_frac = qg * 0.5 * (eps_ig + eps_sg)
    eps = np.where((ql + q_ice_frac) > 1e-12, 2.0 * np.sqrt(ql * q_ice_frac) / (ql + q_ice_frac + 1e-12), 0.0)
    mask = (tc <= 0.0) & (tc >= -20.0)
    w_up = np.maximum(0.0, w)
    num = np.sum(np.where(mask, eps * (w_up ** 2) * dz, 0.0), axis=0)
    den = np.sum(np.where(mask, dz, 0.0), axis=0)
    return np.where(den > 0.0, num / np.maximum(den, 1.0), 0.0).astype(np.float32)


def _bolton_theta_e(tk, pres, qv):
    """Temperatura potencial equivalente (K) via Bolton (1980) Eq. 43."""
    p_hpa = np.maximum(pres / 100.0, 10.0)
    qv_c = np.maximum(qv, 1e-6)
    e_hpa = np.maximum(1e-3, (qv_c * p_hpa) / (0.622 + qv_c))
    t_lcl = 2840.0 / np.maximum(3.5 * np.log(np.maximum(tk, 150.0)) - np.log(e_hpa) - 4.805, 1.0) + 55.0
    th_dl = tk * np.power(1000.0 / p_hpa, 0.2854 * (1.0 - 0.28 * qv_c))
    return (th_dl * np.exp((3.376 / np.maximum(t_lcl, 150.0) - 0.00254) * (qv_c * 1000.0) * (1.0 + 0.81 * qv_c))).astype(np.float32)


def _lift_parcel_cape_cin(pres, tk, qv, dz, p0, t0_k, q0, k_start=None):
    """Levanta uma parcela (p0, t0_k, q0) com RK2 + corte exato no LCL e retorna (CAPE, |CIN|) em J/kg."""
    z0 = np.zeros_like(p0, dtype=np.float32)
    p0 = np.maximum(p0, 50000.0)
    t0_k = np.maximum(t0_k, 220.0)
    q0 = np.maximum(q0, 1e-6)
    e0 = np.maximum(1.0, (q0 * p0) / (0.622 + 0.378 * q0))
    ln_e = np.log(e0 / 611.2)
    td0_k = np.minimum(243.5 * ln_e / np.maximum(17.67 - ln_e, 1.0) + 273.15, t0_k)
    t_lcl = 56.0 + 1.0 / (1.0 / np.maximum(td0_k - 56.0, 1.0) + np.log(t0_k / np.maximum(td0_k, 150.0)) / 800.0)
    p_lcl = p0 * np.power(np.clip(t_lcl / t0_k, 0.2, 1.0), 1.0 / 0.2854)

    Rd, cp, Lv, g = 287.05, 1004.0, 2.501e6, 9.81

    def _moist_dT_dp(T, P):
        es = 611.2 * np.exp(17.67 * (T - 273.15) / np.maximum(T - 29.65, 10.0))
        rs = 0.622 * es / np.maximum(P - es, 100.0)
        return (Rd * T / (cp * P)) * (1.0 + (Lv * rs) / (Rd * T)) / (1.0 + (Lv * Lv * 0.622 * rs) / (cp * Rd * T * T))

    tp, qp = t0_k.copy(), q0.copy()
    cape = np.zeros_like(z0, dtype=np.float32)
    cin_running = np.zeros_like(z0, dtype=np.float32)
    cin_lfc = np.zeros_like(z0, dtype=np.float32)
    lfc_found = np.zeros(z0.shape, dtype=bool)
    tv_p_prev = tp * (1.0 + 0.61 * qp)
    tv_e_prev = tk[0] * (1.0 + 0.61 * qv[0])
    buoy_prev = g * (tv_p_prev - tv_e_prev) / np.maximum(tv_e_prev, 150.0)

    for k in range(1, pres.shape[0]):
        pk = np.maximum(pres[k], 5000.0)
        p_prev = np.maximum(pres[k - 1], 5000.0)
        active = (k > k_start) if k_start is not None else (pk < p0)

        dry = pk >= p_lcl
        tp_dry = t0_k * np.power(np.clip(pk / p0, 0.05, 1.5), 0.2854)

        crossing = (p_prev > p_lcl) & (pk < p_lcl)
        p_start = np.where(crossing, p_lcl, p_prev)
        t_start = np.where(crossing, t_lcl, tp)
        dp_m = pk - p_start

        # RK2 (2 sub-passos) na adiabatica umida: elimina superestimacao de +1000-2000 J/kg do Euler
        t_sub, p_sub = t_start, p_start
        dh = 0.5 * dp_m
        for _ in range(2):
            k1 = _moist_dT_dp(t_sub, p_sub)
            k2 = _moist_dT_dp(t_sub + 0.5 * k1 * dh, p_sub + 0.5 * dh)
            t_sub = t_sub + k2 * dh
            p_sub = p_sub + dh

        tp_next = np.where(dry, tp_dry, t_sub)
        es_k = 611.2 * np.exp(17.67 * (tp_next - 273.15) / np.maximum(tp_next - 29.65, 10.0))
        rs_k = 0.622 * es_k / np.maximum(pk - es_k, 100.0)
        qp_next = np.where(dry, q0, np.minimum(qp, rs_k))

        tp = np.where(active, tp_next, tp)
        qp = np.where(active, qp_next, qp)

        tv_p = tp * (1.0 + 0.61 * qp)
        tv_e = tk[k] * (1.0 + 0.61 * qv[k])
        buoy = g * (tv_p - tv_e) / np.maximum(tv_e, 150.0)
        first_act = (k == (k_start + 1)) if k_start is not None else (k == 1)
        bp_eff = np.where(first_act, buoy, buoy_prev)
        area = 0.5 * (bp_eff + buoy) * dz[k]
        buoy_prev = np.where(active, buoy, buoy_prev)

        pos = active & (area > 0.0) & (pk <= p_lcl + 1500.0)
        neg = active & (area < 0.0)
        cape += np.where(pos, area, 0.0)
        cin_running += np.where(neg & (~lfc_found), -area, 0.0)
        first_lfc = pos & (~lfc_found)
        cin_lfc = np.where(first_lfc, cin_running, cin_lfc)
        lfc_found = lfc_found | first_lfc

    cape = np.clip(cape, 0.0, 6000.0).astype(np.float32)
    cin = np.where(cape >= 25.0, np.clip(cin_lfc, 0.0, 500.0), 0.0).astype(np.float32)
    return cape, cin


def _compute_cape_cin_suite(ds, z0):
    """Calcula MLCAPE (0-100 hPa), MLCIN, MUCAPE (0-300 hPa) e SBCIN."""
    needed = ("T", "P", "PB", "PH", "PHB", "QVAPOR")
    if not all(k in ds.variables for k in needed):
        return z0.copy(), z0.copy(), z0.copy(), z0.copy()
    ph = np.array(ds.variables["PH"][0], dtype=np.float32) + np.array(ds.variables["PHB"][0], dtype=np.float32)
    dz = np.maximum(1.0, (ph[1:] - ph[:-1]) / 9.81)
    pres = np.array(ds.variables["P"][0], dtype=np.float32) + np.array(ds.variables["PB"][0], dtype=np.float32)
    theta = np.array(ds.variables["T"][0], dtype=np.float32) + 300.0
    tk = theta * np.power(np.maximum(pres, 100.0) / 100000.0, 0.2854)
    qv = np.maximum(0.0, np.array(ds.variables["QVAPOR"][0], dtype=np.float32))

    # 1) Surface-Based (SB) -> SBCIN
    _, sbcin = _lift_parcel_cape_cin(pres, tk, qv, dz, pres[0], tk[0], qv[0], k_start=np.zeros_like(z0, dtype=np.int32))

    # 2) Mixed-Layer (ML, 0-100 hPa) -> MLCAPE + MLCIN
    ml_mask = pres >= (pres[0:1] - 10000.0)
    ml_mask[0] = True
    w_ml = np.where(ml_mask, dz, 0.0)
    w_sum = np.maximum(np.sum(w_ml, axis=0), 1.0)
    th_ml = np.sum(theta * w_ml, axis=0) / w_sum
    q_ml = np.sum(qv * w_ml, axis=0) / w_sum
    p_ml = pres[0]
    t_ml = th_ml * np.power(np.maximum(p_ml, 100.0) / 100000.0, 0.2854)
    mlcape, mlcin = _lift_parcel_cape_cin(pres, tk, qv, dz, p_ml, t_ml, q_ml, k_start=np.zeros_like(z0, dtype=np.int32))

    # 3) Most-Unstable (MU, maior theta_e nos primeiros 300 hPa) -> MUCAPE
    mu_mask = pres >= (pres[0:1] - 30000.0)
    mu_mask[0] = True
    th_e = _bolton_theta_e(tk, pres, qv)
    th_e_masked = np.where(mu_mask, th_e, -1e9)
    k_mu = np.argmax(th_e_masked, axis=0).astype(np.int32)
    p_mu = np.take_along_axis(pres, k_mu[None, ...], axis=0)[0]
    t_mu = np.take_along_axis(tk, k_mu[None, ...], axis=0)[0]
    q_mu = np.take_along_axis(qv, k_mu[None, ...], axis=0)[0]
    mucape, _ = _lift_parcel_cape_cin(pres, tk, qv, dz, p_mu, t_mu, q_mu, k_start=k_mu)

    return mlcape, mucape, mlcin, sbcin


def _compute_graupel_path(ds, z0):
    needed = ("T", "P", "PB", "PH", "PHB", "QGRAUP")
    if not all(k in ds.variables for k in needed):
        return z0.copy()
    ph = np.array(ds.variables["PH"][0], dtype=np.float32) + np.array(ds.variables["PHB"][0], dtype=np.float32)
    dz = np.maximum(1.0, (ph[1:] - ph[:-1]) / 9.81)
    pres = np.array(ds.variables["P"][0], dtype=np.float32) + np.array(ds.variables["PB"][0], dtype=np.float32)
    tk = (np.array(ds.variables["T"][0], dtype=np.float32) + 300.0) * np.power(np.maximum(pres, 100.0) / 100000.0, 0.2854)
    rho = pres / np.maximum(287.05 * tk, 100.0)
    qg = np.maximum(0.0, np.array(ds.variables["QGRAUP"][0], dtype=np.float32))
    return np.sum(rho * qg * dz, axis=0).astype(np.float32)


def _compute_td2(ds, t2, z0):
    if "Q2" not in ds.variables or "PSFC" not in ds.variables:
        return t2 - 4.0
    q2 = np.maximum(1e-6, np.array(ds.variables["Q2"][0], dtype=np.float32))
    psfc = np.maximum(50000.0, np.array(ds.variables["PSFC"][0], dtype=np.float32))
    e_hpa = np.maximum(0.1, (q2 * psfc) / (0.622 + 0.378 * q2) / 100.0)
    ln_e = np.log(e_hpa / 6.112)
    td = 243.5 * ln_e / np.maximum(17.67 - ln_e, 1.0)
    return np.minimum(td, t2).astype(np.float32)


def _compute_conv10(u10, v10):
    du_dx = np.gradient(gaussian_filter(u10, sigma=1.0), 3000.0, axis=1)
    dv_dy = np.gradient(gaussian_filter(v10, sigma=1.0), 3000.0, axis=0)
    return np.maximum(0.0, -(du_dx + dv_dy) * 1e4).astype(np.float32)



def _compute_env_suite(ds, u10, v10, z0):
    """Calcula cisalhamento 0-3 km (km/h), 0-6 km (km/h), PWAT (mm) e Δθe microburst (K)."""
    try:
        ph = np.asarray(ds.variables["PH"][0], dtype=np.float32) + np.asarray(ds.variables["PHB"][0], dtype=np.float32)
        z_stag = ph / 9.81
        z_agl = 0.5 * (z_stag[:-1] + z_stag[1:]) - z_stag[0:1]

        u_raw = np.asarray(ds.variables["U"][0], dtype=np.float32)
        v_raw = np.asarray(ds.variables["V"][0], dtype=np.float32)
        u = 0.5 * (u_raw[:, :, :-1] + u_raw[:, :, 1:])
        v = 0.5 * (v_raw[:, :-1, :] + v_raw[:, 1:, :])

        k3 = np.argmin(np.abs(z_agl - 3000.0), axis=0)[None, :, :]
        k6 = np.argmin(np.abs(z_agl - 6000.0), axis=0)[None, :, :]
        u3 = np.take_along_axis(u, k3, axis=0)[0]
        v3 = np.take_along_axis(v, k3, axis=0)[0]
        u6 = np.take_along_axis(u, k6, axis=0)[0]
        v6 = np.take_along_axis(v, k6, axis=0)[0]
        shear_03 = np.hypot(u3 - u10, v3 - v10) * 3.6
        shear_06 = np.hypot(u6 - u10, v6 - v10) * 3.6

        pres = np.asarray(ds.variables["P"][0], dtype=np.float32) + np.asarray(ds.variables["PB"][0], dtype=np.float32)
        qv = np.maximum(0.0, np.asarray(ds.variables["QVAPOR"][0], dtype=np.float32))
        dp = np.abs(np.diff(pres, axis=0))
        pwat = np.sum(0.5 * (qv[:-1] + qv[1:]) * dp, axis=0) / 9.81

        th = np.asarray(ds.variables["T"][0], dtype=np.float32) + 300.0
        tk = th * (pres / 100000.0) ** 0.2854
        theta_e = _bolton_theta_e(tk, pres, qv)
        mid_mask = (z_agl >= 1000.0) & (z_agl <= 5500.0)
        te_mid = np.where(mid_mask, theta_e, np.nan)
        te_min = np.nanmin(te_mid, axis=0)
        dthetae = np.nan_to_num(np.maximum(0.0, theta_e[0] - te_min), nan=0.0)
        k500 = np.argmin(np.abs(pres - 50000.0), axis=0)[None, :, :]
        k850 = np.argmin(np.abs(pres - 85000.0), axis=0)[None, :, :]
        t500 = np.take_along_axis(tk, k500, axis=0)[0] - 273.15
        t850 = np.take_along_axis(tk, k850, axis=0)[0] - 273.15
        return shear_03, shear_06, pwat, dthetae, t500, t850
    except Exception:
        return z0.copy(), z0.copy(), z0.copy(), z0.copy(), z0.copy() - 6.0, z0.copy() + 18.0


def _sat_q(tk_arr, p_pa):
    tc = np.clip(tk_arr - 273.15, -80.0, 55.0)
    es = 611.2 * np.exp(17.67 * tc / (tc + 243.5))
    return 0.622 * es / np.maximum(p_pa - es, 100.0)


def _compute_pro_suite(ds, t2, td2, olr, z0, city_ij=None, extract_soundings=False):
    """WRF Pro: IR simulado, Lapse 700-500, DCAPE, LCL, Freezing 0C, UH 2-5km, Downdraft + Skew-T."""
    # Conversao padrao NOAA/WRF (Ohring et al. 1984) de OLR p/ Tb janela 10.3 um (GOES-19 Band 13)
    _tf_k = np.power(np.maximum(olr, 40.0) / 5.670374e-8, 0.25)
    _tb_k = (1.228 - np.sqrt(np.maximum(0.0, 1.228**2 - 4.0 * 1.106e-3 * _tf_k))) / (2.0 * 1.106e-3)
    ir_sim = (_tb_k - 273.15).astype(np.float32)
    _tk2 = np.maximum(t2 + 273.15, 220.0)
    _td2_k = np.minimum(_tk2, np.maximum(td2 + 273.15, 180.0))
    _t_lcl = 56.0 + 1.0 / (1.0 / np.maximum(_td2_k - 56.0, 1.0) + np.log(_tk2 / _td2_k) / 800.0)
    lcl = np.clip(1004.0 * (_tk2 - _t_lcl) / 9.81, 50.0, 4500.0).astype(np.float32)
    uh_raw = _get_var(ds, ["UP_HELI_MAX", "UP_HELI_MAX03"], z0)
    # Hemisferio Sul: supercelulas ciclonicas tem UH negativo
    uh25 = np.maximum(0.0, -uh_raw)
    wdn_raw = _get_var(ds, ["W_DN_MAX"], z0)
    wdn = np.abs(np.minimum(0.0, wdn_raw))
    snd_out = {}
    try:
        ph = np.asarray(ds.variables["PH"][0], dtype=np.float32) + np.asarray(ds.variables["PHB"][0], dtype=np.float32)
        z_stag = ph / 9.81
        z_agl = 0.5 * (z_stag[:-1] + z_stag[1:]) - z_stag[0:1]
        pres = np.asarray(ds.variables["P"][0], dtype=np.float32) + np.asarray(ds.variables["PB"][0], dtype=np.float32)
        qv = np.maximum(0.0, np.asarray(ds.variables["QVAPOR"][0], dtype=np.float32))
        th = np.asarray(ds.variables["T"][0], dtype=np.float32) + 300.0
        tk = th * np.power(np.maximum(pres, 100.0) / 100000.0, 0.2854)
        # Hybrid GOES-19 Band 13 IR: low/mid clouds from 3D QCLOUD/QICE/QSNOW/CLDFRA + deep OLR
        q_cld = np.zeros_like(tk, dtype=np.float32)
        has_q = False
        for _qv, _w in (("QCLOUD", 1.0), ("QICE", 1.0), ("QSNOW", 0.5)):
            if _qv in ds.variables:
                q_cld += _w * np.maximum(0.0, np.asarray(ds.variables[_qv][0], dtype=np.float32))
                has_q = True
        if has_q:
            dz_lay = np.maximum(1.0, z_stag[1:] - z_stag[:-1])
            rho_air = pres / (287.05 * np.maximum(tk, 150.0))
            cwp = np.sum(q_cld * rho_air * dz_lay, axis=0) * 1000.0
            cld_mask = q_cld > 1.5e-5
            if "CLDFRA" in ds.variables:
                cf = np.asarray(ds.variables["CLDFRA"][0], dtype=np.float32)
                cld_mask = cld_mask | (cf > 0.25)
                cwp = np.maximum(cwp, np.max(cf, axis=0) * 28.0)
            has_cld = np.any(cld_mask, axis=0) & (cwp > 12.0)
            nz_c = tk.shape[0]
            k_top = (nz_c - 1) - np.argmax(cld_mask[::-1], axis=0)
            t_top_c = np.take_along_axis(tk, k_top[None, :, :], axis=0)[0] - 273.15
            eps = 1.0 - np.exp(-np.maximum(cwp, 0.0) / 65.0)
            tb_clear = np.float32(26.0)
            tb_cld = np.where(has_cld, tb_clear * (1.0 - eps) + np.clip(t_top_c, -85.0, 22.0) * eps, tb_clear)
            ir_sim = np.where(has_cld, np.minimum(ir_sim, tb_cld), tb_clear).astype(np.float32)
            if ir_sim.shape[0] > 10 and ir_sim.shape[1] > 10:
                ir_sim[:4, :] = tb_clear; ir_sim[-4:, :] = tb_clear
                ir_sim[:, :4] = tb_clear; ir_sim[:, -4:] = tb_clear

        k700 = np.argmin(np.abs(pres - 70000.0), axis=0)[None, :, :]
        k500 = np.argmin(np.abs(pres - 50000.0), axis=0)[None, :, :]
        t700 = np.take_along_axis(tk, k700, axis=0)[0]
        t500 = np.take_along_axis(tk, k500, axis=0)[0]
        z700 = np.take_along_axis(z_agl, k700, axis=0)[0]
        z500 = np.take_along_axis(z_agl, k500, axis=0)[0]
        lr75 = np.clip((t700 - t500) / np.maximum((z500 - z700) / 1000.0, 0.5), 0.0, 12.0)

        theta_e = _bolton_theta_e(tk, pres, qv)
        mid_m = (pres >= 50000.0) & (pres <= 70000.0)
        te_mid = np.where(mid_m, theta_e, 1e9)
        k_min = np.argmin(te_mid, axis=0)
        te_min = np.take_along_axis(theta_e, k_min[None, :, :], axis=0)[0]
        z_min = np.take_along_axis(z_agl, k_min[None, :, :], axis=0)[0]
        dz = np.maximum(1.0, np.diff(z_agl, axis=0, prepend=0.0))
        tp = tk.copy()
        te_target = te_min[None, :, :]
        for _ in range(6):
            qs = _sat_q(tp, pres)
            f0 = _bolton_theta_e(tp, pres, qs) - te_target
            qs1 = _sat_q(tp + 0.2, pres)
            df = (_bolton_theta_e(tp + 0.2, pres, qs1) - _bolton_theta_e(tp, pres, qs)) / 0.2
            tp = np.clip(tp - f0 / np.maximum(df, 0.2), 220.0, 330.0)
        below = (z_agl <= z_min[None, :, :]) & (z_agl <= 5500.0)
        tv_e = tk * (1.0 + 0.61 * qv)
        tv_p = tp * (1.0 + 0.61 * _sat_q(tp, pres))
        buoy = np.where(below, np.maximum(0.0, (tv_e - tv_p) / np.maximum(tv_e, 200.0)), 0.0)
        dcape = np.clip(np.sum(9.81 * buoy * dz, axis=0), 0.0, 3000.0)

        tc3 = tk - 273.15
        below0 = tc3 <= 0.0
        has0 = np.any(below0, axis=0)
        k0 = np.argmax(below0, axis=0)
        k_lo = np.maximum(0, k0 - 1)
        t_hi = np.take_along_axis(tc3, k0[None, :, :], axis=0)[0]
        t_lo = np.take_along_axis(tc3, k_lo[None, :, :], axis=0)[0]
        z_hi = np.take_along_axis(z_agl, k0[None, :, :], axis=0)[0]
        z_lo = np.take_along_axis(z_agl, k_lo[None, :, :], axis=0)[0]
        frac = np.where((t_lo - t_hi) > 0.01, t_lo / np.maximum(t_lo - t_hi, 0.01), 0.0)
        frzlvl = np.clip(np.where(has0, z_stag[0] + z_lo + np.clip(frac, 0.0, 1.0) * (z_hi - z_lo), 4800.0), 500.0, 6500.0)

        if extract_soundings and city_ij:
            u_raw = np.asarray(ds.variables["U"][0], dtype=np.float32)
            v_raw = np.asarray(ds.variables["V"][0], dtype=np.float32)
            u3d = 0.5 * (u_raw[:, :, :-1] + u_raw[:, :, 1:])
            v3d = 0.5 * (v_raw[:, :-1, :] + v_raw[:, 1:, :])
            w_raw = np.asarray(ds.variables["W"][0], dtype=np.float32)
            w_sm = _boxcar_smooth_3d(0.5 * (w_raw[:-1] + w_raw[1:]), k=11)
            levels = (1000, 950, 925, 850, 750, 700, 600, 500, 400, 300, 250, 200, 150, 100)
            for cname, (ci, cj) in city_ij.items():
                p_col = pres[:, ci, cj] / 100.0
                t_col = tc3[:, ci, cj]
                q_col = np.maximum(1e-6, qv[:, ci, cj])
                e_col = (q_col * p_col) / (0.622 + 0.378 * q_col)
                ln_e = np.log(np.maximum(e_col, 0.01) / 6.112)
                td_col = np.minimum((243.5 * ln_e) / np.maximum(17.67 - ln_e, 0.1), t_col)
                u_col = u3d[:, ci, cj] * 1.94384
                v_col = v3d[:, ci, cj] * 1.94384
                tv_col = (t_col + 273.15) * (1.0 + 0.608 * q_col)
                om_col = -10.0 * (pres[:, ci, cj] / (287.04 * np.maximum(tv_col, 150.0))) * 9.80665 * w_sm[:, ci, cj]
                p_sfc = float(p_col[0])
                prof = []
                used_k = set()
                for kk in [0] + [int(np.argmin(np.abs(p_col - pl))) for pl in levels if pl <= p_sfc - 10.0]:
                    if kk in used_k:
                        continue
                    used_k.add(kk)
                    prof.append([
                        int(round(float(p_col[kk]))),
                        round(float(t_col[kk]), 1),
                        round(float(td_col[kk]), 1),
                        int(round(float(u_col[kk]))),
                        int(round(float(v_col[kk]))),
                        round(float(om_col[kk]), 1),
                    ])
                prof.sort(key=lambda r: -r[0])
                snd_out[cname] = prof
        return ir_sim, lr75, dcape, lcl, frzlvl, uh25, wdn, snd_out
    except Exception:
        return ir_sim, z0.copy() + 5.5, z0.copy(), lcl, z0.copy() + 4500.0, uh25, wdn, snd_out


_HOVER_SPECS = {
    "refd_max": (0.0, 75.0, "dBZ", 1),
    "lpi":      (0.0, 220.0, "J/kg", 1),
    "wup":      (0.0, 40.0, "m/s", 1),
    "gust":     (0.0, 120.0, "km/h", 0),
    "rain_acc": (0.0, 150.0, "mm", 1),
    "rain_1h":  (0.0, 80.0, "mm/h", 1),
    "ir_sim":   (-90.0, 26.0, "°C", 1),
    "uh25":     (0.0, 250.0, "m²/s²", 0),
    "wdn":      (0.0, 25.0, "m/s", 1),
    "cape":     (0.0, 4500.0, "J/kg", 0),
    "mucape":   (0.0, 5000.0, "J/kg", 0),
    "mlcin":    (0.0, 500.0, "J/kg", 0),
    "sbcin":    (0.0, 500.0, "J/kg", 0),
    "t2":       (10.0, 45.0, "°C", 1),
    "td2":      (5.0, 30.0, "°C", 1),
    "conv":     (0.0, 25.0, "10⁻⁴/s", 1),
    "graup":    (0.0, 20.0, "kg/m²", 2),
    "shear_03": (0.0, 120.0, "km/h", 0),
    "shear_06": (0.0, 120.0, "km/h", 0),
    "pwat":     (10.0, 75.0, "mm", 1),
    "dthetae":  (0.0, 40.0, "K", 1),
    "t500":     (-18.0, 0.0, "°C", 1),
    "t850":     (5.0, 28.0, "°C", 1),
    "lr75":     (4.0, 10.0, "°C/km", 2),
    "dcape":    (0.0, 2000.0, "J/kg", 0),
    "lcl":      (0.0, 3500.0, "m AGL", 0),
    "frzlvl":   (2500.0, 5500.0, "m MSL", 0),
}


def _boxcar_smooth_3d(arr, k=11):
    """Pure-NumPy 2D boxcar mean (k x k) over (nz, ny, nx) with edge padding."""
    r = k // 2
    p = np.pad(arr.astype(np.float32, copy=False), ((0, 0), (r, r), (r, r)), mode="edge")
    cs = np.cumsum(p, axis=1, dtype=np.float64)
    cs = np.concatenate([np.zeros((cs.shape[0], 1, cs.shape[2]), dtype=np.float64), cs], axis=1)
    sy = cs[:, k:, :] - cs[:, :-k, :]
    cs2 = np.cumsum(sy, axis=2, dtype=np.float64)
    cs2 = np.concatenate([np.zeros((cs2.shape[0], cs2.shape[1], 1), dtype=np.float64), cs2], axis=2)
    return ((cs2[:, :, k:] - cs2[:, :, :-k]) / float(k * k)).astype(np.float32)

_CUBE_PLEVS = np.array([1000, 950, 925, 900, 850, 800, 700, 600, 500, 400, 300, 250, 200, 150, 100], dtype=np.float32)

def _extract_sounding_cube_frame(ds, stride=4):
    """Extract (4, 13, ny_s, nx_s) int16 (x10) T_c, Td_c, U_ms, V_ms on standard pressure levels."""
    pres = (np.asarray(ds.variables["P"][0], dtype=np.float32) + np.asarray(ds.variables["PB"][0], dtype=np.float32))[:, ::stride, ::stride] / 100.0
    th = (np.asarray(ds.variables["T"][0], dtype=np.float32) + 300.0)[:, ::stride, ::stride]
    tk = th * np.power(np.maximum(pres, 1.0) / 1000.0, 0.2854)
    tc = tk - 273.15
    qv = np.maximum(1e-6, np.asarray(ds.variables["QVAPOR"][0], dtype=np.float32)[:, ::stride, ::stride])
    e_hpa = np.maximum(1e-4, qv * pres / (0.622 + qv))
    ln_e = np.log(e_hpa / 6.112)
    tdc = np.minimum(tc, (243.5 * ln_e) / np.maximum(17.67 - ln_e, 0.1))
    u_raw = np.asarray(ds.variables["U"][0], dtype=np.float32)
    v_raw = np.asarray(ds.variables["V"][0], dtype=np.float32)
    u = (0.5 * (u_raw[:, :, :-1] + u_raw[:, :, 1:]))[:, ::stride, ::stride]
    v = (0.5 * (v_raw[:, :-1, :] + v_raw[:, 1:, :]))[:, ::stride, ::stride]
    w_raw = np.asarray(ds.variables["W"][0], dtype=np.float32)
    w_sm = _boxcar_smooth_3d(0.5 * (w_raw[:-1] + w_raw[1:]), k=11)[:, ::stride, ::stride]
    tvk = tk * (1.0 + 0.608 * qv)
    omega = -10.0 * ((pres * 100.0) / (287.04 * np.maximum(tvk, 150.0))) * 9.80665 * w_sm

    nz, ny_s, nx_s = pres.shape
    nl = len(_CUBE_PLEVS)
    out = np.full((5, nl, ny_s, nx_s), -32768, dtype=np.int16)
    p_sfc = pres[0]
    for li, p_tgt in enumerate(_CUBE_PLEVS):
        k = np.argmin(np.abs(pres - p_tgt), axis=0)[None, :, :]
        p_near = np.take_along_axis(pres, k, axis=0)[0]
        valid = (p_tgt <= p_sfc + 15.0) & (np.abs(p_near - p_tgt) <= 85.0)
        for vi, arr in enumerate((tc, tdc, u, v, omega)):
            val = np.take_along_axis(arr, k, axis=0)[0]
            q = np.clip(np.rint(val * 10.0), -32000, 32000).astype(np.int16)
            out[vi, li] = np.where(valid, q, np.int16(-32768))
    return out

def _quantize_hover_u8(arr2d, vmin, vmax, stride=2):
    sub = np.asarray(arr2d[::stride, ::stride], dtype=np.float32)
    bad = ~np.isfinite(sub)
    scaled = np.clip((sub - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    q = np.rint(1.0 + scaled * 254.0).astype(np.uint8)
    q[bad] = 0
    return q

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--init-date", required=True)
    ap.add_argument("--run-hours", type=int, required=True)
    ap.add_argument("--mp-physics", type=int, required=True)
    ap.add_argument("--pbl-physics", type=int, required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.work_dir, "wrfout_d02_*")))
    if not files:
        raise FileNotFoundError(f"Nenhum wrfout_d02_* encontrado em {args.work_dir}")

    t0 = datetime.strptime(args.init_date, "%Y%m%d_%H")

    # Paletas contínuas RGBA com borda suave (Windy / RadarScope HD)
    refd_cmap, refd_norm = _make_rgba_cmap([
        (16.0, (0.00, 0.78, 1.00, 0.00)),
        (20.0, (0.00, 0.83, 1.00, 0.48)),
        (24.0, (0.00, 0.65, 1.00, 0.80)),
        (28.0, (0.00, 0.90, 0.46, 0.88)),
        (34.0, (0.20, 0.88, 0.20, 0.92)),
        (40.0, (0.98, 0.92, 0.18, 0.95)),
        (45.0, (1.00, 0.60, 0.00, 0.96)),
        (50.0, (0.96, 0.20, 0.14, 0.98)),
        (55.0, (0.76, 0.06, 0.16, 0.99)),
        (60.0, (0.88, 0.25, 0.98, 1.00)),
        (66.0, (1.00, 1.00, 1.00, 1.00)),
    ], 16.0, 66.0)

    lpi_cmap, lpi_norm = _make_rgba_cmap([
        (1.0,   (0.99, 0.94, 0.54, 0.00)),
        (2.0,   (0.99, 0.88, 0.28, 0.55)),
        (6.0,   (0.99, 0.70, 0.18, 0.82)),
        (18.0,  (0.98, 0.45, 0.09, 0.92)),
        (45.0,  (0.94, 0.22, 0.22, 0.96)),
        (100.0, (0.85, 0.27, 0.94, 0.99)),
        (220.0, (1.00, 1.00, 1.00, 1.00)),
    ], 1.0, 220.0, gamma=0.4)

    wup_cmap, wup_norm = _make_rgba_cmap([
        (6.5,  (0.99, 0.88, 0.28, 0.00)),
        (8.5,  (0.99, 0.88, 0.28, 0.58)),
        (11.5, (0.98, 0.57, 0.24, 0.85)),
        (15.0, (0.94, 0.27, 0.27, 0.94)),
        (20.0, (0.85, 0.27, 0.94, 0.98)),
        (26.0, (0.66, 0.33, 0.97, 1.00)),
        (34.0, (1.00, 1.00, 1.00, 1.00)),
    ], 6.5, 34.0)

    gust_cmap, gust_norm = _make_rgba_cmap([
        (22.0,  (0.22, 0.74, 0.97, 0.00)),
        (28.0,  (0.22, 0.74, 0.97, 0.52)),
        (38.0,  (0.13, 0.77, 0.37, 0.78)),
        (48.0,  (0.92, 0.70, 0.03, 0.88)),
        (60.0,  (0.98, 0.45, 0.09, 0.94)),
        (75.0,  (0.94, 0.27, 0.27, 0.98)),
        (110.0, (0.66, 0.33, 0.97, 1.00)),
    ], 22.0, 110.0)

    rain_cmap, rain_norm = _make_rgba_cmap([
        (0.5,   (0.22, 0.74, 0.97, 0.00)),
        (2.0,   (0.22, 0.74, 0.97, 0.55)),
        (8.0,   (0.13, 0.80, 0.42, 0.78)),
        (20.0,  (0.98, 0.90, 0.20, 0.88)),
        (40.0,  (0.98, 0.48, 0.10, 0.94)),
        (75.0,  (0.92, 0.16, 0.20, 0.98)),
        (130.0, (0.85, 0.27, 0.94, 1.00)),
    ], 0.5, 130.0, gamma=0.6)

    cape_cmap, cape_norm = _make_rgba_cmap([
        (300.0,  (0.99, 0.94, 0.54, 0.00)),
        (700.0,  (0.99, 0.88, 0.28, 0.48)),
        (1400.0, (0.98, 0.62, 0.16, 0.70)),
        (2200.0, (0.95, 0.32, 0.18, 0.82)),
        (3200.0, (0.85, 0.16, 0.58, 0.90)),
        (4500.0, (0.66, 0.33, 0.97, 0.95)),
    ], 300.0, 4500.0)

    cin_cmap, cin_norm = _make_rgba_cmap([
        (10.0,  (0.56, 0.88, 0.98, 0.00)),
        (25.0,  (0.22, 0.74, 0.97, 0.50)),
        (60.0,  (0.39, 0.40, 0.95, 0.74)),
        (120.0, (0.66, 0.33, 0.97, 0.88)),
        (220.0, (0.86, 0.15, 0.47, 0.96)),
    ], 10.0, 220.0)

    t2_cmap, t2_norm = _make_rgba_cmap([
        (18.0, (0.12, 0.25, 0.69, 0.80)),
        (20.0, (0.01, 0.52, 0.78, 0.80)),
        (22.0, (0.02, 0.71, 0.83, 0.80)),
        (24.0, (0.08, 0.72, 0.65, 0.80)),
        (26.0, (0.13, 0.77, 0.37, 0.80)),
        (28.0, (0.52, 0.80, 0.09, 0.82)),
        (30.0, (0.98, 0.80, 0.08, 0.85)),
        (32.0, (0.96, 0.62, 0.04, 0.88)),
        (34.0, (0.98, 0.45, 0.09, 0.90)),
        (36.0, (0.86, 0.15, 0.15, 0.93)),
        (38.0, (0.60, 0.11, 0.11, 0.96)),
        (40.0, (0.58, 0.20, 0.92, 0.98)),
    ], 18.0, 40.0)

    td2_cmap, td2_norm = _make_rgba_cmap([
        (10.0, (0.62, 0.42, 0.22, 0.76)),
        (15.0, (0.86, 0.78, 0.45, 0.76)),
        (18.5, (0.55, 0.85, 0.45, 0.76)),
        (21.0, (0.12, 0.78, 0.68, 0.78)),
        (23.0, (0.08, 0.58, 0.95, 0.80)),
        (25.5, (0.42, 0.22, 0.92, 0.82)),
    ], 10.0, 25.5)

    conv_cmap, conv_norm = _make_rgba_cmap([
        (1.0,  (0.15, 0.82, 0.95, 0.00)),
        (2.5,  (0.15, 0.82, 0.95, 0.52)),
        (5.0,  (0.15, 0.88, 0.50, 0.78)),
        (8.5,  (0.98, 0.88, 0.20, 0.88)),
        (13.0, (0.98, 0.42, 0.12, 0.95)),
        (18.0, (0.90, 0.22, 0.95, 1.00)),
    ], 1.0, 18.0)

    graup_cmap, graup_norm = _make_rgba_cmap([
        (0.25, (0.35, 0.82, 0.98, 0.00)),
        (0.80, (0.25, 0.78, 0.98, 0.58)),
        (2.00, (0.15, 0.90, 0.55, 0.82)),
        (4.50, (0.98, 0.88, 0.20, 0.92)),
        (8.50, (0.96, 0.24, 0.18, 0.97)),
        (14.0, (0.92, 0.28, 0.98, 1.00)),
    ], 0.25, 14.0, gamma=0.65)

    rain1h_cmap, rain1h_norm = _make_rgba_cmap([
        (0.5,  (0.22, 0.74, 0.97, 0.00)),
        (2.0,  (0.22, 0.74, 0.97, 0.55)),
        (5.0,  (0.13, 0.77, 0.37, 0.78)),
        (12.0, (0.98, 0.80, 0.08, 0.88)),
        (25.0, (0.98, 0.45, 0.09, 0.95)),
        (45.0, (0.94, 0.27, 0.27, 0.98)),
        (70.0, (0.85, 0.27, 0.94, 1.00)),
    ], 0.5, 70.0, gamma=0.70)

    shear_cmap, shear_norm = _make_rgba_cmap([
        (15.0, (0.22, 0.74, 0.97, 0.00)),
        (25.0, (0.22, 0.74, 0.97, 0.50)),
        (40.0, (0.13, 0.77, 0.37, 0.72)),
        (55.0, (0.98, 0.80, 0.08, 0.85)),
        (75.0, (0.98, 0.45, 0.09, 0.93)),
        (95.0, (0.94, 0.27, 0.27, 0.98)),
        (120., (0.85, 0.27, 0.94, 1.00)),
    ], 15.0, 120.0)

    pwat_cmap, pwat_norm = _make_rgba_cmap([
        (20.0, (0.71, 0.45, 0.14, 0.65)),
        (32.0, (0.92, 0.70, 0.03, 0.70)),
        (42.0, (0.53, 0.94, 0.67, 0.75)),
        (50.0, (0.08, 0.72, 0.65, 0.82)),
        (58.0, (0.15, 0.39, 0.92, 0.90)),
        (68.0, (0.58, 0.20, 0.92, 0.96)),
    ], 20.0, 68.0)

    dte_cmap, dte_norm = _make_rgba_cmap([
        (10.0, (0.22, 0.74, 0.97, 0.00)),
        (15.0, (0.98, 0.88, 0.28, 0.58)),
        (20.0, (0.98, 0.57, 0.24, 0.80)),
        (25.0, (0.94, 0.27, 0.27, 0.93)),
        (32.0, (0.85, 0.27, 0.94, 1.00)),
    ], 10.0, 32.0)

    t500_cmap, t500_norm = _make_rgba_cmap([
        (-12.0, (0.58, 0.20, 0.92, 0.92)),
        (-10.0, (0.23, 0.51, 0.96, 0.88)),
        (-8.0,  (0.02, 0.71, 0.83, 0.82)),
        (-6.0,  (0.13, 0.77, 0.37, 0.75)),
        (-4.0,  (0.98, 0.80, 0.08, 0.75)),
        (-2.0,  (0.98, 0.45, 0.09, 0.80)),
    ], -12.0, -2.0)

    t850_cmap, t850_norm = _make_rgba_cmap([
        (10.0, (0.15, 0.39, 0.92, 0.80)),
        (14.0, (0.02, 0.71, 0.83, 0.80)),
        (17.0, (0.13, 0.77, 0.37, 0.80)),
        (20.0, (0.98, 0.80, 0.08, 0.83)),
        (23.0, (0.98, 0.45, 0.09, 0.88)),
        (26.0, (0.86, 0.15, 0.15, 0.92)),
    ], 10.0, 26.0)

    ir_cmap, ir_norm = _make_rgba_cmap([
        (-84.0, (0.96, 0.96, 0.98, 1.00)),
        (-76.0, (0.18, 0.05, 0.24, 0.98)),
        (-68.0, (0.82, 0.10, 0.18, 0.96)),
        (-58.0, (0.98, 0.45, 0.08, 0.92)),
        (-48.0, (0.98, 0.86, 0.16, 0.88)),
        (-40.0, (0.16, 0.78, 0.48, 0.84)),
        (-35.0, (0.16, 0.56, 0.92, 0.80)),
        (-30.0, (0.88, 0.91, 0.95, 0.70)),
        (-15.0, (0.76, 0.80, 0.86, 0.52)),
        (0.0,   (0.64, 0.69, 0.75, 0.32)),
        (10.0,  (0.55, 0.60, 0.66, 0.10)),
        (16.0,  (0.55, 0.60, 0.66, 0.00)),
    ], -84.0, 16.0)

    lr75_cmap, lr75_norm = _make_rgba_cmap([
        (5.4, (0.99, 0.94, 0.54, 0.00)),
        (5.9, (0.99, 0.88, 0.28, 0.55)),
        (6.4, (0.98, 0.57, 0.24, 0.78)),
        (6.9, (0.94, 0.24, 0.22, 0.90)),
        (7.5, (0.85, 0.20, 0.78, 0.96)),
        (8.4, (0.58, 0.20, 0.92, 1.00)),
    ], 5.4, 8.4)

    dcape_cmap, dcape_norm = _make_rgba_cmap([
        (300.0,  (0.22, 0.74, 0.97, 0.00)),
        (500.0,  (0.99, 0.88, 0.28, 0.55)),
        (750.0,  (0.98, 0.57, 0.24, 0.78)),
        (1000.0, (0.94, 0.24, 0.22, 0.92)),
        (1300.0, (0.85, 0.20, 0.78, 0.98)),
        (1650.0, (0.58, 0.20, 0.92, 1.00)),
    ], 300.0, 1650.0)

    lcl_cmap, lcl_norm = _make_rgba_cmap([
        (300.0,  (0.08, 0.58, 0.95, 0.80)),
        (700.0,  (0.08, 0.78, 0.65, 0.78)),
        (1100.0, (0.52, 0.82, 0.22, 0.76)),
        (1500.0, (0.98, 0.80, 0.08, 0.80)),
        (2000.0, (0.98, 0.45, 0.09, 0.86)),
        (2600.0, (0.86, 0.15, 0.15, 0.92)),
    ], 300.0, 2600.0)

    frz_cmap, frz_norm = _make_rgba_cmap([
        (3600.0, (0.58, 0.20, 0.92, 0.92)),
        (3950.0, (0.23, 0.51, 0.96, 0.86)),
        (4250.0, (0.02, 0.71, 0.83, 0.80)),
        (4550.0, (0.13, 0.77, 0.37, 0.75)),
        (4850.0, (0.98, 0.80, 0.08, 0.76)),
        (5150.0, (0.98, 0.45, 0.09, 0.82)),
    ], 3600.0, 5150.0)

    uh_cmap, uh_norm = _make_rgba_cmap([
        (15.0,  (0.22, 0.74, 0.97, 0.00)),
        (25.0,  (0.13, 0.82, 0.45, 0.62)),
        (45.0,  (0.98, 0.84, 0.14, 0.84)),
        (75.0,  (0.98, 0.45, 0.09, 0.94)),
        (110.0, (0.94, 0.18, 0.22, 0.98)),
        (160.0, (0.88, 0.25, 0.98, 1.00)),
    ], 15.0, 160.0)

    wdn_cmap, wdn_norm = _make_rgba_cmap([
        (3.0,  (0.22, 0.74, 0.97, 0.00)),
        (5.0,  (0.22, 0.74, 0.97, 0.58)),
        (7.5,  (0.98, 0.84, 0.14, 0.80)),
        (10.5, (0.98, 0.45, 0.09, 0.92)),
        (14.0, (0.94, 0.18, 0.22, 0.98)),
        (18.0, (0.88, 0.25, 0.98, 1.00)),
    ], 3.0, 18.0)

    with nc.Dataset(files[0]) as d0:
        lats = np.array(d0.variables["XLAT"][0], dtype=np.float32)
        lons = np.array(d0.variables["XLONG"][0], dtype=np.float32)
    bounds = [[float(lats.min()), float(lons.min())], [float(lats.max()), float(lons.max())]]

    city_ij = {
        cname: np.unravel_index(np.argmin((lats - clat) ** 2 + (lons - clon) ** 2), lats.shape)
        for cname, (clat, clon) in CITIES.items()
    }
    reg_masks = {
        rname: (lats >= la0) & (lats <= la1) & (lons >= lo0) & (lons <= lo1)
        for rname, (la0, la1, lo0, lo1) in REGIONS.items()
    }

    frames = []
    cities_out = {c: [] for c in CITIES}
    soundings_out = {c: [] for c in CITIES}
    hover_buf = {k: [] for k in _HOVER_SPECS}
    snd_cube_frames, snd_cube_tags, snd_cube_fhrs, snd_cube_utcs = [], [], [], []
    regions_out = {r: [] for r in REGIONS}
    n_frames = len(files)
    env_stride = 1
    while env_stride < 6 and (8 * n_frames + 19 * ((n_frames + env_stride - 1) // env_stride)) > 940:
        env_stride += 1
    prev_rain = None
    rain_hist = []
    rain_f3 = None
    rain_f6 = None
    spinup = 6.0 if args.run_hours >= 12 else 0.0
    v_refd = np.zeros_like(lats)
    v_wup = np.zeros_like(lats)
    v_lpi = np.zeros_like(lats)
    v_lpi_day = np.zeros_like(lats)
    v_lpi_night = np.zeros_like(lats)
    v_gust = np.zeros_like(lats)
    v_fl = np.zeros_like(lats)

    for idx, fp in enumerate(files):
        with nc.Dataset(fp) as ds:
            utc = _decode_time(ds)
            dt_f = datetime.strptime(utc[:16], "%Y-%m-%d_%H:%M")
            fhr = round((dt_f - t0).total_seconds() / 3600.0, 2)
            z0 = np.zeros_like(lats)
            refd = _get_var(ds, ["REFD_MAX", "REFL_10CM"], z0)
            if refd.ndim == 3:
                refd = np.max(refd, axis=0)
            wup = _get_var(ds, ["W_UP_MAX"], z0)
            lpi = _compute_lpi_yair2010(ds, z0)
            olr = _get_var(ds, ["OLR"], z0 + 280.0)
            u10 = _get_var(ds, ["U10"], z0)
            v10 = _get_var(ds, ["V10"], z0)
            wspd_max = _get_var(ds, ["WSPD10MAX"], np.hypot(u10, v10))
            gust = wspd_max * 3.6
            t2 = _get_var(ds, ["T2"], z0 + 298.15) - 273.15
            rain_tot = _get_var(ds, ["RAINC"], z0) + _get_var(ds, ["RAINNC"], z0)
            rain_step = np.zeros_like(rain_tot) if prev_rain is None else np.maximum(0.0, rain_tot - prev_rain)
            if rain_f3 is None and fhr >= 3.0:
                rain_f3 = rain_tot.copy()
            if rain_f6 is None and fhr >= 6.0:
                rain_f6 = rain_tot.copy()
            rain_disp = np.maximum(0.0, rain_tot - rain_f3) if rain_f3 is not None else rain_tot
            cape, mucape, mlcin, sbcin = _compute_cape_cin_suite(ds, z0)
            td2 = _compute_td2(ds, t2, z0)
            conv = _compute_conv10(u10, v10)
            graup = _compute_graupel_path(ds, z0)
            rain_hist.append((float(fhr), rain_tot.copy()))
            if len(rain_hist) > 4:
                rain_hist = rain_hist[-4:]
            _r_1h_ago = None
            for _fh_prev, _rt_prev in reversed(rain_hist[:-1]):
                if float(fhr) - _fh_prev >= 0.95:
                    _r_1h_ago = _rt_prev
                    break
            if _r_1h_ago is not None:
                rain_1h = np.maximum(0.0, rain_tot - _r_1h_ago)
            elif len(rain_hist) >= 2:
                _dt_h = max(float(fhr) - rain_hist[-2][0], 0.25)
                rain_1h = np.maximum(0.0, rain_step / _dt_h)
            else:
                rain_1h = np.zeros_like(rain_tot)
            shear_03, shear_06, pwat, dthetae, t500, t850 = _compute_env_suite(ds, u10, v10, z0)
            _want_snd = (abs(fhr - round(fhr)) < 0.05)
            ir_sim, lr75, dcape, lcl, frzlvl, uh25, wdn, _frame_snd = _compute_pro_suite(
                ds, t2, td2, olr, z0, city_ij=city_ij, extract_soundings=_want_snd
            )
            if _want_snd:
                try:
                    snd_cube_frames.append(_extract_sounding_cube_frame(ds, stride=4))
                    snd_cube_tags.append(f'f{idx:03d}')
                    snd_cube_fhrs.append(float(fhr))
                    snd_cube_utcs.append(utc)
                except Exception as _ce:
                    print(f'[WARN] sounding cube frame {idx}: {_ce}')
            prev_rain = rain_tot.copy()
            fl = np.maximum(0.0, _get_var(ds, ["IC_FLASHRATE", "ic_flashrate"], z0)) +                  np.maximum(0.0, _get_var(ds, ["CG_FLASHRATE", "cg_flashrate"], z0))

            if fhr >= spinup:
                v_refd = np.maximum(v_refd, refd)
                v_wup = np.maximum(v_wup, wup)
                v_lpi = np.maximum(v_lpi, lpi)
                if dt_f.hour in (15, 16, 17, 18, 19, 20):
                    v_lpi_day = np.maximum(v_lpi_day, lpi)
                elif dt_f.hour in (0, 1, 2, 3, 4, 5, 6, 7, 8):
                    v_lpi_night = np.maximum(v_lpi_night, lpi)
                v_gust = np.maximum(v_gust, gust)
                v_fl = np.maximum(v_fl, fl * 60.0)

        tag = f"f{idx:03d}"
        _save_png(refd,      out_dir / f"refd_max_{tag}.png", refd_cmap,   refd_norm,   16.0)
        _save_png(lpi,       out_dir / f"lpi_{tag}.png",      lpi_cmap,    lpi_norm,    0.08)
        _save_png(wup,       out_dir / f"wup_{tag}.png",      wup_cmap,    wup_norm,    6.5)
        _save_png(gust,      out_dir / f"gust_{tag}.png",     gust_cmap,   gust_norm,   22.0)
        _save_png(rain_disp, out_dir / f"rain_acc_{tag}.png", rain_cmap,   rain_norm,   0.5)
        _save_png(rain_1h,   out_dir / f"rain_1h_{tag}.png",  rain1h_cmap, rain1h_norm, 0.5,  dpi=140)
        _save_png(ir_sim,    out_dir / f"ir_sim_{tag}.png",   ir_cmap,     ir_norm,     None, dpi=140, vmax_mask=16.0)
        _save_png(uh25,      out_dir / f"uh25_{tag}.png",     uh_cmap,     uh_norm,     15.0, dpi=140)
        if (idx % env_stride == 0) or (idx == n_frames - 1):
            _save_png(wdn,      out_dir / f"wdn_{tag}.png",      wdn_cmap,   wdn_norm,   3.0,   dpi=130)
            _save_png(cape,     out_dir / f"cape_{tag}.png",     cape_cmap,  cape_norm,  300.0, dpi=130)
            _save_png(mucape,   out_dir / f"mucape_{tag}.png",   cape_cmap,  cape_norm,  300.0, dpi=130)
            _save_png(mlcin,    out_dir / f"mlcin_{tag}.png",    cin_cmap,   cin_norm,   10.0,  dpi=130)
            _save_png(sbcin,    out_dir / f"sbcin_{tag}.png",    cin_cmap,   cin_norm,   10.0,  dpi=130)
            _save_png(t2,       out_dir / f"t2_{tag}.png",       t2_cmap,    t2_norm,    None,  dpi=130)
            _save_png(td2,      out_dir / f"td2_{tag}.png",      td2_cmap,   td2_norm,   None,  dpi=130)
            _save_png(conv,     out_dir / f"conv_{tag}.png",     conv_cmap,  conv_norm,  1.0,   dpi=140)
            _save_png(graup,    out_dir / f"graup_{tag}.png",    graup_cmap, graup_norm, 0.25,  dpi=140)
            _save_png(shear_03, out_dir / f"shear_03_{tag}.png", shear_cmap, shear_norm, 15.0,  dpi=125)
            _save_png(shear_06, out_dir / f"shear_06_{tag}.png", shear_cmap, shear_norm, 15.0,  dpi=125)
            _save_png(pwat,     out_dir / f"pwat_{tag}.png",     pwat_cmap,  pwat_norm,  None,  dpi=125)
            _save_png(dthetae,  out_dir / f"dthetae_{tag}.png",  dte_cmap,   dte_norm,   10.0,  dpi=125)
            _save_png(t500,     out_dir / f"t500_{tag}.png",     t500_cmap,  t500_norm,  None,  dpi=120)
            _save_png(t850,     out_dir / f"t850_{tag}.png",     t850_cmap,  t850_norm,  None,  dpi=120)
            _save_png(lr75,     out_dir / f"lr75_{tag}.png",     lr75_cmap,  lr75_norm,  5.4,   dpi=125)
            _save_png(dcape,    out_dir / f"dcape_{tag}.png",    dcape_cmap, dcape_norm, 300.0, dpi=125)
            _save_png(lcl,      out_dir / f"lcl_{tag}.png",      lcl_cmap,   lcl_norm,   None,  dpi=125)
            _save_png(frzlvl,   out_dir / f"frzlvl_{tag}.png",   frz_cmap,   frz_norm,   None,  dpi=125)
        frames.append({"fhr": fhr, "utc": utc, "tag": tag})
        _frame_fields = {
            "refd_max": refd, "lpi": lpi, "wup": wup, "gust": gust, "rain_acc": rain_disp,
            "rain_1h": rain_1h, "ir_sim": ir_sim, "uh25": uh25, "wdn": wdn,
            "cape": cape, "mucape": mucape, "mlcin": mlcin, "sbcin": sbcin,
            "t2": t2, "td2": td2, "conv": conv, "graup": graup,
            "shear_03": shear_03, "shear_06": shear_06, "pwat": pwat, "dthetae": dthetae,
            "t500": t500, "t850": t850, "lr75": lr75, "dcape": dcape, "lcl": lcl, "frzlvl": frzlvl,
        }
        for _hk, (_vmin, _vmax, _unit, _dec) in _HOVER_SPECS.items():
            hover_buf[_hk].append(_quantize_hover_u8(_frame_fields[_hk], _vmin, _vmax, stride=2))

        ny, nx = lats.shape
        for cname, (ci, cj) in city_ij.items():
            i0, i1 = max(0, ci - 2), min(ny, ci + 3)
            j0, j1 = max(0, cj - 2), min(nx, cj + 3)
            cities_out[cname].append({
                "fhr": fhr, "utc": utc,
                "refd_max_dbz": round(float(np.max(refd[i0:i1, j0:j1])), 1),
                "w_up_max_ms":  round(float(np.max(wup[i0:i1, j0:j1])), 1),
                "lpi_max_jkg":  round(float(np.max(lpi[i0:i1, j0:j1])), 2),
                "olr_min_wm2":  round(float(np.min(olr[i0:i1, j0:j1])), 1),
                "flash_rate_s": round(float(np.max(fl[i0:i1, j0:j1])), 4),
                "gust_kmh":     round(float(np.max(gust[i0:i1, j0:j1])), 1),
                "rain_1h_mm":   round(float(rain_step[ci, cj]), 1),
                "t2_c":         round(float(t2[ci, cj]), 1),
                "td2_c":        round(float(td2[ci, cj]), 1),
                "mlcape_jkg":   round(float(cape[ci, cj]), 0),
                "mucape_jkg":   round(float(mucape[ci, cj]), 0),
                "mlcin_jkg":    round(float(mlcin[ci, cj]), 0),
                "sbcin_jkg":    round(float(sbcin[ci, cj]), 0),
                "wspd10_kmh":   round(float(np.hypot(u10[ci, cj], v10[ci, cj]) * 3.6), 1),
                "wdir10_deg":   round(float((np.degrees(np.arctan2(-u10[ci, cj], -v10[ci, cj])) + 360.0) % 360.0), 0),
                "ir_min_c":     round(float(np.min(ir_sim[i0:i1, j0:j1])), 1),
                "lr75_ckm":     round(float(lr75[ci, cj]), 2),
                "dcape_jkg":    round(float(dcape[ci, cj]), 0),
                "lcl_m":        round(float(lcl[ci, cj]), 0),
                "frzlvl_m":     round(float(frzlvl[ci, cj]), 0),
                "uh25_m2s2":    round(float(np.max(uh25[i0:i1, j0:j1])), 1),
                "wdn_ms":       round(float(np.max(wdn[i0:i1, j0:j1])), 1),
            })
            if _want_snd and cname in _frame_snd:
                soundings_out[cname].append({"fhr": fhr, "utc": utc, "p_t_td_u_v": _frame_snd[cname]})

        for rname, m in reg_masks.items():
            if not np.any(m):
                continue
            w_reg, lpi_reg = wup[m], lpi[m]
            regions_out[rname].append({
                "fhr": fhr, "utc": utc,
                "refd_max_dbz": round(float(np.max(refd[m])), 1),
                "w_up_max_ms":  round(float(np.max(w_reg)), 1),
                "lpi_max_jkg":  round(float(np.max(lpi_reg)), 2),
                "lpi_cells":    int(np.sum(lpi_reg >= 3.0)),
                "elec_cells":   int(np.sum(w_reg >= 11.0)),
                "olr_min_wm2":  round(float(np.min(olr[m])), 1),
                "flash_rate_s": round(float(np.max(fl[m])), 4),
                "gust_kmh":     round(float(np.max(gust[m])), 1),
                "rain_1h_mm":   round(float(np.max(rain_step[m])), 1),
            })

    rain_base = rain_f6 if (rain_f6 is not None and args.run_hours >= 12) else 0.0
    rain_acc = np.maximum(0.0, prev_rain - rain_base)
    np.savez_compressed(
        out_dir / "verify_grids.npz",
        xlat=lats, xlong=lons,
        max_refd=v_refd, max_wup=v_wup, max_lpi=v_lpi,
        max_lpi_day=v_lpi_day, max_lpi_night=v_lpi_night,
        max_gust=v_gust, max_flash_min=v_fl, total_rain=rain_acc,
    )
    _ftags = [f["tag"] for f in frames]
    for _hk, (_vmin, _vmax, _unit, _dec) in _HOVER_SPECS.items():
        if hover_buf[_hk]:
            _stack = np.stack(hover_buf[_hk], axis=0)
            _hdr = json.dumps({
                "ny": int(_stack.shape[1]), "nx": int(_stack.shape[2]),
                "vmin": _vmin, "vmax": _vmax, "unit": _unit, "dec": _dec,
                "bounds": bounds, "tags": _ftags,
            }).encode("utf-8") + b"\n"
            (out_dir / f"grid_{_hk}.bin").write_bytes(_hdr + _stack.tobytes())
    if snd_cube_frames:
        _sc = np.stack(snd_cube_frames, axis=0)
        np.savez_compressed(
            out_dir / "soundings_cube.npz",
            lats=lats[::4, ::4].astype(np.float32),
            lons=lons[::4, ::4].astype(np.float32),
            plevs=_CUBE_PLEVS.astype(np.int16),
            tags=np.array(snd_cube_tags),
            fhrs=np.array(snd_cube_fhrs, dtype=np.float32),
            utcs=np.array(snd_cube_utcs),
            T=_sc[:, 0], Td=_sc[:, 1], U=_sc[:, 2], V=_sc[:, 3],
                Omega=_sc[:, 4],
        )
    summary = {
        "init_date": args.init_date,
        "run_hours": args.run_hours,
        "mp_physics": args.mp_physics,
        "pbl_physics": args.pbl_physics,
        "has_lpi": True,
        "step_minutes": 30 if len(frames) > args.run_hours + 2 else 60,
        "bounds": bounds,
        "frames": frames,
        "regions_rain_acc": {
            rname: {
                "max_mm": round(float(np.max(rain_acc[m])), 1),
                "mean_mm": round(float(np.mean(rain_acc[m])), 1),
            }
            for rname, m in reg_masks.items() if np.any(m)
        },
        "env_stride": env_stride,
        "regions": regions_out,
        "cities": cities_out,
        "soundings": soundings_out,
        "has_hover_grids": True,
        "has_sounding_cube": bool(snd_cube_frames),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[OK] {len(frames)} quadros Doppler suaves (30m) + LPI calibrado salvos em {out_dir}")


if __name__ == "__main__":
    main()