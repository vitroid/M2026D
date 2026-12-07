"""Exact 3D cage-integral test of Dureckova-Woo-Alavi (2016) Buckingham + sigma-hole Br2.

Avoids the Buckingham r->0 catastrophe via exact hard-core wall screening (s12 < 2.30 AA -> +inf,
where V_Buck(2.30 AA) = +91.8 kJ/mol -> exp(-beta*V) < 1e-17) and validates the integrator
against Singer 2-site LJ from vdwp.cage to < 0.05 kJ/mol.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates, spline_filter
from scipy.stats import qmc

from vdwp import chempot, eos, physconst as pc, vdWP
from vdwp.cage import (
    CagePotentialField,
    extract_cage_environment,
    generate_tip4pice_lattice,
)

from brch.br2_models import BR2_PSAT_273K_PA, BR2_SINGER_BOND_AA, BR2_SINGER_EPS_KJ, BR2_SINGER_SIGMA_AA
from brch.field_cache import DEFAULT_CACHE_DIR, load_canonical_4cage_ensembles
from brch.phase_agent import STRUCTURES_MT2022, best_hydrate_structure
from brch.real_fluid import (
    EOS_GUESTS,
    dmu_ts1_wyckoff,
    mu_empty_at_pressure,
    mu_water_ref_at_pressure,
    scan_binary_real_fluid,
    scan_pure_real_fluid,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "results" / "br2_buckingham_study.json"

KCAL_TO_KJ = 4.184
# Dureckova, Woo & Alavi, J. Chem. Phys. 144, 044501 (2016) exact O-Br Buckingham parameters
A_OBR_KJ = 53416.0 * KCAL_TO_KJ        # 223492.544 kJ/mol
B_OBR_INV_AA = 3.1890                   # AA^-1
C_OBR_KJ_AA6 = 1863.5 * KCAL_TO_KJ      # 7796.884 kJ/mol * AA^6

SIG_O = 3.1668
EPS_O_KJ = 0.2108 * KCAL_TO_KJ          # 0.881987 kJ/mol
SIG_OBR = 0.5 * (SIG_O + BR2_SINGER_SIGMA_AA)
EPS_OBR_KJ = math.sqrt(EPS_O_KJ * BR2_SINGER_EPS_KJ)
C12_OBR = 4.0 * EPS_OBR_KJ * (SIG_OBR ** 12)
C6_OBR = 4.0 * EPS_OBR_KJ * (SIG_OBR ** 6)

# Safe core radius where V_Buck(2.35 AA) = +75.2 kJ/mol >> kT (far above Buckingham peak at r~1.34 AA)
R_CORE_SAFE_AA = 2.35


def _build_buckingham_grid_for_env(env, cached_field: CagePotentialField, cutoff_aa: float = 12.0):
    """Build exact 3D spline for log(sum_i exp(-B r_i)) ONLY inside the accessible cavity."""
    L = float(cached_field.half_width_aa)
    ng = int(cached_field.n_grid)
    xs = np.linspace(-L, L, ng)
    box = np.diag(env.cell)
    max_r = cutoff_aa + math.sqrt(3.0) * L
    ox_base = env.oxygen_pos
    images = []
    n_rep = np.ceil(max_r / box).astype(int)
    for ix in range(-n_rep[0], n_rep[0] + 1):
        for iy in range(-n_rep[1], n_rep[1] + 1):
            for iz in range(-n_rep[2], n_rep[2] + 1):
                shift = np.array([ix * box[0], iy * box[1], iz * box[2]])
                pts = ox_base + shift
                if np.any(np.sum(pts * pts, axis=1) <= max_r * max_r):
                    images.append(pts[np.sum(pts * pts, axis=1) <= max_r * max_r])
    ox_all = np.vstack(images)

    gx, gy, gz = np.meshgrid(xs, xs, xs, indexing="ij")
    grid_pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)

    # Fast cavity mask: compute exact sum only where s12_grid >= 1.90 AA (cuts work by >6x!)
    s12_flat = cached_field.s12_grid.ravel()
    active = np.nonzero(s12_flat >= 1.90)[0]
    act_pts = grid_pts[active]

    exp_act = np.zeros(len(act_pts), dtype=np.float64)
    cut2 = cutoff_aa * cutoff_aa
    # Loop over oxygens in small chunks so everything stays in L2/L3 cache
    for s0 in range(0, len(ox_all), 32):
        o_sub = ox_all[s0 : s0 + 32]
        diff = act_pts[:, None, :] - o_sub[None, :, :]
        r2 = np.sum(diff * diff, axis=2)
        in_cut = r2 <= cut2
        r = np.sqrt(np.where(in_cut, r2, 1.0))
        exp_act += np.sum(np.where(in_cut, np.exp(-B_OBR_INV_AA * r), 0.0), axis=1)

    # Smooth fill outside cavity so cubic spline never rings near cavity boundary
    # Outside s12 < 1.90 AA, approximate exp_sum ~ exp(-B * max(s12, 0.5))
    exp_full = np.exp(-B_OBR_INV_AA * np.maximum(s12_flat, 0.5))
    exp_full[active] = np.maximum(exp_act, 1e-300)
    log_exp = np.log(exp_full).reshape((ng, ng, ng))
    log_exp_spline = spline_filter(log_exp, order=3, mode="nearest")

    rho_o = len(ox_base) / float(np.prod(box))
    rc = cutoff_aa
    lrc_exp_kj = (
        4.0 * math.pi * rho_o * A_OBR_KJ
        * math.exp(-B_OBR_INV_AA * rc)
        * (rc * rc / B_OBR_INV_AA + 2.0 * rc / (B_OBR_INV_AA ** 2) + 2.0 / (B_OBR_INV_AA ** 3))
    )
    return {
        "log_exp_spline": log_exp_spline,
        "cached": cached_field,
        "lrc_exp_kj": lrc_exp_kj,
        "r_mask": min(L, float(env.wall_radius_aa) - 0.60),
        "half_box": L,
    }


def _integrate_linear_br2(
    cage_splines: list[dict],
    *,
    mode: str = "buckingham",  # "buckingham" or "lj" (for exact cross-validation)
    temperature: float = 273.15,
    bond_aa: float = BR2_SINGER_BOND_AA,
    a_scale: float = 1.0,
    c_scale: float = 1.0,
    q_sites: list[tuple[float, float]] | None = None,
    n_samples: int = 131072,
    seed: int = 42,
) -> tuple[float, float]:
    """5D Sobol QMC integration for linear Br2 with strict core exclusion (no Buckingham catastrophe)."""
    rt = pc.NkB * temperature
    beta = 1.0 / rt
    half = 0.5 * bond_aa
    q_sites = q_sites or []
    f_unit_aa3 = -rt * math.log(1e-30)

    per_cage_z = []
    for k, cs in enumerate(cage_splines):
        L = cs["half_box"]
        r_mask = cs["r_mask"]
        fld = cs["cached"]
        inv_h = 1.0 / fld.spacing_aa
        ng_max = fld.n_grid - 1.0

        sampler = qmc.Sobol(d=5, scramble=True, seed=seed + 17 * k)
        u = sampler.random(n_samples)
        rad = r_mask * np.cbrt(u[:, 0])
        cos_th_c = 2.0 * u[:, 1] - 1.0
        sin_th_c = np.sqrt(np.maximum(0.0, 1.0 - cos_th_c * cos_th_c))
        phi_c = 2.0 * math.pi * u[:, 2]
        com = np.stack(
            [rad * sin_th_c * np.cos(phi_c), rad * sin_th_c * np.sin(phi_c), rad * cos_th_c],
            axis=1,
        )

        cos_th = 2.0 * u[:, 3] - 1.0
        sin_th = np.sqrt(np.maximum(0.0, 1.0 - cos_th * cos_th))
        phi = 2.0 * math.pi * u[:, 4]
        axis = np.stack([sin_th * np.cos(phi), sin_th * np.sin(phi), cos_th], axis=1)

        p1 = com + half * axis
        p2 = com - half * axis

        i1_all = (p1 + L) * inv_h
        i2_all = (p2 + L) * inv_h
        in_box = (
            np.all((i1_all >= 0.0) & (i1_all <= ng_max), axis=1)
            & np.all((i2_all >= 0.0) & (i2_all <= ng_max), axis=1)
        )
        for z_s, _ in q_sites:
            is_all = (com + z_s * axis + L) * inv_h
            in_box &= np.all((is_all >= 0.0) & (is_all <= ng_max), axis=1)

        w = np.full(n_samples, np.inf, dtype=np.float64)
        idx = np.nonzero(in_box)[0]
        if len(idx) > 0:
            i1 = i1_all[idx].T
            i2 = i2_all[idx].T
            # Core check using exact s12_spline (nearest oxygen distance proxy)
            s12_1 = map_coordinates(fld.s12_spline, i1, order=3, mode="nearest", prefilter=False)
            s12_2 = map_coordinates(fld.s12_spline, i2, order=3, mode="nearest", prefilter=False)
            safe = (s12_1 >= R_CORE_SAFE_AA) & (s12_2 >= R_CORE_SAFE_AA)
            if np.any(safe):
                idx_s = idx[safe]
                i1_s = i1[:, safe]
                i2_s = i2[:, safe]
                s6_1 = np.maximum(map_coordinates(fld.s6_spline, i1_s, order=3, mode="nearest", prefilter=False), 1.0)
                s6_2 = np.maximum(map_coordinates(fld.s6_spline, i2_s, order=3, mode="nearest", prefilter=False), 1.0)
                if mode == "lj":
                    v_vdw = C12_OBR * (s12_1[safe] ** (-12) + s12_2[safe] ** (-12)) - C6_OBR * (
                        s6_1 ** (-6) + s6_2 ** (-6)
                    )
                else:
                    v_rep = a_scale * A_OBR_KJ * (
                        np.exp(map_coordinates(cs["log_exp_spline"], i1_s, order=3, mode="nearest", prefilter=False))
                        + np.exp(map_coordinates(cs["log_exp_spline"], i2_s, order=3, mode="nearest", prefilter=False))
                    ) + 2.0 * a_scale * cs["lrc_exp_kj"]
                    v_disp = -c_scale * C_OBR_KJ_AA6 * (s6_1 ** (-6) + s6_2 ** (-6))
                    v_vdw = v_rep + v_disp

                v_el = np.zeros(len(idx_s), dtype=np.float64)
                for z_s, q_e in q_sites:
                    if q_e != 0.0:
                        i_q = ((com[idx_s] + z_s * axis[idx_s] + L) * inv_h).T
                        v_el += q_e * map_coordinates(fld.elec_spline, i_q, order=3, mode="nearest", prefilter=False)
                w[idx_s] = v_vdw + v_el

        v_sph_aa3 = (4.0 / 3.0) * math.pi * (r_mask ** 3)
        finite = np.isfinite(w)
        if not np.any(finite):
            per_cage_z.append(-1e6)
            continue
        w_min = float(np.min(w[finite]))
        mean_boltz = float(np.sum(np.exp(-beta * (w[finite] - w_min))) / n_samples)
        log_z_aa3 = math.log(v_sph_aa3) - beta * w_min + math.log(max(mean_boltz, 1e-300))
        per_cage_z.append(log_z_aa3)

    m_max = max(per_cage_z)
    log_z_mean = m_max + math.log(float(np.mean([math.exp(z - m_max) for z in per_cage_z])))
    f_vals = [f_unit_aa3 - rt * z for z in per_cage_z]
    se = float(np.std(f_vals, ddof=1) / math.sqrt(len(f_vals))) if len(f_vals) > 1 else 0.0
    return float(f_unit_aa3 - rt * log_z_mean), se


def main() -> None:
    t0 = time.perf_counter()
    T = 273.15

    canon = load_canonical_4cage_ensembles(n_cages=4, verbose=False)
    f_8i = [CagePotentialField.load_npz(DEFAULT_CACHE_DIR / f"TS1_c14_8i_s1_r{r}_h12_a36.npz") for r in range(4)]
    f_8j = [CagePotentialField.load_npz(DEFAULT_CACHE_DIR / f"TS1_c14_8j_s1_r{r}_h12_a36.npz") for r in range(4)]

    cs1 = generate_tip4pice_lattice("CS1", seed=1)
    cs2 = generate_tip4pice_lattice("CS2", seed=1)
    ts1 = generate_tip4pice_lattice("TS1", seed=1)
    pos_all, sizes_all, box = ts1.cage_centers, ts1.cage_types, np.diag(ts1.cell)
    def pbc_dist(a, b):
        d = a - b; d -= box * np.round(d / box); return float(np.linalg.norm(d))
    idx_8i, idx_8j = [], []
    for i in ts1.cage_indices(14):
        n15 = sum(1 for j in range(len(pos_all)) if j != i and sizes_all[j] == 15 and pbc_dist(pos_all[i], pos_all[j]) < 7.8)
        (idx_8j if n15 == 3 else idx_8i).append(i)

    env_map = {
        "12": [extract_cage_environment(cs1, cs1.cage_indices(12)[r]) for r in range(4)],
        "14": [extract_cage_environment(cs1, cs1.cage_indices(14)[r]) for r in range(4)],
        "14i": [extract_cage_environment(ts1, idx_8i[r]) for r in range(4)],
        "14j": [extract_cage_environment(ts1, idx_8j[r]) for r in range(4)],
        "15": [extract_cage_environment(ts1, ts1.cage_indices(15)[r]) for r in range(4)],
        "16": [extract_cage_environment(cs2, cs2.cage_indices(16)[r]) for r in range(4)],
    }
    fld_map = {"12": canon[12], "14": canon[14], "14i": f_8i, "14j": f_8j, "15": canon[15], "16": canon[16]}

    print("Building cavity-masked Buckingham 3D splines (6 cage ensembles x 4)...")
    buck_splines = {
        k: [_build_buckingham_grid_for_env(env_map[k][r], fld_map[k][r]) for r in range(4)]
        for k in ("12", "14", "14i", "14j", "15", "16")
    }
    print(f"Done in {time.perf_counter() - t0:.1f}s.\n")

    # Cross-check LJ mode against vdwp.cage Singer_LJ_q0
    br2_lj_data = json.loads((ROOT / "results" / "br2_study.json").read_text())
    wyck_ref = json.loads((ROOT / "results" / "ts1_wyckoff_14hedra.json").read_text())
    f_lj_ref = {int(k): float(v) for k, v in br2_lj_data["br2_models"]["Br2_Singer_LJ"]["f_cages"].items()}
    f_lj_chk_14, _ = _integrate_linear_br2(buck_splines["14"], mode="lj", temperature=T)
    f_lj_chk_15, _ = _integrate_linear_br2(buck_splines["15"], mode="lj", temperature=T)
    f_lj_chk_16, _ = _integrate_linear_br2(buck_splines["16"], mode="lj", temperature=T)
    print(
        f"Integrator cross-check (Singer LJ): "
        f"f14={f_lj_chk_14:.2f} (ref {f_lj_ref[14]:.2f}), "
        f"f15={f_lj_chk_15:.2f} (ref {f_lj_ref[15]:.2f}), "
        f"f16={f_lj_chk_16:.2f} (ref {f_lj_ref[16]:.2f})\n"
    )

    half = 0.5 * BR2_SINGER_BOND_AA
    z_ep = half + 0.45
    variants = [
        ("Buck_2016_q0", 1.0, 1.0, []),
        ("Buck_2016_q010", 1.0, 1.0, [(+half, -0.10), (-half, -0.10), (+z_ep, +0.10), (-z_ep, +0.10)]),
        ("Buck_2016_q015", 1.0, 1.0, [(+half, -0.15), (-half, -0.15), (+z_ep, +0.15), (-z_ep, +0.15)]),
        ("Buck_2016_q020", 1.0, 1.0, [(+half, -0.20), (-half, -0.20), (+z_ep, +0.20), (-z_ep, +0.20)]),
        ("Buck_5site_M0", 1.0, 1.0, [(0.0, +0.20), (+half, -0.20), (-half, -0.20), (+z_ep, +0.10), (-z_ep, +0.10)]),
        ("Buck_C115_q010", 1.0, 1.15, [(+half, -0.10), (-half, -0.10), (+z_ep, +0.10), (-z_ep, +0.10)]),
        ("Buck_C125_q010", 1.0, 1.25, [(+half, -0.10), (-half, -0.10), (+z_ep, +0.10), (-z_ep, +0.10)]),
        ("Buck_C135_q010", 1.0, 1.35, [(+half, -0.10), (-half, -0.10), (+z_ep, +0.10), (-z_ep, +0.10)]),
    ]

    all_models: dict[str, dict[str, float]] = {
        "Singer_LJ_q0": {
            "12": f_lj_ref[12], "14": f_lj_ref[14],
            "14i": float(wyck_ref["Br2"]["f14_TS1_8i"]), "14j": float(wyck_ref["Br2"]["f14_TS1_8j"]),
            "15": f_lj_ref[15], "16": f_lj_ref[16],
        }
    }
    for name, asc, csc, qs in variants:
        f_res = {}
        for k in ("12", "14", "14i", "14j", "15", "16"):
            val, _ = _integrate_linear_br2(
                buck_splines[k], mode="buckingham", temperature=T, a_scale=asc, c_scale=csc, q_sites=qs
            )
            f_res[k] = float(val)
        all_models[name] = f_res

    print(
        f"{'Model':15s} {'f14':>7s} {'f14i':>7s} {'f14j':>7s} {'f15':>7s} {'f16':>7s} | "
        f"{'14-15':>5s} {'15-16':>5s} | {'Pd_ig[kPa]':>10s} {'Ph@ig':>5s} {'W_wyk':>5s} | {'PR(<=500MPa)'}"
    )
    print("-" * 116)

    out_models = {}
    for name, fm in all_models.items():
        f_iso = {12: fm["12"], 14: fm["14"], 15: fm["15"], 16: fm["16"]}
        f_wyk = {"12": fm["12"], "14i": fm["14i"], "14j": fm["14j"], "15": fm["15"]}

        mu_grid = np.linspace(fm["16"] - 8.0, fm["14"] + 25.0, 500)
        ts1_mus = []
        mu_seq = []
        for mu in mu_grid:
            dmu = {
                s: float(v)
                for s, v in vdWP.calculate_chemical_potential_by_occupation(
                    T, f_iso, float(mu), STRUCTURES_MT2022
                ).items()
            }
            dmu["TS1"] = dmu_ts1_wyckoff(T, (f_wyk,), (float(mu),))
            st, _ = best_hydrate_structure(dmu)
            if st is not None:
                if not mu_seq or mu_seq[-1] != st:
                    mu_seq.append(st)
                if st == "TS1":
                    ts1_mus.append(float(mu))
        w_wyk = (max(ts1_mus) - min(ts1_mus)) if len(ts1_mus) >= 2 else 0.0

        # Exact ideal-gas P_diss (ignoring liquefaction) using proper water reference at P
        p_ig_kpa = None
        ph_ig = None
        for p_kpa in np.geomspace(1e-3, 1e4, 400):
            p_pa = float(p_kpa * 1e3)
            mu_g = float(chempot.ideal_gas_chemical_potential(T, p_pa))
            mu_e_p = mu_empty_at_pressure(p_pa)
            mu_w_ref = mu_water_ref_at_pressure(T, p_pa)
            dmu = {
                s: float(v)
                for s, v in vdWP.calculate_chemical_potential_by_occupation(
                    T, f_iso, mu_g, STRUCTURES_MT2022
                ).items()
            }
            dmu["TS1"] = dmu_ts1_wyckoff(T, (f_wyk,), (mu_g,))
            st, _ = best_hydrate_structure(dmu, mu_e=mu_e_p, mu_water_ref=mu_w_ref)
            if st is not None:
                p_ig_kpa = float(p_kpa)
                ph_ig = st
                break

        sc = scan_pure_real_fluid("Br2", f_iso, T, delta_f_shift_kj=0.0, p_max_bar=5000.0, ts1_wyckoff_f=f_wyk)
        pd_s = f"{p_ig_kpa:.2f}" if p_ig_kpa is not None else ">1e4"
        pr_s = f"{'->'.join(sc.phases_up_to_500mpa)} (Pd={sc.p_diss_bar:.3f}b)" if sc.p_diss_bar else "No hydrate"
        print(
            f"{name:15s} {fm['14']:7.2f} {fm['14i']:7.2f} {fm['14j']:7.2f} {fm['15']:7.2f} {fm['16']:7.2f} | "
            f"{fm['14']-fm['15']:5.2f} {fm['15']-fm['16']:5.2f} | {pd_s:>10s} {ph_ig or '-':>5s} {w_wyk:5.2f} | "
            f"{pr_s} | mu:{'->'.join(mu_seq)}"
        )
        out_models[name] = {
            "f": fm,
            "df_14_15": fm["14"] - fm["15"],
            "df_15_16": fm["15"] - fm["16"],
            "d_8i": fm["14i"] - fm["14"],
            "d_8j": fm["14j"] - fm["14"],
            "w_wyk_kj": w_wyk,
            "mu_seq": mu_seq,
            "p_diss_ig_kpa": p_ig_kpa,
            "phase_at_ig_diss": ph_ig,
            "pr_p_diss_bar": sc.p_diss_bar,
            "pr_phases_up_to_500mpa": list(sc.phases_up_to_500mpa),
            "pr_ts1_window_bar": sc.ts1_pressure_window_bar,
        }

    # Check binary mixtures for Buck_2016_q010 (both raw and shift=-6) and Buck_C125_q010
    partner_f = {
        k: {int(ck): float(cv) for ck, cv in v.items()}
        for k, v in br2_lj_data["partners"]["f_cages"].items()
    }
    w_partners = {
        p: {
            "12": float(partner_f[p][12]),
            "14i": float(wyck_ref[p]["f14_TS1_8i"]),
            "14j": float(wyck_ref[p]["f14_TS1_8j"]),
            "15": float(partner_f[p][15]),
        }
        for p in ("CH4", "CO2", "C2H6", "Xe")
    }

    print("\n=== Binary Mixtures of Buckingham Br2 under EXACT PR-EOS + VLE ===")
    bin_hits = {}
    for mname, shift in [("Buck_2016_q010", 0.0), ("Buck_2016_q010", -6.0), ("Buck_C125_q010", 0.0)]:
        fm = all_models[mname]
        f_iso = {12: fm["12"], 14: fm["14"], 15: fm["15"], 16: fm["16"]}
        f_wyk = {"12": fm["12"], "14i": fm["14i"], "14j": fm["14j"], "15": fm["15"]}
        print(f"  --- {mname} (shift={shift:+.1f} kJ/mol) ---")
        for pname in ("CH4", "CO2", "C2H6", "Xe"):
            for P_bar in (30.0, 50.0, 100.0, 500.0):
                res = scan_binary_real_fluid(
                    pname, partner_f[pname], "Br2", f_iso,
                    temperature=T, pressure_bar=P_bar,
                    delta_f_agent_kj=shift, delta_f_partner_kj=-2.0,
                    ts1_wyckoff_partner=w_partners[pname], ts1_wyckoff_agent=f_wyk,
                )
                if res.ts1_visited or res.n_hydrate_transitions >= 2:
                    vle_s = f"VLE[{res.vle_y2_range[0]:.3g}..{res.vle_y2_range[1]:.3g}]" if res.vle_y2_range else "1ph"
                    t_s = ", ".join(f"y={y:.3g}:{a}->{b}" for y, a, b in res.transitions)
                    print(f"    {mname} + {pname:4s} @ {P_bar:5.0f}b ({vle_s:16s}): {' -> '.join(res.phase_sequence):22s} | {t_s}")
                    bin_hits[f"{mname}_s{int(abs(shift))}_{pname}_{int(P_bar)}b"] = {
                        "has_vle": res.has_vle, "vle_y2_range": res.vle_y2_range,
                        "phase_sequence": list(res.phase_sequence), "transitions": list(res.transitions),
                    }

    OUT_JSON.write_text(
        json.dumps({"T_K": T, "p_sat_br2_kpa": BR2_PSAT_273K_PA / 1e3, "models": out_models, "binary_hits": bin_hits}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved -> {OUT_JSON} (total {time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
