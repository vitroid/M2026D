"""Comprehensive statistical uncertainty, thermodynamic sensitivity, and TS-I geometry checks.

Implements Step 2-1 and Step 2-4 of REVISION_PLAN.md:
  1. M=4 proton-disorder standard errors & inter-ensemble Monte Carlo propagation
     (comparing low_tc_screening vs temperature_dependence/forcefield_and_deltaf_study).
  2. Empty-hydrate chemical potential sensitivity: delta(mu_e^{TS-I} - mu_e^{CS-I}) = +/- 0.02 kJ/mol H2O.
  3. Single-cage perturbation: shifting f_{14j} alone by +/- 0.5 kJ/mol.
  4. Peng--Robinson binary interaction parameter sensitivity: k_ij in {-0.05, 0.0, +0.05, +0.10}.
  5. GenIce TS-I (8i/8j) & CS-I(14) cage geometry comparison with Udachin et al. (1997).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from vdwp import chempot, crystals, eos, physconst as pc
from vdwp.cage import extract_cage_environment, generate_tip4pice_lattice

from brch.low_tc_library import build_low_tc_library
from brch.phase_agent import best_hydrate_structure
from brch.real_fluid import (
    EOS_GUESTS,
    compute_binary_fluid_curve_accurate,
    compute_binary_vle_dome,
    mu_empty_at_pressure,
    mu_water_ref_at_pressure,
)

ROOT = Path(__file__).resolve().parents[1]
LOW_TC_JSON = ROOT / "results" / "low_tc_screening.json"
TEMP_DEP_JSON = ROOT / "results" / "temperature_dependence.json"
FF_JSON = ROOT / "results" / "forcefield_and_deltaf_study.json"
OUT_JSON = ROOT / "results" / "sensitivity_checks.json"

FULL_CAGES = {
    "CS1": (46.0, (("CS1_12", 2.0), ("CS1_14", 6.0))),
    "CS2": (136.0, (("CS2_12", 16.0), ("CS2_16", 8.0))),
    "TS1": (
        172.0,
        (("TS1_12a", 8.0), ("TS1_12b", 2.0), ("TS1_14i", 8.0), ("TS1_14j", 8.0), ("TS1_15", 4.0)),
    ),
    "HS1": (80.0, (("CS1_12", 6.0), ("CS1_14", 4.0), ("TS1_15", 4.0))),
}

FLAGSHIPS = [
    ("CH3CF3", "CO2"),
    ("CH3CF3", "C2H6"),
    ("CF3Cl", "C2H6"),
]

EXP_PDISS_273K_BAR = {
    "CO2": 12.56,
    "C2H6": 5.20,
    "CH3CF3": 0.841,
    "CF3Cl": 3.50,
    "cC3H6": 0.65,
}


def _dmu_struct(
    temperature: float,
    nw: float,
    cage_counts: tuple[tuple[str, float], ...],
    guests_f: tuple[dict[str, float], ...],
    guests_mu: tuple[float, ...],
) -> float:
    rt = pc.NkB * temperature
    beta = 1.0 / rt
    total = 0.0
    for key, cnt in cage_counts:
        exps = [beta * (mu - f[key]) for f, mu in zip(guests_f, guests_mu, strict=True)]
        m = max(0.0, *exps)
        val = m + math.log(math.exp(-m) + sum(math.exp(e - m) for e in exps))
        total += cnt * val
    return float(-rt * total / nw)


def compute_w_wyk(
    f_map: dict[str, float],
    temperature: float = 273.15,
    dmu_e_ts1_shift: float = 0.0,
    n_mu: int = 800,
) -> float:
    """Intrinsic 9-cage Wyckoff TS-I window width W_wyk [kJ/mol] in mu-space at 5 MPa reference."""
    mu_e = dict(crystals.mu_e)
    mu_e["TS1"] = float(mu_e["TS1"]) + dmu_e_ts1_shift
    mu_grid = np.linspace(f_map["CS2_16"] - 8.0, f_map["CS1_14"] + 25.0, n_mu)
    ts1_mus: list[float] = []
    for mu in mu_grid:
        dmu = {
            s: _dmu_struct(temperature, nw, cc, (f_map,), (float(mu),))
            for s, (nw, cc) in FULL_CAGES.items()
        }
        st, _ = best_hydrate_structure(dmu, mu_e=mu_e, mu_water_ref=None)
        if st == "TS1":
            ts1_mus.append(float(mu))
    return (max(ts1_mus) - min(ts1_mus)) if len(ts1_mus) >= 2 else 0.0


def solve_anchor_273(
    guest: str,
    p_diss_exp_bar: float,
    f_base: dict[str, float],
    temperature: float = 273.15,
    dmu_e_ts1_shift: float = 0.0,
) -> float:
    p_pa = p_diss_exp_bar * 1e5
    fug, _, _ = eos.pr_eos_pure(temperature, p_pa, EOS_GUESTS[guest])
    mu = float(chempot.ideal_gas_chemical_potential(temperature, fug))
    mu_e = mu_empty_at_pressure(p_pa)
    mu_e["TS1"] += dmu_e_ts1_shift
    mu_w = mu_water_ref_at_pressure(temperature, p_pa)

    def gap(df: float) -> float:
        f = {k: v + df for k, v in f_base.items()}
        dmu = {s: _dmu_struct(temperature, nw, cc, (f,), (mu,)) for s, (nw, cc) in FULL_CAGES.items()}
        _, best_mu = best_hydrate_structure(dmu, mu_e=mu_e, mu_water_ref=None)
        return float(best_mu - mu_w)

    return float(brentq(gap, -15.0, 5.0, xtol=1e-8))


def eval_binary_metrics(
    partner: str,
    agent: str,
    f_partner: dict[str, float],
    f_agent: dict[str, float],
    df_partner: float,
    df_agent: float,
    *,
    temperature: float = 273.15,
    kij: float = 0.0,
    dmu_e_ts1_shift: float = 0.0,
    compute_onset: bool = True,
) -> dict:
    """Compute VLE ceiling, refined single-phase TS-I onset [bar], and 100/200/500 bar TS-I widths."""
    g1, g2 = EOS_GUESTS[partner], EOS_GUESTS[agent]
    kmat = np.array([[0.0, kij], [kij, 0.0]], dtype=np.float64)
    f1 = {k: v + df_partner for k, v in f_partner.items()}
    f2 = {k: v + df_agent for k, v in f_agent.items()}

    vle_max_p = 0.0
    if compute_onset:
        vle_ps, _, _ = compute_binary_vle_dome(
            temperature, (g1, g2), p_min_bar=1.0, p_max_bar=1500.0, kij=kmat
        )
        vle_max_p = float(max(vle_ps)) if vle_ps else 0.0

    def _isobar_width(p_bar: float, n_pts: int = 200) -> tuple[float, bool]:
        p_pa = p_bar * 1e5
        curve, vle = compute_binary_fluid_curve_accurate(
            temperature, p_pa, (g1, g2), use_eos=True, kij=kmat, n_pts=n_pts
        )
        mu_e_p = mu_empty_at_pressure(p_pa)
        mu_e_p["TS1"] += dmu_e_ts1_shift
        mu_w_ref = mu_water_ref_at_pressure(temperature, p_pa)
        order = np.argsort(curve.y2)
        ts1_ys: list[float] = []
        for idx in order:
            f1_pa, f2_pa = float(curve.f1[idx]), float(curve.f2[idx])
            if f2_pa <= 0.0:
                mu1 = float(chempot.ideal_gas_chemical_potential(temperature, f1_pa))
                dmu = {s: _dmu_struct(temperature, nw, cc, (f1,), (mu1,)) for s, (nw, cc) in FULL_CAGES.items()}
            elif f1_pa <= 0.0:
                mu2 = float(chempot.ideal_gas_chemical_potential(temperature, f2_pa))
                dmu = {s: _dmu_struct(temperature, nw, cc, (f2,), (mu2,)) for s, (nw, cc) in FULL_CAGES.items()}
            else:
                mu1 = float(chempot.ideal_gas_chemical_potential(temperature, f1_pa))
                mu2 = float(chempot.ideal_gas_chemical_potential(temperature, f2_pa))
                dmu = {s: _dmu_struct(temperature, nw, cc, (f1, f2), (mu1, mu2)) for s, (nw, cc) in FULL_CAGES.items()}
            st, _ = best_hydrate_structure(dmu, mu_e=mu_e_p, mu_water_ref=mu_w_ref)
            if st == "TS1":
                ts1_ys.append(float(curve.y2[idx]))
        w = (max(ts1_ys) - min(ts1_ys)) if len(ts1_ys) >= 2 else 0.0
        return w, (vle is not None)

    onset_bar: float | None = None
    if compute_onset:
        # Match Step 1 scan grid and refine near onset
        p_scan = np.unique(
            np.concatenate([
                np.linspace(max(10.0, vle_max_p + 0.1), min(100.0, max(10.0, vle_max_p + 40.0)), 60),
                np.geomspace(10.0, 1500.0, 120),
            ])
        )
        for p_bar in p_scan:
            if float(p_bar) <= vle_max_p + 1e-4:
                continue
            w, has_vle = _isobar_width(float(p_bar), n_pts=160)
            if (not has_vle) and w > 0.005:
                onset_bar = float(p_bar)
                break

    widths = {}
    for p_bar in (100.0, 200.0, 500.0):
        w, _ = _isobar_width(p_bar, n_pts=200)
        widths[f"{int(p_bar)}bar_pct"] = round(100.0 * w, 2)

    return {
        "vle_max_bar": round(vle_max_p, 2),
        "onset_1ph_bar": round(onset_bar, 2) if onset_bar is not None else None,
        "widths_pct": widths,
    }


def _f_from_lowtc(rec: dict) -> dict[str, float]:
    f = rec["f"]
    return {
        "CS1_12": float(f["12"]),
        "CS2_12": float(f["12"]),
        "TS1_12a": float(f["12"]),
        "TS1_12b": float(f["12"]),
        "CS1_14": float(f["14"]),
        "TS1_14i": float(f["14i"]),
        "TS1_14j": float(f["14j"]),
        "TS1_15": float(f["15"]),
        "CS2_16": float(f["16"]),
    }


def _se_from_lowtc(rec: dict) -> dict[str, float]:
    se = rec["se"]
    return {
        "CS1_12": float(se["12"]),
        "CS2_12": float(se["12"]),
        "TS1_12a": float(se["12"]),
        "TS1_12b": float(se["12"]),
        "CS1_14": float(se["14"]),
        "TS1_14i": float(se["14i"]),
        "TS1_14j": float(se["14j"]),
        "TS1_15": float(se["15"]),
        "CS2_16": float(se["16"]),
    }


def check_ts1_geometry_vs_udachin() -> dict:
    """Inspect GenIce TIP4P/Ice TS-I (8i/8j) & CS-I(14) geometry vs Udachin et al. (1997)."""
    cs1 = generate_tip4pice_lattice("CS1", seed=1)
    ts1 = generate_tip4pice_lattice("TS1", seed=1)

    def _cell_dims(lat) -> list[float]:
        cell = np.asarray(lat.cell, dtype=float)
        if cell.ndim == 2:
            return [float(np.linalg.norm(cell[i])) for i in range(3)]
        return [float(x) for x in cell]

    def _cage_stats(lat, ctype: int) -> list[dict]:
        rows = []
        for idx in lat.cage_indices(ctype):
            env = extract_cage_environment(lat, idx)
            o_pos = np.asarray(env.oxygen_pos, dtype=float)
            dists = np.linalg.norm(o_pos, axis=1)
            n_wall = 24 if ctype == 14 else (26 if ctype == 15 else 20)
            wall_idx = np.argsort(dists)[:n_wall]
            wall = o_pos[wall_idx]
            r_wall = dists[wall_idx]
            cov = (wall.T @ wall) / len(wall)
            eigvals = np.sort(np.linalg.eigvalsh(cov))
            semi_rms = np.sqrt(eigvals)
            r_xy = np.sqrt(wall[:, 0] ** 2 + wall[:, 1] ** 2)
            r_z = np.abs(wall[:, 2])
            rows.append({
                "cage_idx": int(idx),
                "r_mean": float(np.mean(r_wall)),
                "r_q25": float(np.percentile(r_wall, 25)),
                "r_min": float(np.min(r_wall)),
                "r_max": float(np.max(r_wall)),
                "r_std": float(np.std(r_wall)),
                "semi_rms": [float(x) for x in semi_rms],
                "aspect_max_min": float(semi_rms[-1] / semi_rms[0]),
                "max_abs_z": float(np.max(r_z)),
                "max_r_xy": float(np.max(r_xy)),
            })
        return rows

    cs1_14 = _cage_stats(cs1, 14)
    ts1_14 = _cage_stats(ts1, 14)
    q25_med = float(np.median([x["r_q25"] for x in ts1_14]))
    grp_8i = [x for x in ts1_14 if x["r_q25"] < q25_med]
    grp_8j = [x for x in ts1_14 if x["r_q25"] >= q25_med]

    ts1_box = _cell_dims(ts1)
    cs1_box = _cell_dims(cs1)
    n_ts1_w = int(ts1.n_waters)
    n_cs1_w = int(cs1.n_waters)
    # Unit-cell parameters (TS1 has 172 H2O/unit cell; check replication factors along a,b,c)
    rep_ts1 = round(n_ts1_w / 172)
    # For TS1 supercell in GenIce (typically 1x1x2 or 2x2x2): infer per-unit-cell a, c
    a_est, b_est, c_est = ts1_box
    while a_est > 30.0:
        a_est /= 2.0
    while b_est > 30.0:
        b_est /= 2.0
    while c_est > 18.0:
        c_est /= 2.0

    def _summarize(lst: list[dict]) -> dict:
        return {
            "count": len(lst),
            "r_mean_AA": round(float(np.mean([x["r_mean"] for x in lst])), 4),
            "r_q25_AA": round(float(np.mean([x["r_q25"] for x in lst])), 4),
            "r_min_AA": round(float(np.mean([x["r_min"] for x in lst])), 4),
            "r_max_AA": round(float(np.mean([x["r_max"] for x in lst])), 4),
            "aspect_max_min": round(float(np.mean([x["aspect_max_min"] for x in lst])), 4),
            "semi_rms_AA": [round(float(np.mean([x["semi_rms"][k] for x in lst])), 4) for k in range(3)],
            "max_abs_z_AA": round(float(np.mean([x["max_abs_z"] for x in lst])), 4),
            "max_r_xy_AA": round(float(np.mean([x["max_r_xy"] for x in lst])), 4),
        }

    # Udachin et al. (1997) JACS 119, 11481-11486: a = 23.04 AA, c = 12.07 AA (P4_2/mnm, 172 H2O)
    udachin = {
        "a_AA": 23.04,
        "c_AA": 12.07,
        "c_over_a": round(12.07 / 23.04, 4),
        "vol_per_H2O_AA3": round((23.04**2 * 12.07) / 172.0, 3),
    }
    genice_ts1_uc = {
        "a_AA": round(a_est, 4),
        "b_AA": round(b_est, 4),
        "c_AA": round(c_est, 4),
        "c_over_a": round(c_est / a_est, 4),
        "vol_per_H2O_AA3": round(float(ts1.volume_aa3) / n_ts1_w, 3),
    }

    return {
        "n_cs1_waters": n_cs1_w,
        "cs1_box_AA": cs1_box,
        "n_ts1_waters": n_ts1_w,
        "ts1_box_AA": ts1_box,
        "genice_tip4pice_TS1_unitcell": genice_ts1_uc,
        "udachin_1997_Br2_TS1": udachin,
        "CS1_14_summary": _summarize(cs1_14),
        "TS1_14_8i_summary": _summarize(grp_8i),
        "TS1_14_8j_summary": _summarize(grp_8j),
    }


def main() -> None:
    T = 273.15
    for e in build_low_tc_library():
        EOS_GUESTS[e.code] = e.to_eos_guest()

    temp_dep = json.loads(TEMP_DEP_JSON.read_text(encoding="utf-8"))
    low_tc = {r["code"]: r for r in json.loads(LOW_TC_JSON.read_text(encoding="utf-8"))["records"]}
    ff_data = json.loads(FF_JSON.read_text(encoding="utf-8"))

    # Unified 9-cage baseline at 273.15 K
    f273: dict[str, dict[str, float]] = {
        g: {k: float(v) for k, v in m["f_by_T"]["273.15"].items()}
        for g, m in temp_dep["molecules"].items()
    }
    se273: dict[str, dict[str, float]] = {
        g: {k: float(v) for k, v in m["se_by_T"]["273.15"].items()}
        for g, m in temp_dep["molecules"].items()
    }
    # Add CH2FCF3 from low_tc_screening for W_wyk sensitivity checks
    f273["CH2FCF3"] = _f_from_lowtc(low_tc["CH2FCF3"])
    se273["CH2FCF3"] = _se_from_lowtc(low_tc["CH2FCF3"])

    anchors = {g: float(temp_dep["anchors_273K"][g]["delta_f_kj"]) for g in EXP_PDISS_273K_BAR}

    # ------------------------------------------------------------------
    # 1. M=4 statistical uncertainty & inter-ensemble spread
    # ------------------------------------------------------------------
    print("=== 1. M=4 Proton-Disorder Statistical Uncertainty & Inter-Ensemble Spread ===")
    rng = np.random.default_rng(20261211)
    mc_w_wyk: dict[str, dict] = {}
    for g in ("CH3CF3", "CF3Cl", "cC3H6", "CH2FCF3"):
        f_base = f273[g]
        se_base = se273[g]
        w_nom = compute_w_wyk(f_base, T)
        draws = []
        for _ in range(400):
            f_draw = {k: f_base[k] + float(rng.normal(0.0, se_base[k])) for k in f_base}
            draws.append(compute_w_wyk(f_draw, T, n_mu=400))
        arr = np.array(draws)
        w_lowtc = float(low_tc[g]["wyk_ts1_width_kj"])
        # Also pull forcefield_and_deltaf_study OPLS value if present
        w_ff = None
        if g in ff_data.get("forcefields", {}):
            w_ff = ff_data["forcefields"][g].get("OPLS-AA", {}).get("W_wyk_kj")
        mc_w_wyk[g] = {
            "W_wyk_9cage_nominal_kj": round(w_nom, 2),
            "W_wyk_lowtc_table1_kj": round(w_lowtc, 2),
            "W_wyk_ff_opls_kj": round(float(w_ff), 2) if w_ff is not None else None,
            "inter_ensemble_diff_kj": round(w_nom - w_lowtc, 2),
            "mc_mean_kj": round(float(np.mean(arr)), 2),
            "mc_std_kj": round(float(np.std(arr, ddof=1)), 2),
            "mc_p05_p95_kj": [round(float(np.percentile(arr, 5)), 2), round(float(np.percentile(arr, 95)), 2)],
            "frac_positive_W": round(float(np.mean(arr > 0.0)), 4),
            "cage_se_kj": {k: round(se_base[k], 3) for k in ("CS1_14", "TS1_14i", "TS1_14j", "TS1_15", "CS2_16")},
        }
        print(
            f"  {g:8s}: W_9cage={w_nom:5.2f}, W_Table1={w_lowtc:5.2f} (diff={w_nom - w_lowtc:+5.2f}), "
            f"MC mean={np.mean(arr):5.2f} +/- {np.std(arr, ddof=1):4.2f} kJ/mol, "
            f"P(W>0)={100*np.mean(arr>0):.1f}%"
        )

    # Propagate M=4 SE into binary 100 bar & 200 bar TS-I widths (100 MC draws with re-anchoring; precomputed EOS curves!)
    print("\n  Binary 100/200 bar TS-I width MC uncertainty (N=100 draws with pure-P_diss re-anchoring):")
    mc_binary: dict[str, dict] = {}
    for agent, partner in FLAGSHIPS:
        g1, g2 = EOS_GUESTS[partner], EOS_GUESTS[agent]
        kmat = np.zeros((2, 2), dtype=np.float64)
        cached_curves = {}
        for p_bar in (100.0, 200.0):
            p_pa = p_bar * 1e5
            curve, _ = compute_binary_fluid_curve_accurate(T, p_pa, (g1, g2), use_eos=True, kij=kmat, n_pts=200)
            order = np.argsort(curve.y2)
            mu1s = [float(chempot.ideal_gas_chemical_potential(T, float(curve.f1[i]))) if curve.f1[i] > 0 else None for i in order]
            mu2s = [float(chempot.ideal_gas_chemical_potential(T, float(curve.f2[i]))) if curve.f2[i] > 0 else None for i in order]
            cached_curves[p_bar] = (curve.y2[order], mu1s, mu2s, mu_empty_at_pressure(p_pa), mu_water_ref_at_pressure(T, p_pa))

        w100_list, w200_list = [], []
        for _ in range(100):
            fa_d = {k: f273[agent][k] + float(rng.normal(0.0, se273[agent][k])) for k in f273[agent]}
            fp_d = {k: f273[partner][k] + float(rng.normal(0.0, se273[partner][k])) for k in f273[partner]}
            dfa_d = solve_anchor_273(agent, EXP_PDISS_273K_BAR[agent], fa_d, T)
            dfp_d = solve_anchor_273(partner, EXP_PDISS_273K_BAR[partner], fp_d, T)
            f1 = {k: v + dfp_d for k, v in fp_d.items()}
            f2 = {k: v + dfa_d for k, v in fa_d.items()}
            for p_bar, target_list in ((100.0, w100_list), (200.0, w200_list)):
                ys, mu1s, mu2s, mu_e_p, mu_w_ref = cached_curves[p_bar]
                ts1_ys = []
                for y, m1, m2 in zip(ys, mu1s, mu2s):
                    if m2 is None:
                        dmu = {s: _dmu_struct(T, nw, cc, (f1,), (m1,)) for s, (nw, cc) in FULL_CAGES.items()}
                    elif m1 is None:
                        dmu = {s: _dmu_struct(T, nw, cc, (f2,), (m2,)) for s, (nw, cc) in FULL_CAGES.items()}
                    else:
                        dmu = {s: _dmu_struct(T, nw, cc, (f1, f2), (m1, m2)) for s, (nw, cc) in FULL_CAGES.items()}
                    st, _ = best_hydrate_structure(dmu, mu_e=mu_e_p, mu_water_ref=mu_w_ref)
                    if st == "TS1":
                        ts1_ys.append(float(y))
                target_list.append(100.0 * (max(ts1_ys) - min(ts1_ys)) if len(ts1_ys) >= 2 else 0.0)
        a100, a200 = np.array(w100_list), np.array(w200_list)
        key = f"{agent}_{partner}"
        mc_binary[key] = {
            "100bar_mean_pct": round(float(np.mean(a100)), 1),
            "100bar_std_pct": round(float(np.std(a100, ddof=1)), 1),
            "100bar_frac_pos": round(float(np.mean(a100 > 0.0)), 3),
            "200bar_mean_pct": round(float(np.mean(a200)), 1),
            "200bar_std_pct": round(float(np.std(a200, ddof=1)), 1),
            "200bar_frac_pos": round(float(np.mean(a200 > 0.0)), 3),
        }
        print(
            f"    {key:14s}: 100 bar = {np.mean(a100):4.1f} +/- {np.std(a100, ddof=1):3.1f}% "
            f"(P>0: {100*np.mean(a100>0):.0f}%) | 200 bar = {np.mean(a200):4.1f} +/- {np.std(a200, ddof=1):3.1f}% "
            f"(P>0: {100*np.mean(a200>0):.0f}%)"
        )

    # ------------------------------------------------------------------
    # 2. Empty-hydrate chemical potential sensitivity: delta(mu_e^{TS-I}) = +/- 0.02 kJ/mol H2O
    # ------------------------------------------------------------------
    print("\n=== 2. Empty-Hydrate mu_e^{TS-I} Sensitivity (+/- 0.02 kJ/mol H2O) ===")
    mu_e_sens: dict[str, dict] = {}
    for shift in (-0.02, 0.0, +0.02):
        skey = f"{shift:+.2f}"
        w_dict = {g: round(compute_w_wyk(f273[g], T, dmu_e_ts1_shift=shift), 2) for g in ("CH3CF3", "CF3Cl", "cC3H6", "CH2FCF3")}
        bin_dict = {}
        for agent, partner in FLAGSHIPS:
            dfa = solve_anchor_273(agent, EXP_PDISS_273K_BAR[agent], f273[agent], T, dmu_e_ts1_shift=shift)
            dfp = solve_anchor_273(partner, EXP_PDISS_273K_BAR[partner], f273[partner], T, dmu_e_ts1_shift=shift)
            bin_dict[f"{agent}_{partner}"] = eval_binary_metrics(
                partner, agent, f273[partner], f273[agent], dfp, dfa,
                temperature=T, dmu_e_ts1_shift=shift,
            )
        mu_e_sens[skey] = {"W_wyk_kj": w_dict, "binary": bin_dict}
        print(f"  dmu_e(TS1) = {shift:+.2f} kJ/mol H2O | W_wyk = {w_dict}")
        for sk, bm in bin_dict.items():
            print(f"    {sk:14s}: onset={bm['onset_1ph_bar']} bar | widths={bm['widths_pct']}")

    # ------------------------------------------------------------------
    # 3. Single-cage perturbation: f_{14j} alone shifted by +/- 0.5 kJ/mol
    # ------------------------------------------------------------------
    print("\n=== 3. Single-Cage Perturbation: f_{14j} +/- 0.5 kJ/mol ===")
    f14j_sens: dict[str, dict] = {}
    for df14j in (-0.5, 0.0, +0.5):
        skey = f"{df14j:+.1f}"
        w_dict = {}
        for g in ("CH3CF3", "CF3Cl", "cC3H6", "CH2FCF3"):
            fp = dict(f273[g])
            fp["TS1_14j"] += df14j
            w_dict[g] = round(compute_w_wyk(fp, T), 2)
        bin_dict = {}
        for agent, partner in FLAGSHIPS:
            fa = dict(f273[agent])
            fa["TS1_14j"] += df14j
            bin_dict[f"{agent}_{partner}"] = eval_binary_metrics(
                partner, agent, f273[partner], fa, anchors[partner], anchors[agent], temperature=T
            )
        f14j_sens[skey] = {"W_wyk_kj": w_dict, "binary": bin_dict}
        print(f"  df_14j = {df14j:+.1f} kJ/mol | W_wyk = {w_dict}")
        for sk, bm in bin_dict.items():
            print(f"    {sk:14s}: onset={bm['onset_1ph_bar']} bar | widths={bm['widths_pct']}")

    # ------------------------------------------------------------------
    # 4. PR-EOS binary interaction parameter k_ij sensitivity
    # ------------------------------------------------------------------
    print("\n=== 4. PR-EOS Binary Interaction Parameter k_ij Sensitivity ===")
    kij_sens: dict[str, dict] = {}
    for kij in (-0.05, 0.0, +0.05, +0.10):
        kkey = f"{kij:+.2f}"
        bin_dict = {}
        for agent, partner in FLAGSHIPS:
            bin_dict[f"{agent}_{partner}"] = eval_binary_metrics(
                partner, agent, f273[partner], f273[agent], anchors[partner], anchors[agent],
                temperature=T, kij=kij,
            )
        kij_sens[kkey] = bin_dict
        print(f"  k_ij = {kij:+.2f}:")
        for sk, bm in bin_dict.items():
            print(
                f"    {sk:14s}: VLE<={bm['vle_max_bar']:5.1f} bar | onset={bm['onset_1ph_bar']} bar | "
                f"widths={bm['widths_pct']}"
            )

    # ------------------------------------------------------------------
    # 5. GenIce TS-I (8i/8j) & CS-I(14) geometry vs Udachin et al. (1997)
    # ------------------------------------------------------------------
    print("\n=== 5. GenIce TS-I (8i/8j) & CS-I(14) Geometry vs Udachin et al. (1997) ===")
    geom = check_ts1_geometry_vs_udachin()
    print(f"  GenIce TIP4P/Ice TS-I UC: {geom['genice_tip4pice_TS1_unitcell']}")
    print(f"  Udachin (1997) Br2 TS-I:  {geom['udachin_1997_Br2_TS1']}")
    print(f"  CS-I(14):   {geom['CS1_14_summary']}")
    print(f"  TS-I(14 8i):{geom['TS1_14_8i_summary']}")
    print(f"  TS-I(14 8j):{geom['TS1_14_8j_summary']}")

    out = {
        "T_K": T,
        "m4_uncertainty": {"W_wyk": mc_w_wyk, "binary_100_200bar": mc_binary},
        "mu_e_ts1_sensitivity": mu_e_sens,
        "f14j_sensitivity": f14j_sens,
        "kij_sensitivity": kij_sens,
        "ts1_geometry_vs_udachin1997": geom,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
