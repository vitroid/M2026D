"""Temperature dependence study (T = 260, 273.15, 280 K) using exact 9-cage Wyckoff histograms.

Because ``vdwp.cage.CageHistogram`` stores the temperature-independent configurational
density of states g(w), a single 6D QMC pass per (molecule, cage) gives exact f_{i,c}(T)
across all temperatures below and above the ice Ih melting point (273.15 K).

Combines:
  - All 9 crystallographic cage ensembles (CS1-12, CS2-12, TS1-12a/12b, CS1-14, TS1-14i/14j,
    TS1-15, CS2-16) from cached TIP4P/Ice 3D potential fields.
  - Exact temperature- & pressure-dependent water/ice reference chemical potential
    via ``vdwp.reference.delta_mu_beta_water(..., water_phase="auto")`` (auto ice Ih <-> liquid).
  - Exact Peng--Robinson EOS + binary VLE convex hull at each (T, P).
  - 273.15 K experimental pure P_diss anchors held fixed as binding-energy offsets delta_f.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
from scipy.optimize import brentq

from vdwp import chempot, eos, physconst as pc, reference, vdWP
from vdwp.cage import CagePotentialField, RigidMolecule, combine_cage_histograms, integrate_cage
from vdwp.models import SI_PP72

from brch.br2_models import STANDARD_PARTNERS
from brch.field_cache import DEFAULT_CACHE_DIR, load_canonical_4cage_ensembles, load_or_build_cage_ensemble
from brch.low_tc_library import build_low_tc_library
from brch.phase_agent import STRUCTURES_MT2022, best_hydrate_structure
from brch.real_fluid import (
    EOS_GUESTS,
    compute_binary_fluid_curve_accurate,
    compute_binary_vle_dome,
    mu_empty_at_pressure,
    mu_water_ref_at_pressure,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "results" / "temperature_dependence.json"
OUT_GRID_PNG = ROOT / "results" / "temperature_dependence_py_grid.png"
OUT_SUMMARY_PNG = ROOT / "results" / "temperature_dependence_summary.png"

TEMPS_MAIN: tuple[float, ...] = (260.0, 273.15, 280.0)
TEMPS_FINE: tuple[float, ...] = (255.0, 260.0, 265.0, 270.0, 273.15, 276.0, 280.0, 285.0)

CAGE_KEYS: tuple[str, ...] = (
    "CS1_12",
    "CS2_12",
    "TS1_12a",
    "TS1_12b",
    "CS1_14",
    "TS1_14i",
    "TS1_14j",
    "TS1_15",
    "CS2_16",
)

FULL_CAGES = {
    "CS1": (46.0, (("CS1_12", 2.0), ("CS1_14", 6.0))),
    "CS2": (136.0, (("CS2_12", 16.0), ("CS2_16", 8.0))),
    "TS1": (
        172.0,
        (("TS1_12a", 8.0), ("TS1_12b", 2.0), ("TS1_14i", 8.0), ("TS1_14j", 8.0), ("TS1_15", 4.0)),
    ),
    "HS1": (80.0, (("CS1_12", 6.0), ("CS1_14", 4.0), ("TS1_15", 4.0))),
}

EXP_PDISS_273K_BAR: dict[str, float] = {
    "CO2": 12.56,     # Sloan & Koh (2008)
    "C2H6": 5.20,     # Sloan & Koh (2008)
    "CH3CF3": 0.841,  # Hashimoto et al. (2010) Q2=(283.33 K, 0.838 MPa) -> 0.841 bar at 273.15 K
    "CF3Cl": 3.50,    # Kubota et al. (1984)
    "cC3H6": 0.65,    # Majid, Garg & Davidson (1969)
    "C3H8": 1.70,     # Sloan & Koh (2008)
}

PHASE_CODES = {"Water": 0, "CS1": 1, "CS2": 2, "TS1": 3, "HS1": 4}
PHASE_COLORS = ["#e8edf2", "#4e79a7", "#f28e2b", "#e15759", "#76b7b2"]

_WORKER_FIELDS: dict[str, list[CagePotentialField]] = {}


def _init_worker() -> None:
    canon = load_canonical_4cage_ensembles(n_cages=4, verbose=False)
    _WORKER_FIELDS["CS1_12"] = canon[12]
    _WORKER_FIELDS["CS2_12"] = load_or_build_cage_ensemble("CS2", 12, n_cages=4, verbose=False)
    _WORKER_FIELDS["TS1_12a"] = [
        CagePotentialField.load_npz(DEFAULT_CACHE_DIR / f"TS1_c12_8fold_s1_r{r}_h12_a36.npz")
        for r in range(4)
    ]
    _WORKER_FIELDS["TS1_12b"] = [
        CagePotentialField.load_npz(DEFAULT_CACHE_DIR / f"TS1_c12_2fold_s1_r{r}_h12_a36.npz")
        for r in range(4)
    ]
    _WORKER_FIELDS["CS1_14"] = canon[14]
    _WORKER_FIELDS["TS1_14i"] = [
        CagePotentialField.load_npz(DEFAULT_CACHE_DIR / f"TS1_c14_8i_s1_r{r}_h12_a36.npz")
        for r in range(4)
    ]
    _WORKER_FIELDS["TS1_14j"] = [
        CagePotentialField.load_npz(DEFAULT_CACHE_DIR / f"TS1_c14_8j_s1_r{r}_h12_a36.npz")
        for r in range(4)
    ]
    _WORKER_FIELDS["TS1_15"] = canon[15]
    _WORKER_FIELDS["CS2_16"] = canon[16]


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


def _eval_mol_multi_t(args: tuple[int, str, RigidMolecule]) -> tuple[str, dict]:
    idx, code, mol = args
    t0 = time.perf_counter()
    f_by_t: dict[str, dict[str, float]] = {f"{T:.2f}": {} for T in TEMPS_FINE}
    se_by_t: dict[str, dict[str, float]] = {f"{T:.2f}": {} for T in TEMPS_FINE}
    u_by_t: dict[str, dict[str, float]] = {f"{T:.2f}": {} for T in TEMPS_MAIN}

    for ck in CAGE_KEYS:
        hists = [
            integrate_cage(
                fld,
                mol,
                target_stage2_samples=131072,
                n_replicates=4,
                seed=900 + 37 * idx + r,
            )
            for r, fld in enumerate(_WORKER_FIELDS[ck])
        ]
        comb = combine_cage_histograms(hists)
        for T in TEMPS_FINE:
            val, se = comb.free_energy(T)
            f_by_t[f"{T:.2f}"][ck] = float(val)
            se_by_t[f"{T:.2f}"][ck] = float(se)
        for T in TEMPS_MAIN:
            u_val, _ = comb.mean_energy(T)
            u_by_t[f"{T:.2f}"][ck] = float(u_val)

    # Compute intrinsic mu-space TS-I window (full 9-cage Wyckoff) at each T in TEMPS_FINE
    w_wyk_by_t: dict[str, float] = {}
    d8i_by_t: dict[str, float] = {}
    d8j_by_t: dict[str, float] = {}
    for T in TEMPS_FINE:
        tk = f"{T:.2f}"
        fm = f_by_t[tk]
        d8i_by_t[tk] = fm["TS1_14i"] - fm["CS1_14"]
        d8j_by_t[tk] = fm["TS1_14j"] - fm["CS1_14"]
        mu_grid = np.linspace(fm["CS2_16"] - 8.0, fm["CS1_14"] + 25.0, 500)
        ts1_mus = []
        for mu in mu_grid:
            dmu = {s: _dmu_struct(T, nw, cc, (fm,), (float(mu),)) for s, (nw, cc) in FULL_CAGES.items()}
            st, _ = best_hydrate_structure(dmu)
            if st == "TS1":
                ts1_mus.append(float(mu))
        w_wyk_by_t[tk] = (max(ts1_mus) - min(ts1_mus)) if len(ts1_mus) >= 2 else 0.0

    return code, {
        "f_by_T": f_by_t,
        "se_by_T": se_by_t,
        "mean_u_by_T": u_by_t,
        "d8i_by_T": d8i_by_t,
        "d8j_by_T": d8j_by_t,
        "W_wyk_by_T": w_wyk_by_t,
        "elapsed_s": time.perf_counter() - t0,
    }


def _solve_anchor_273(guest: str, p_exp_bar: float, f_273: dict[str, float]) -> tuple[float, str]:
    T = 273.15
    p_pa = p_exp_bar * 1e5
    fug, _, _ = eos.pr_eos_pure(T, p_pa, EOS_GUESTS[guest])
    mu = float(chempot.ideal_gas_chemical_potential(T, fug))
    mu_e = mu_empty_at_pressure(p_pa)
    mu_w = mu_water_ref_at_pressure(T, p_pa)

    def gap(df: float) -> float:
        f = {k: v + df for k, v in f_273.items()}
        dmu = {s: _dmu_struct(T, nw, cc, (f,), (mu,)) for s, (nw, cc) in FULL_CAGES.items()}
        _, best_mu = best_hydrate_structure(dmu, mu_e=mu_e, mu_water_ref=None)
        return float(best_mu - mu_w)

    df = float(brentq(gap, -15.0, 5.0, xtol=1e-8))
    f = {k: v + df for k, v in f_273.items()}
    dmu = {s: _dmu_struct(T, nw, cc, (f,), (mu,)) for s, (nw, cc) in FULL_CAGES.items()}
    st, _ = best_hydrate_structure(dmu, mu_e=mu_e, mu_water_ref=None)
    assert st is not None
    return df, st


def _scan_pure_at_t(
    guest: str,
    f_map: dict[str, float],
    temperature: float,
    df_shift: float,
) -> dict:
    f = {k: v + df_shift for k, v in f_map.items()}
    ps = np.geomspace(0.05, 5000.0, 1200)
    seq, trans = [], []
    p_diss = None
    phase_diss = None
    ts1_ps = []
    for p in ps:
        p_pa = float(p * 1e5)
        fug, _, _ = eos.pr_eos_pure(temperature, p_pa, EOS_GUESTS[guest])
        mu = float(chempot.ideal_gas_chemical_potential(temperature, fug))
        dmu = {s: _dmu_struct(temperature, nw, cc, (f,), (mu,)) for s, (nw, cc) in FULL_CAGES.items()}
        st, _ = best_hydrate_structure(
            dmu,
            mu_e=mu_empty_at_pressure(p_pa),
            mu_water_ref=mu_water_ref_at_pressure(temperature, p_pa),
        )
        lb = "Water" if st is None else st
        if st is not None and p_diss is None:
            p_diss = float(p)
            phase_diss = st
        if st == "TS1":
            ts1_ps.append(float(p))
        if not seq or seq[-1] != lb:
            if seq:
                trans.append((float(p), seq[-1], lb))
            seq.append(lb)
    return {
        "T_K": temperature,
        "df_shift": df_shift,
        "water_phase_1bar": reference.active_water_phase(temperature, 1e5, SI_PP72),
        "p_diss_bar": p_diss,
        "phase_at_diss": phase_diss,
        "seq": seq,
        "transitions": trans,
        "ts1_window_bar": [min(ts1_ps), max(ts1_ps)] if ts1_ps else None,
    }


def _eval_binary_isobar_t(
    partner: str,
    agent: str,
    f_partner: dict[str, float],
    f_agent: dict[str, float],
    *,
    temperature: float,
    pressure_bar: float,
    df_agent: float,
    df_partner: float,
    n_pts: int = 200,
):
    p_pa = pressure_bar * 1e5
    g1, g2 = EOS_GUESTS[partner], EOS_GUESTS[agent]
    curve, vle_range = compute_binary_fluid_curve_accurate(
        temperature, p_pa, (g1, g2), use_eos=True, n_pts=n_pts
    )

    f1 = {k: v + df_partner for k, v in f_partner.items()}
    f2 = {k: v + df_agent for k, v in f_agent.items()}
    mu_e_p = mu_empty_at_pressure(p_pa)
    mu_w_ref = mu_water_ref_at_pressure(temperature, p_pa)

    def _phase_at_fug(f1_pa: float, f2_pa: float) -> str:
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
        return "Water" if st is None else st

    order = np.argsort(curve.y2)
    y_arr = curve.y2[order]
    labels = [_phase_at_fug(float(curve.f1[idx]), float(curve.f2[idx])) for idx in order]

    vle_phase: str | None = None
    if vle_range is not None:
        f1_mid, f2_mid = curve.fugacity_at_y2(0.5 * (vle_range[0] + vle_range[1]))
        vle_phase = _phase_at_fug(f1_mid, f2_mid)

    return y_arr, labels, vle_range, vle_phase


def main() -> None:
    t_start = time.perf_counter()
    entries = {e.code: e for e in build_low_tc_library()}
    for e in entries.values():
        EOS_GUESTS[e.code] = e.to_eos_guest()

    mols: dict[str, RigidMolecule] = {
        "CO2": STANDARD_PARTNERS["CO2"],
        "C2H6": STANDARD_PARTNERS["C2H6"],
        "CH3CF3": entries["CH3CF3"].molecule,
        "CF3Cl": entries["CF3Cl"].molecule,
        "cC3H6": entries["cC3H6"].molecule,
        "C3H8": entries["C3H8"].molecule,
    }

    if "--reuse-histograms" in sys.argv and OUT_JSON.exists():
        results = json.loads(OUT_JSON.read_text(encoding="utf-8"))["molecules"]
        print(f"Reused precomputed 9-cage multi-T histograms from {OUT_JSON}.\n")
    else:
        n_workers = min(6, os.cpu_count() or 4)
        print(f"Computing exact 9-cage energy histograms for {len(mols)} molecules ({n_workers} workers)...")
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as pool:
            results = dict(pool.map(_eval_mol_multi_t, [(i, k, m) for i, (k, m) in enumerate(mols.items())]))
        print(f"Histogram integration done in {time.perf_counter() - t_start:.1f}s.\n")

    # 1. Report intrinsic Wyckoff TS-I window & 8i/8j splitting vs T
    print("=== 1. Intrinsic 9-Cage Wyckoff Splitting & TS-I Window vs Temperature ===")
    print(f"{'Guest':8s} | {'T=260 K (d8j, W_wyk)':>22s} | {'T=273.15 K (d8j, W_wyk)':>24s} | {'T=280 K (d8j, W_wyk)':>22s}")
    print("-" * 86)
    for g in mols:
        parts = []
        for T in TEMPS_MAIN:
            tk = f"{T:.2f}"
            d8j = results[g]["d8j_by_T"][tk]
            ww = results[g]["W_wyk_by_T"][tk]
            parts.append(f"({d8j:+5.2f}, {ww:5.2f} kJ/mol)")
        print(f"{g:8s} | {parts[0]:>22s} | {parts[1]:>24s} | {parts[2]:>22s}")

    # 2. Solve exact 273.15 K experimental P_diss anchors & validate Clausius--Clapeyron at 260 / 280 K
    print("\n=== 2. Pure-Component Dissociation Pressure & TS-I Window vs T (Fixed 273.15 K Anchor) ===")
    anchors_273: dict[str, dict] = {}
    pure_by_t: dict[str, dict] = {}
    for g, p_exp in EXP_PDISS_273K_BAR.items():
        df, st = _solve_anchor_273(g, p_exp, results[g]["f_by_T"]["273.15"])
        anchors_273[g] = {"exp_p_diss_273K_bar": p_exp, "delta_f_kj": df, "phase_at_diss": st}
        pure_by_t[g] = {}
        row = []
        for T in TEMPS_MAIN:
            tk = f"{T:.2f}"
            sc = _scan_pure_at_t(g, results[g]["f_by_T"][tk], T, df)
            pure_by_t[g][tk] = sc
            pd_s = f"{sc['p_diss_bar']:.2f}b({sc['phase_at_diss']})" if sc["p_diss_bar"] else "None"
            tw_s = f"TS1[{sc['ts1_window_bar'][0]:.0f}..{sc['ts1_window_bar'][1]:.0f}]" if sc["ts1_window_bar"] else "-"
            row.append(f"{pd_s:13s} {tw_s:16s}")
        print(f"  {g:7s} (df={df:+6.2f}): 260K: {row[0]} | 273K: {row[1]} | 280K: {row[2]}")

    binary_summary = compute_binary_summary(results, anchors_273)

    # 4. Render 4x3 publication-grade P-y grid across T = 260, 273.15, 280 K
    render_py_grid_figure(results, anchors_273, OUT_GRID_PNG)

    # 5. Render 2-panel temperature-dependence quantitative summary plot (T = 255..285 K)
    fine_widths = render_summary_figure(results, anchors_273, OUT_SUMMARY_PNG)

    OUT_JSON.write_text(
        json.dumps(
            {
                "temps_main_K": list(TEMPS_MAIN),
                "temps_fine_K": list(TEMPS_FINE),
                "anchors_273K": anchors_273,
                "molecules": results,
                "pure_by_T": pure_by_t,
                "binary_by_T": binary_summary,
                "fine_1ph_ts1_width_pct": fine_widths,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved -> {OUT_JSON} (total elapsed {time.perf_counter() - t_start:.1f}s)")


def compute_binary_summary(results: dict[str, dict], anchors_273: dict[str, dict]) -> dict[str, dict]:
    df_co2 = float(anchors_273["CO2"]["delta_f_kj"])
    df_c2h6 = float(anchors_273["C2H6"]["delta_f_kj"])

    flagships_fully = [
        ("CH3CF3", "CO2", float(anchors_273["CH3CF3"]["delta_f_kj"]), df_co2, "CH3CF3 (R-143a) + CO2"),
        ("CH3CF3", "C2H6", float(anchors_273["CH3CF3"]["delta_f_kj"]), df_c2h6, "CH3CF3 (R-143a) + C2H6"),
        ("CF3Cl", "C2H6", float(anchors_273["CF3Cl"]["delta_f_kj"]), df_c2h6, "CF3Cl (R-13) + C2H6"),
        ("cC3H6", "CO2", float(anchors_273["cC3H6"]["delta_f_kj"]), df_co2, "c-C3H6 + CO2"),
    ]
    flagships_uniform = [
        ("CH3CF3", "CO2", -6.0, df_co2, "CH3CF3 (R-143a) + CO2"),
        ("CH3CF3", "C2H6", -6.0, df_c2h6, "CH3CF3 (R-143a) + C2H6"),
        ("CF3Cl", "C2H6", -6.0, df_c2h6, "CF3Cl (R-13) + C2H6"),
        ("cC3H6", "CO2", -6.0, df_co2, "c-C3H6 + CO2"),
    ]

    binary_summary: dict[str, dict] = {"partner_anchored_agent_m6": {}, "fully_anchored": {}}
    for mode_key, fset in (
        ("partner_anchored_agent_m6", flagships_uniform),
        ("fully_anchored", flagships_fully),
    ):
        print(f"\n=== 3. Binary Flagship Temperature Scan [{mode_key}] ===")
        for agent, partner, dfa, dfp, title in fset:
            sys_key = f"{agent}_{partner}"
            binary_summary[mode_key][sys_key] = {"df_agent": dfa, "df_partner": dfp, "by_T": {}}
            print(f"\n  [{title}] (df_agent={dfa:+.2f}, df_partner={dfp:+.2f})")
            for T in TEMPS_MAIN:
                tk = f"{T:.2f}"
                fp = results[partner]["f_by_T"][tk]
                fa = results[agent]["f_by_T"][tk]
                vle_ps, _, _ = compute_binary_vle_dome(
                    T, (EOS_GUESTS[partner], EOS_GUESTS[agent]), p_min_bar=1.0, p_max_bar=1500.0
                )
                vle_max_p = max(vle_ps) if vle_ps else 0.0

                p_scan = np.geomspace(10.0, 1500.0, 120)
                min_1ph_ts1_p = None
                for P_bar in p_scan:
                    if float(P_bar) <= vle_max_p + 1e-6:
                        continue
                    ys, labs, vle, _ = _eval_binary_isobar_t(
                        partner, agent, fp, fa, temperature=T, pressure_bar=float(P_bar),
                        df_agent=dfa, df_partner=dfp, n_pts=160,
                    )
                    ts1_ys = [float(y) for y, lb in zip(ys, labs) if lb == "TS1"]
                    if vle is None and len(ts1_ys) >= 2 and (max(ts1_ys) - min(ts1_ys)) > 0.005:
                        min_1ph_ts1_p = float(P_bar)
                        break

                isobar_rec = {}
                parts = []
                for P_bar in (50.0, 100.0, 200.0, 500.0, 1000.0):
                    ys, labs, vle, _ = _eval_binary_isobar_t(
                        partner, agent, fp, fa, temperature=T, pressure_bar=P_bar,
                        df_agent=dfa, df_partner=dfp, n_pts=200,
                    )
                    seq, trans = [], []
                    for y, lb in zip(ys, labs):
                        if not seq or seq[-1] != lb:
                            if seq:
                                trans.append((float(y), seq[-1], lb))
                            seq.append(lb)
                    ts1_ys = [float(y) for y, lb in zip(ys, labs) if lb == "TS1"]
                    w_ts1 = (max(ts1_ys) - min(ts1_ys)) if len(ts1_ys) >= 2 else 0.0
                    isobar_rec[f"{int(P_bar)}bar"] = {
                        "vle": vle,
                        "seq": seq,
                        "transitions": trans,
                        "ts1_width": w_ts1,
                    }
                    if P_bar in (100.0, 200.0, 500.0):
                        vtag = "*" if vle else ""
                        parts.append(f"{int(P_bar)}b:{'->'.join(seq)}({100*w_ts1:.0f}%){vtag}")

                binary_summary[mode_key][sys_key]["by_T"][tk] = {
                    "vle_max_p_bar": vle_max_p,
                    "min_1ph_ts1_p_bar": min_1ph_ts1_p,
                    "isobars": isobar_rec,
                }
                p1_s = f"{min_1ph_ts1_p:.1f}b" if min_1ph_ts1_p else "None"
                print(
                    f"    T={T:6.2f}K | VLE<={vle_max_p:5.1f}b | min1phTS1={p1_s:6s} | "
                    + " | ".join(parts)
                )
    return binary_summary


def render_py_grid_figure(
    results: dict[str, dict], anchors_273: dict[str, dict], out_png: Path
) -> None:
    print("\nRendering 4x3 temperature-dependence P-y phase diagram grid (fully exp-anchored)...")
    df_co2 = float(anchors_273["CO2"]["delta_f_kj"])
    df_c2h6 = float(anchors_273["C2H6"]["delta_f_kj"])
    flagships_fully = [
        ("CH3CF3", "CO2", float(anchors_273["CH3CF3"]["delta_f_kj"]), df_co2, "CH3CF3 (R-143a) + CO2"),
        ("CH3CF3", "C2H6", float(anchors_273["CH3CF3"]["delta_f_kj"]), df_c2h6, "CH3CF3 (R-143a) + C2H6"),
        ("CF3Cl", "C2H6", float(anchors_273["CF3Cl"]["delta_f_kj"]), df_c2h6, "CF3Cl (R-13) + C2H6"),
        ("cC3H6", "CO2", float(anchors_273["cC3H6"]["delta_f_kj"]), df_co2, "c-C3H6 + CO2"),
    ]
    p_grid = np.geomspace(10.0, 1500.0, 72)
    y_grid = np.linspace(0.0, 1.0, 181)
    cmap = ListedColormap(PHASE_COLORS)

    fig, axes = plt.subplots(4, 3, figsize=(13.6, 14.5), dpi=170, sharex=True, sharey=True)
    col_labels = [
        r"$T = 260.0\,\mathrm{K}$ (Ice $\mathrm{I}_h$ region)",
        r"$T = 273.15\,\mathrm{K}$ (Ice / Water triple line)",
        r"$T = 280.0\,\mathrm{K}$ (Liquid water region)",
    ]

    for row_idx, (agent, partner, dfa, dfp, title) in enumerate(flagships_fully):
        for col_idx, T in enumerate(TEMPS_MAIN):
            ax = axes[row_idx, col_idx]
            tk = f"{T:.2f}"
            fp = results[partner]["f_by_T"][tk]
            fa = results[agent]["f_by_T"][tk]

            grid = np.zeros((len(p_grid), len(y_grid)), dtype=int)
            for ip, P_bar in enumerate(p_grid):
                ys, labs, vle, vle_phase = _eval_binary_isobar_t(
                    partner, agent, fp, fa, temperature=T, pressure_bar=float(P_bar),
                    df_agent=dfa, df_partner=dfp, n_pts=160,
                )
                codes = np.array([PHASE_CODES[lb] for lb in labs])
                idx_map = np.clip(np.searchsorted(ys, y_grid), 0, len(ys) - 1)
                row = codes[idx_map]
                if vle is not None and vle_phase is not None:
                    in_vle = (y_grid >= vle[0]) & (y_grid <= vle[1])
                    row[in_vle] = PHASE_CODES[vle_phase]
                grid[ip, :] = row

            vle_ps, vle_lo, vle_hi = compute_binary_vle_dome(
                T, (EOS_GUESTS[partner], EOS_GUESTS[agent]), p_min_bar=10.0, p_max_bar=1500.0
            )

            ax.pcolormesh(y_grid, p_grid, grid, cmap=cmap, vmin=0, vmax=4, shading="nearest")
            if len(vle_ps) >= 2:
                ax.fill_betweenx(
                    vle_ps, vle_lo, vle_hi,
                    facecolor="none", edgecolor="white", hatch="///", linewidth=1.0, alpha=0.85,
                )
                ax.plot(vle_lo, vle_ps, color="black", lw=1.0, ls="--")
                ax.plot(vle_hi, vle_ps, color="black", lw=1.0, ls="--")

            ax.set_yscale("log")
            ax.set_ylim(10.0, 1500.0)
            ax.set_xlim(0.0, 1.0)
            ax.grid(True, which="major", alpha=0.25, color="black", ls=":")
            if row_idx == 0:
                ax.set_title(col_labels[col_idx], fontsize=11.0, fontweight="bold", pad=8)
            if col_idx == 0:
                ax.set_ylabel(f"{title}\n($\\delta f={dfa:+.2f}/{dfp:+.2f}$)\nPressure $P$ [bar]", fontsize=9.2, fontweight="bold")
            if row_idx == 3:
                ax.set_xlabel(r"$y_{\mathrm{agent}}$", fontsize=10.5)

    legend_handles = [
        Patch(facecolor=PHASE_COLORS[1], edgecolor="black", label="CS-I (sI)"),
        Patch(facecolor=PHASE_COLORS[2], edgecolor="black", label="CS-II (sII)"),
        Patch(facecolor=PHASE_COLORS[3], edgecolor="black", label="TS-I (tetragonal)"),
        Patch(facecolor=PHASE_COLORS[0], edgecolor="black", label="Water / Ice (no hydrate)"),
        Patch(facecolor="gray", edgecolor="black", hatch="///", alpha=0.4, label="Fluid VLE dome"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", ncol=5, fontsize=9.8, frameon=True, bbox_to_anchor=(0.5, 0.992))
    fig.suptitle(
        r"Temperature Evolution of Real-Fluid $P$–$y$ Phase Diagrams Across the Ice Melting Point ($T = 260, 273.15, 280\,\mathrm{K}$)"
        "\n"
        r"Full 9-Cage Wyckoff + PR-EOS + VLE + Auto Ice/Water Reference (No mixture-fitted parameters: exp. $P_{\mathrm{diss}}/Q_2$ anchored)",
        fontsize=11.8, y=0.962,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.935])
    fig.savefig(out_png, dpi=170)
    plt.close(fig)
    print(f"Saved -> {out_png}")


def render_summary_figure(
    results: dict[str, dict],
    anchors_273: dict[str, dict],
    out_png: Path,
) -> dict[str, list[float]]:
    """Render 2-panel temperature-dependence summary plot with all 4 systems exp-anchored."""
    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.9), dpi=180)
    t_arr = np.array(TEMPS_FINE)
    colors = {"CH3CF3": "#e15759", "CF3Cl": "#4e79a7", "cC3H6": "#59a14f", "C3H8": "#7f7f7f"}
    labels_g = {
        "CH3CF3": "CH3CF3 (R-143a)",
        "CF3Cl": "CF3Cl (R-13)",
        "cC3H6": "c-C3H6 (Cyclopropane)",
        "C3H8": "C3H8 (Propane, neg. control)",
    }
    markers = {"CH3CF3": "o", "CF3Cl": "^", "cC3H6": "D", "C3H8": "x"}

    for g in ("CH3CF3", "CF3Cl", "cC3H6", "C3H8"):
        ws = [results[g]["W_wyk_by_T"][f"{T:.2f}"] for T in TEMPS_FINE]
        ax1.plot(t_arr, ws, marker=markers[g], color=colors[g], lw=2.0, label=labels_g[g])
    ax1.axvline(273.15, color="gray", ls=":", lw=1.2)
    ax1.set_xlabel("Temperature $T$ [K]", fontsize=10.5)
    ax1.set_ylabel(r"Intrinsic Wyckoff TS-I window $W_{\mathrm{wyk}}(T)$ [kJ/mol]", fontsize=10.5)
    ax1.set_title("A. Intrinsic Thermodynamic TS-I Window vs Temperature", fontsize=11)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.5, loc="center right")

    df_co2 = float(anchors_273["CO2"]["delta_f_kj"])
    df_c2h6 = float(anchors_273["C2H6"]["delta_f_kj"])

    # Panel B: 1-phase TS-I composition width vs T across TEMPS_FINE (all 4 fully exp-anchored)
    sys_specs = [
        ("CH3CF3", "CO2", float(anchors_273["CH3CF3"]["delta_f_kj"]), df_co2, 200.0, "#e15759", "o", "CH3CF3 + CO2 (200 bar, exp-anchored)"),
        ("CH3CF3", "C2H6", float(anchors_273["CH3CF3"]["delta_f_kj"]), df_c2h6, 200.0, "#f28e2b", "s", "CH3CF3 + C2H6 (200 bar, exp-anchored)"),
        ("CF3Cl", "C2H6", float(anchors_273["CF3Cl"]["delta_f_kj"]), df_c2h6, 500.0, "#4e79a7", "^", "CF3Cl + C2H6 (500 bar, exp-anchored)"),
        ("cC3H6", "CO2", float(anchors_273["cC3H6"]["delta_f_kj"]), df_co2, 50.0, "#59a14f", "D", "c-C3H6 + CO2 (50 bar, exp-anchored)"),
    ]
    fine_widths: dict[str, list[float]] = {}
    for agent, partner, dfa, dfp, P_ref, col, mk, lbl in sys_specs:
        w_list = []
        for T in TEMPS_FINE:
            tk = f"{T:.2f}"
            ys, labs, vle, _ = _eval_binary_isobar_t(
                partner, agent, results[partner]["f_by_T"][tk], results[agent]["f_by_T"][tk],
                temperature=T, pressure_bar=P_ref, df_agent=dfa, df_partner=dfp, n_pts=180,
            )
            ts1_ys = [float(y) for y, lb in zip(ys, labs) if lb == "TS1"]
            w = (max(ts1_ys) - min(ts1_ys)) if (vle is None and len(ts1_ys) >= 2) else 0.0
            w_list.append(100.0 * w)
        fine_widths[f"{agent}_{partner}_{int(P_ref)}bar"] = w_list
        ax2.plot(t_arr, w_list, marker=mk, color=col, lw=2.0, label=lbl)

    ax2.axvline(273.15, color="gray", ls=":", lw=1.2, label="Ice melting point (273.15 K)")
    ax2.set_xlabel("Temperature $T$ [K]", fontsize=10.5)
    ax2.set_ylabel("1-phase TS-I composition width [mol%]", fontsize=10.5)
    ax2.set_title("B. Single-Phase Binary TS-I Width Across 255–285 K", fontsize=11)
    ax2.set_ylim(-3.0, 105.0)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=7.9, loc="upper right", framealpha=0.92)

    fig2.tight_layout()
    fig2.savefig(out_png, dpi=180)
    plt.close(fig2)
    print(f"Saved -> {out_png}")
    return fine_widths


if __name__ == "__main__":
    if "--replot-only" in sys.argv:
        for e in build_low_tc_library():
            EOS_GUESTS[e.code] = e.to_eos_guest()
        saved = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        saved["binary_by_T"] = compute_binary_summary(saved["molecules"], saved["anchors_273K"])
        render_py_grid_figure(saved["molecules"], saved["anchors_273K"], OUT_GRID_PNG)
        saved["fine_1ph_ts1_width_pct"] = render_summary_figure(
            saved["molecules"], saved["anchors_273K"], OUT_SUMMARY_PNG
        )
        OUT_JSON.write_text(json.dumps(saved, indent=2), encoding="utf-8")
        print(f"Updated -> {OUT_JSON}")
    else:
        main()
