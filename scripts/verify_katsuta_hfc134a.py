"""Quantitative validation against Katsuta et al. (2013) high-pressure HFC-134a transition.

Experimental benchmarks for pure HFC-134a (CH2FCF3, 1,1,1,2-tetrafluoroethane):
  - Hashimoto et al. (J. Chem. Eng. Data 55, 4951, 2010, DOI: 10.1021/je100528u):
      Quadruple point Q2 (H(sII) - L_w - L_HFC - V): T = 283.19 K, P = 0.416 MPa (4.16 bar)
  - Katsuta, Suzuki, Matsumoto, Hashimoto, Sugahara & Ohgaki
    (J. Chem. Eng. Data 58, 1785, 2013, DOI: 10.1021/je400143m):
      High-pressure H - L_w - L_HFC equilibrium measured up to 293 MPa;
      structural phase transition at P = (65 +/- 1) MPa, T = (282.2 +/- 0.1) K,
      with negative dT/dP in the low-pressure sII branch (283.19 K -> 282.2 K) and
      sharp slope change across the transition (attributed to sII -> sI by Raman).

Protocol (ZERO fitting to the 65 MPa transition):
  1. Compute exact 9-cage Wyckoff energy histograms g(w) for CH2FCF3 under:
       - OPLS-AA (baseline)
       - GAFF (Wang et al. 2004 c3/f/h1, experimental dipole 2.058 D)
       - OPLS-AA with +1.0% isotropic cage breathing
  2. Anchor ONLY delta_f to Hashimoto's Q2 = (283.19 K, 0.416 MPa).
  3. Predict the full P-T phase diagram (0.05 to 300 MPa, 260 to 290 K), the
     three-phase dissociation curve T_diss(P), the high-pressure transition
     pressures (CS2 -> TS1 -> CS1), and the cage occupancies of TS-I vs CS-I!
"""

from __future__ import annotations

import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
from scipy.ndimage import spline_filter
from scipy.optimize import brentq

from vdwp import chempot, eos, physconst as pc
from vdwp.cage import (
    CagePotentialField,
    RigidMolecule,
    build_cage_potential_field,
    build_rigid_molecule,
    combine_cage_histograms,
    extract_cage_environment,
    generate_tip4pice_lattice,
    integrate_cage,
)

from brch.field_cache import DEFAULT_CACHE_DIR, load_canonical_4cage_ensembles, load_or_build_cage_ensemble
from brch.halocarbons import BOND_C_SP3
from brch.low_tc_library import build_low_tc_library
from brch.phase_agent import best_hydrate_structure
from brch.real_fluid import EOS_GUESTS, mu_empty_at_pressure, mu_water_ref_at_pressure

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "results" / "katsuta_hfc134a_validation.json"
OUT_PNG = ROOT / "results" / "katsuta_hfc134a_pt_validation.png"

# Experimental benchmarks
Q2_T_EXP = 283.19       # K (Hashimoto et al. 2010)
Q2_P_EXP_BAR = 4.16     # bar = 0.416 MPa
KATSUTA_P_MPA = 65.0    # +/- 1 MPa (Katsuta et al. 2013)
KATSUTA_T_K = 282.2     # +/- 0.1 K

KCAL_TO_KJ = 4.184
RMIN2_TO_SIGMA = 2.0 / (2.0 ** (1.0 / 6.0))
E_AA_TO_DEBYE = 4.8032047

ATOM_GAFF: dict[str, tuple[float, float, float]] = {
    "c3": (12.011, 1.9080 * RMIN2_TO_SIGMA, 0.1094 * KCAL_TO_KJ),
    "f":  (18.998, 1.7500 * RMIN2_TO_SIGMA, 0.0610 * KCAL_TO_KJ),
    "h1": (1.008,  1.3870 * RMIN2_TO_SIGMA, 0.0157 * KCAL_TO_KJ),
}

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

TEMPS_EVAL = tuple(float(t) for t in np.linspace(260.0, 292.0, 33))  # 1 K spacing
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


def _scale_cage_field(fld: CagePotentialField, lam: float) -> CagePotentialField:
    s12_new = fld.s12_grid * lam
    s6_new = fld.s6_grid * lam
    elec_new = fld.elec_grid / lam
    return CagePotentialField(
        structure=fld.structure,
        cage_type=fld.cage_type,
        cage_index=fld.cage_index,
        seed=fld.seed,
        wall_radius_aa=fld.wall_radius_aa * lam,
        min_wall_radius_aa=fld.min_wall_radius_aa * lam,
        half_width_aa=fld.half_width_aa * lam,
        spacing_aa=fld.spacing_aa * lam,
        n_grid=fld.n_grid,
        lj_cutoff_aa=fld.lj_cutoff_aa * lam,
        ewald_real_cutoff_aa=fld.ewald_real_cutoff_aa * lam,
        ewald_alpha=fld.ewald_alpha / lam,
        phi12_lrc=fld.phi12_lrc / (lam ** 12),
        phi6_lrc=fld.phi6_lrc / (lam ** 6),
        s12_grid=s12_new,
        s6_grid=s6_new,
        elec_grid=elec_new,
        s12_spline=spline_filter(s12_new, order=3),
        s6_spline=spline_filter(s6_new, order=3),
        elec_spline=spline_filter(elec_new, order=3),
    )


def _build_hfc134a_gaff() -> RigidMolecule:
    """Build staggered CH2FCF3 with GAFF (Wang 2004) LJ and charges scaled to exp dipole 2.058 D."""
    half = 0.5 * 1.530
    cm, cs, ce = ATOM_GAFF["c3"]
    hm, hs, he = ATOM_GAFF["h1"]
    fm, fs, fe = ATOM_GAFF["f"]

    def _make(scale: float) -> RigidMolecule:
        # Left: CH2F (F, H, H), Right: CF3 (F, F, F)
        ql = (-0.21 * scale, 0.11 * scale, 0.11 * scale)
        qr = (-0.18 * scale, -0.18 * scale, -0.18 * scale)
        qt = 0.03 * scale
        q_c1 = -sum(ql) + qt
        q_c2 = -sum(qr) - qt
        sites = [
            ("C1", (0.0, 0.0, -half), cm, cs, ce, q_c1),
            ("C2", (0.0, 0.0, +half), cm, cs, ce, q_c2),
        ]
        tet = math.radians(109.4712)
        sin_t, cos_t = math.sin(tet), math.cos(tet)
        for k, (el, q) in enumerate(zip(("F", "H", "H"), ql)):
            m, s, e = (fm, fs, fe) if el == "F" else (hm, hs, he)
            r = BOND_C_SP3[el]
            phi = 2.0 * math.pi * k / 3.0
            sites.append((f"{el}L{k+1}", (r * sin_t * math.cos(phi), r * sin_t * math.sin(phi), -half + r * cos_t), m, s, e, q))
        for k, (el, q) in enumerate(zip(("F", "F", "F"), qr)):
            r = BOND_C_SP3[el]
            phi = 2.0 * math.pi * k / 3.0 + math.pi / 3.0
            sites.append((f"{el}R{k+1}", (r * sin_t * math.cos(phi), r * sin_t * math.sin(phi), +half - r * cos_t), fm, fs, fe, q))
        return build_rigid_molecule("CH2FCF3_GAFF", sites=sites, symmetry_number=1)

    m0 = _make(1.0)
    mu0 = float(np.linalg.norm(np.sum(m0.charge_e[:, None] * m0.coords_aa, axis=0)) * E_AA_TO_DEBYE)
    return _make(2.058 / mu0)


def _eval_hfc134a_variant(args: tuple[int, str, RigidMolecule, float]) -> tuple[str, dict]:
    idx, label, mol, lam = args
    t0 = time.perf_counter()
    f_by_t: dict[str, dict[str, float]] = {f"{T:.2f}": {} for T in TEMPS_EVAL}
    se_273: dict[str, float] = {}
    for ck in CAGE_KEYS:
        fields = _WORKER_FIELDS[ck]
        if lam != 1.0:
            fields = [_scale_cage_field(f, lam) for f in fields]
        n_samp = 32768 if ck in ("CS1_12", "CS2_12", "TS1_12a", "TS1_12b") else 131072
        hists = [
            integrate_cage(fld, mol, target_stage2_samples=n_samp, n_replicates=4, seed=1700 + 31 * idx + r)
            for r, fld in enumerate(fields)
        ]
        comb = combine_cage_histograms(hists)
        for T in TEMPS_EVAL:
            val, se = comb.free_energy(T)
            f_by_t[f"{T:.2f}"][ck] = float(val)
            if abs(T - 273.0) < 0.01:
                se_273[ck] = float(se)
    mu_d = float(np.linalg.norm(np.sum(mol.charge_e[:, None] * mol.coords_aa, axis=0)) * E_AA_TO_DEBYE)
    return label, {
        "model_name": mol.name,
        "lambda_scale": lam,
        "dipole_D": mu_d,
        "f_by_T": f_by_t,
        "se_273": se_273,
        "elapsed_s": time.perf_counter() - t0,
    }


def _interp_f(f_by_t: dict[str, dict[str, float]], T: float) -> dict[str, float]:
    t_arr = np.array(TEMPS_EVAL)
    idx = int(np.clip(np.searchsorted(t_arr, T) - 1, 0, len(t_arr) - 2))
    t0, t1 = t_arr[idx], t_arr[idx + 1]
    w = (T - t0) / (t1 - t0)
    f0, f1 = f_by_t[f"{t0:.2f}"], f_by_t[f"{t1:.2f}"]
    return {k: (1.0 - w) * f0[k] + w * f1[k] for k in CAGE_KEYS}


def _dmu_struct(T: float, nw: float, cc: tuple[tuple[str, float], ...], f: dict[str, float], mu: float) -> float:
    rt = pc.NkB * T
    beta = 1.0 / rt
    tot = 0.0
    for k, cnt in cc:
        e = beta * (mu - f[k])
        m = max(0.0, e)
        tot += cnt * (m + math.log(math.exp(-m) + math.exp(e - m)))
    return float(-rt * tot / nw)


def _cage_occupancies(T: float, f: dict[str, float], mu: float, cages: tuple[str, ...]) -> dict[str, float]:
    beta = 1.0 / (pc.NkB * T)
    out = {}
    for k in cages:
        e = beta * (mu - f[k])
        out[k] = 1.0 / (1.0 + math.exp(-e)) if e >= 0 else math.exp(e) / (1.0 + math.exp(e))
    return out


def analyze_pt_behavior(label: str, vdata: dict) -> dict:
    f_by_t = vdata["f_by_T"]
    g_eos = EOS_GUESTS["CH2FCF3"]

    # 1. Intrinsic 273.15 K Wyckoff window
    f_273 = _interp_f(f_by_t, 273.15)
    mu_grid = np.linspace(f_273["CS2_16"] - 8.0, f_273["CS1_14"] + 25.0, 600)
    ts1_mus = []
    for mu in mu_grid:
        dmu = {s: _dmu_struct(273.15, nw, cc, f_273, float(mu)) for s, (nw, cc) in FULL_CAGES.items()}
        st, _ = best_hydrate_structure(dmu)
        if st == "TS1":
            ts1_mus.append(float(mu))
    w_wyk = (max(ts1_mus) - min(ts1_mus)) if len(ts1_mus) >= 2 else 0.0

    # 2. Anchor ONLY delta_f to Hashimoto (2010) Q2 = (283.19 K, 0.416 MPa = 4.16 bar)
    f_q2 = _interp_f(f_by_t, Q2_T_EXP)
    p_q2_pa = Q2_P_EXP_BAR * 1e5
    fug_q2, _, _ = eos.pr_eos_pure(Q2_T_EXP, p_q2_pa, g_eos)
    mu_q2 = float(chempot.ideal_gas_chemical_potential(Q2_T_EXP, fug_q2))
    mu_e_q2 = mu_empty_at_pressure(p_q2_pa)
    mu_w_q2 = mu_water_ref_at_pressure(Q2_T_EXP, p_q2_pa)

    def gap_q2(df: float) -> float:
        fs = {k: v + df for k, v in f_q2.items()}
        dmu = {s: _dmu_struct(Q2_T_EXP, nw, cc, fs, mu_q2) for s, (nw, cc) in FULL_CAGES.items()}
        _, best_mu = best_hydrate_structure(dmu, mu_e=mu_e_q2, mu_water_ref=None)
        return float(best_mu - mu_w_q2)

    df_q2 = float(brentq(gap_q2, -18.0, 5.0, xtol=1e-8))

    # Helper: evaluate best hydrate structure and gap (mu_hyd - mu_w_ref) at (T, P_MPa)
    def eval_pt(T: float, p_mpa: float) -> tuple[str | None, str, float, float]:
        p_pa = p_mpa * 1e6
        fug, _, _ = eos.pr_eos_pure(T, p_pa, g_eos)
        mu = float(chempot.ideal_gas_chemical_potential(T, fug))
        fs = {k: v + df_q2 for k, v in _interp_f(f_by_t, T).items()}
        dmu = {s: _dmu_struct(T, nw, cc, fs, mu) for s, (nw, cc) in FULL_CAGES.items()}
        mu_e = mu_empty_at_pressure(p_pa)
        mu_w = mu_water_ref_at_pressure(T, p_pa)
        st_best, best_mu = best_hydrate_structure(dmu, mu_e=mu_e, mu_water_ref=None)
        assert st_best is not None
        st_net = st_best if best_mu < mu_w else None
        return st_net, st_best, float(best_mu - mu_w), mu

    # 3. Trace three-phase dissociation curve T_diss(P) from 0.42 MPa to 300 MPa (Katsuta range!)
    p_mpa_curve = np.concatenate([
        np.geomspace(0.42, 10.0, 25),
        np.linspace(12.0, 300.0, 97),
    ])
    t_diss_list, phase_diss_list = [], []
    transitions_along_diss = []
    prev_ph = None
    for p_mpa in p_mpa_curve:
        try:
            t_d = float(brentq(lambda T: eval_pt(T, float(p_mpa))[2], 260.0, 292.0, xtol=1e-4))
            _, ph, _, _ = eval_pt(t_d, float(p_mpa))
        except ValueError:
            t_d, ph = float("nan"), "None"
        t_diss_list.append(t_d)
        phase_diss_list.append(ph)
        if prev_ph is not None and ph != prev_ph and not math.isnan(t_d):
            transitions_along_diss.append({"P_MPa": float(p_mpa), "T_K": t_d, "from": prev_ph, "to": ph})
        if ph != "None":
            prev_ph = ph

    # 4. Also scan isothermal phase sequence at T = 273.15 K and 280.0 K (0.05 to 300 MPa)
    iso_trans = {}
    for T_iso in (273.15, 280.0):
        ps_iso = np.geomspace(0.05, 300.0, 600)
        seq, tr = [], []
        for p_mpa in ps_iso:
            st, _, _, _ = eval_pt(T_iso, float(p_mpa))
            lb = "Water" if st is None else st
            if not seq or seq[-1] != lb:
                if seq:
                    tr.append({"P_MPa": float(p_mpa), "from": seq[-1], "to": lb})
                seq.append(lb)
        iso_trans[f"{T_iso:.2f}K"] = {"seq": seq, "transitions": tr}

    # 5. Check cage occupancies at 65 MPa and 100 MPa (T = 280 K) inside TS-I and CS-I
    occ_100 = {}
    _, ph_100, _, mu_100 = eval_pt(280.0, 100.0)
    fs_280 = {k: v + df_q2 for k, v in _interp_f(f_by_t, 280.0).items()}
    occ_100["phase_at_100MPa_280K"] = ph_100
    occ_100["TS1_cages"] = _cage_occupancies(280.0, fs_280, mu_100, ("TS1_14i", "TS1_14j", "TS1_15", "TS1_12a"))
    occ_100["CS1_cages"] = _cage_occupancies(280.0, fs_280, mu_100, ("CS1_14", "CS1_12"))

    # Check P_diss at 273.15 K and implied Delta H
    p273_mpa = float(10 ** brentq(lambda lp: eval_pt(273.15, 10 ** lp)[2], -2.5, 0.5))
    dh_cc = float(-pc.NkB * math.log((p273_mpa * 10.0) / Q2_P_EXP_BAR) / (1.0 / 273.15 - 1.0 / Q2_T_EXP))

    return {
        "label": label,
        "dipole_D": vdata["dipole_D"],
        "f_273K": f_273,
        "d_8i_273K": f_273["TS1_14i"] - f_273["CS1_14"],
        "d_8j_273K": f_273["TS1_14j"] - f_273["CS1_14"],
        "W_wyk_273K_kj": w_wyk,
        "df_anchor_Q2_kj": df_q2,
        "p_diss_273K_bar": p273_mpa * 10.0,
        "dh_cc_kj_mol": dh_cc,
        "diss_curve_P_MPa": [float(x) for x in p_mpa_curve],
        "diss_curve_T_K": t_diss_list,
        "diss_curve_phase": phase_diss_list,
        "transitions_along_diss": transitions_along_diss,
        "isothermal_scans": iso_trans,
        "occupancies_100MPa_280K": occ_100,
    }


def _ensure_ts1_wyckoff_caches() -> None:
    """Build missing TS-I Wyckoff 12a/12b and 14i/14j cached 3D fields if needed."""
    DEFAULT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    needed_12 = [
        DEFAULT_CACHE_DIR / f"TS1_c12_{tag}_s1_r{r}_h12_a36.npz"
        for tag in ("8fold", "2fold") for r in range(4)
    ]
    needed_14 = [
        DEFAULT_CACHE_DIR / f"TS1_c14_{tag}_s1_r{r}_h12_a36.npz"
        for tag in ("8i", "8j") for r in range(4)
    ]
    if all(p.exists() for p in needed_12 + needed_14):
        return
    print("Building missing TS-I Wyckoff 3D potential field caches...", flush=True)
    ts1 = generate_tip4pice_lattice("TS1", seed=1)
    pos, sizes, box = ts1.cage_centers, ts1.cage_types, np.diag(ts1.cell)

    def pbc_dist(a: np.ndarray, b: np.ndarray) -> float:
        d = a - b
        d -= box * np.round(d / box)
        return float(np.linalg.norm(d))

    idx_12a, idx_12b = [], []
    for i in ts1.cage_indices(12):
        n12 = sum(1 for j in range(len(pos)) if j != i and sizes[j] == 12 and pbc_dist(pos[i], pos[j]) < 7.2)
        (idx_12b if n12 == 4 else idx_12a).append(i)
    idx_8i, idx_8j = [], []
    for i in ts1.cage_indices(14):
        n15 = sum(1 for j in range(len(pos)) if j != i and sizes[j] == 15 and pbc_dist(pos[i], pos[j]) < 7.8)
        (idx_8j if n15 == 3 else idx_8i).append(i)

    for tag, idxs, prefix in (("8fold", idx_12a, "TS1_c12"), ("2fold", idx_12b, "TS1_c12"), ("8i", idx_8i, "TS1_c14"), ("8j", idx_8j, "TS1_c14")):
        for r in range(4):
            p = DEFAULT_CACHE_DIR / f"{prefix}_{tag}_s1_r{r}_h12_a36.npz"
            if not p.exists():
                env = extract_cage_environment(ts1, idxs[r])
                fld = build_cage_potential_field(env, spacing_aa=0.12, ewald_alpha=0.36)
                fld.save_npz(p)


def main() -> None:
    t0 = time.perf_counter()
    _ensure_ts1_wyckoff_caches()
    entries = {e.code: e for e in build_low_tc_library()}
    for e in entries.values():
        EOS_GUESTS[e.code] = e.to_eos_guest()

    hfc134a_opls = entries["CH2FCF3"].molecule
    hfc134a_gaff = _build_hfc134a_gaff()

    specs = [
        (0, "OPLS-AA (baseline)", hfc134a_opls, 1.0),
        (1, "GAFF (Wang 2004, mu=2.06D)", hfc134a_gaff, 1.0),
        (2, "OPLS-AA (Cage +1.0%)", hfc134a_opls, 1.010),
    ]
    print(f"Computing exact 9-cage multi-T histograms for 3 HFC-134a (CH2FCF3) models...")
    with ProcessPoolExecutor(max_workers=3, initializer=_init_worker) as pool:
        v_results = dict(pool.map(_eval_hfc134a_variant, specs))
    print(f"Histograms completed in {time.perf_counter() - t0:.1f}s.\n")

    analyses = {}
    for _, lbl, _, _ in specs:
        an = analyze_pt_behavior(lbl, v_results[lbl])
        analyses[lbl] = an
        tr_s = ", ".join(f"{t['P_MPa']:.1f} MPa ({t['T_K']:.2f} K): {t['from']}->{t['to']}" for t in an["transitions_along_diss"])
        print(
            f"=== {lbl} ===\n"
            f"  d8i={an['d_8i_273K']:+.2f}, d8j={an['d_8j_273K']:+.2f}, W_wyk={an['W_wyk_273K_kj']:.2f} kJ/mol\n"
            f"  Q2 anchor (283.19 K, 0.416 MPa): df={an['df_anchor_Q2_kj']:+.3f} kJ/mol | P_diss(273.15 K)={an['p_diss_273K_bar']:.3f} bar | dH={an['dh_cc_kj_mol']:.1f} kJ/mol\n"
            f"  Transitions along H-Lw-LHFC curve: {tr_s or 'None (up to 300 MPa)'}\n"
            f"  273.15 K scan: {' -> '.join(an['isothermal_scans']['273.15K']['seq'])} | {an['isothermal_scans']['273.15K']['transitions']}\n"
            f"  100 MPa, 280 K occupancies: TS1={ {k: round(v, 3) for k, v in an['occupancies_100MPa_280K']['TS1_cages'].items()} }\n"
        )

    # Render 2-panel Katsuta (2013) P-T comparison figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.4), dpi=180)

    # Panel A: Full P-T phase map for OPLS-AA (Q2-anchored) + Katsuta (2013) experimental points
    an_opls = analyses["OPLS-AA (baseline)"]
    f_by_t_opls = v_results["OPLS-AA (baseline)"]["f_by_T"]
    df_opls = an_opls["df_anchor_Q2_kj"]
    g_eos = EOS_GUESTS["CH2FCF3"]

    t_grid = np.linspace(265.0, 292.0, 109)
    p_grid = np.linspace(0.5, 300.0, 120)
    grid = np.zeros((len(p_grid), len(t_grid)), dtype=int)
    for it, T in enumerate(t_grid):
        fs = {k: v + df_opls for k, v in _interp_f(f_by_t_opls, float(T)).items()}
        for ip, p_mpa in enumerate(p_grid):
            p_pa = float(p_mpa) * 1e6
            fug, _, _ = eos.pr_eos_pure(float(T), p_pa, g_eos)
            mu = float(chempot.ideal_gas_chemical_potential(float(T), fug))
            dmu = {s: _dmu_struct(float(T), nw, cc, fs, mu) for s, (nw, cc) in FULL_CAGES.items()}
            st, _ = best_hydrate_structure(
                dmu, mu_e=mu_empty_at_pressure(p_pa), mu_water_ref=mu_water_ref_at_pressure(float(T), p_pa)
            )
            grid[ip, it] = PHASE_CODES["Water" if st is None else st]

    cmap = ListedColormap(PHASE_COLORS)
    ax1.pcolormesh(t_grid, p_grid, grid, cmap=cmap, vmin=0, vmax=4, shading="nearest")
    # Overlay experimental Q2 & Katsuta (2013) 65 MPa transition point!
    ax1.scatter([Q2_T_EXP], [Q2_P_EXP_BAR / 10.0], s=85, c="black", marker="s", zorder=6, label="Hashimoto (2010) $Q_2$ (283.19 K, 0.42 MPa)")
    ax1.errorbar(
        [KATSUTA_T_K], [KATSUTA_P_MPA], xerr=[0.2], yerr=[2.0],
        fmt="*", color="yellow", markeredgecolor="black", markersize=14, elinewidth=1.5, capsize=3, zorder=7,
        label="Katsuta (2013) exp. transition (65 MPa, 282.2 K)",
    )
    ax1.set_xlabel("Temperature $T$ [K]", fontsize=10.5)
    ax1.set_ylabel("Pressure $P$ [MPa]", fontsize=10.5)
    ax1.set_title("A. Predicted Pure HFC-134a $P$–$T$ Phase Map (OPLS-AA, $Q_2$-Anchored)", fontsize=10.5, fontweight="bold")
    ax1.set_xlim(265.0, 292.0)
    ax1.set_ylim(-6.0, 300.0)
    ax1.grid(True, alpha=0.25, color="black", ls=":")
    leg_patches = [
        Patch(facecolor=PHASE_COLORS[2], edgecolor="black", label="CS-II (sII)"),
        Patch(facecolor=PHASE_COLORS[3], edgecolor="black", label="TS-I (tetragonal)"),
        Patch(facecolor=PHASE_COLORS[1], edgecolor="black", label="CS-I (sI)"),
        Patch(facecolor=PHASE_COLORS[0], edgecolor="black", label="Liquid Water / Ice"),
    ]
    h1, l1 = ax1.get_legend_handles_labels()
    ax1.legend(handles=leg_patches + h1, fontsize=7.6, loc="lower left", framealpha=0.92)

    # Panel B: Zoomed H - Lw - LHFC three-phase dissociation curves comparing OPLS-AA, GAFF, +1% cage vs Katsuta (2013)
    styles = [
        ("OPLS-AA (baseline)", "OPLS-AA (baseline)", "#e15759", "-", 2.2),
        ("GAFF (Wang 2004, mu=2.06D)", r"GAFF (Wang 2004, $\mu = 2.06\,\mathrm{D}$)", "#4e79a7", "--", 2.0),
        ("OPLS-AA (Cage +1.0%)", "OPLS-AA (Cage +1.0%)", "#59a14f", "-.", 2.0),
    ]
    for key, disp_lbl, col, ls, lw in styles:
        an = analyses[key]
        ax2.plot(an["diss_curve_T_K"], an["diss_curve_P_MPa"], color=col, ls=ls, lw=lw, label=disp_lbl)
        for tr in an["transitions_along_diss"]:
            ax2.scatter([tr["T_K"]], [tr["P_MPa"]], color=col, edgecolor="black", s=65, zorder=6)
            if tr["from"] == "TS1" and tr["to"] == "CS1":
                xyoff = (-98, 8)
            elif tr["P_MPa"] > 180.0:
                xyoff = (10, -14)
            elif tr["P_MPa"] < 50.0:
                xyoff = (8, -16)
            else:
                xyoff = (8, -16)
            ax2.annotate(
                f"{tr['from']}→{tr['to']} ({tr['P_MPa']:.0f} MPa)",
                (tr["T_K"], tr["P_MPa"]),
                xytext=xyoff,
                textcoords="offset points",
                fontsize=7.8, color=col, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85),
            )

    ax2.scatter([Q2_T_EXP], [Q2_P_EXP_BAR / 10.0], s=80, c="black", marker="s", zorder=7, label="Hashimoto (2010) $Q_2$")
    ax2.errorbar(
        [KATSUTA_T_K], [KATSUTA_P_MPA], xerr=[0.1], yerr=[1.0],
        fmt="*", color="gold", markeredgecolor="black", markersize=15, elinewidth=1.5, capsize=3, zorder=8,
        label="Katsuta (2013) exp. (65±1 MPa, 282.2 K)",
    )
    ax2.set_xlabel("Three-phase dissociation temperature $T_{\\mathrm{diss}}$ [K]", fontsize=10.5)
    ax2.set_ylabel("Pressure $P$ [MPa]", fontsize=10.5)
    ax2.set_title(r"B. $H$–$L_w$–$L_{\mathrm{HFC}}$ Boundary & Slope Kink vs Katsuta (2013)", fontsize=10.5, fontweight="bold")
    ax2.set_xlim(274.2, 292.0)
    ax2.set_ylim(-6.0, 300.0)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=7.8, loc="upper right", framealpha=0.94)

    fig.suptitle(
        "High-Pressure Validation Against Katsuta et al. (2013): $Q_2$-Anchored Pure HFC-134a (CH2FCF3) Hydrate up to 300 MPa",
        fontsize=11.3, y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.945])
    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"Saved -> {OUT_PNG}")

    OUT_JSON.write_text(
        json.dumps(
            {
                "benchmarks": {
                    "Q2_Hashimoto2010": {"T_K": Q2_T_EXP, "P_MPa": Q2_P_EXP_BAR / 10.0},
                    "Transition_Katsuta2013": {"T_K": KATSUTA_T_K, "P_MPa": KATSUTA_P_MPA},
                },
                "analyses": analyses,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved -> {OUT_JSON} (elapsed {time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
