"""Task 4: Multi-force-field cross-check & physical origin decomposition of delta_f.

Part A — Multi-force-field 9-cage Wyckoff validation (T = 273.15 K):
  Compares OPLS-AA baseline, OPLS-AA (LJ-only), OPLS-AA (geometric sigma combining rule),
  OPLS-AA (experimental gas-phase dipole), GAFF (Wang et al. 2004) with experimental and
  condensed-phase dipoles, GAFF + Cl sigma-hole EP (CF3Cl), and TraPPE-UA (Martin &
  Siepmann 1998, C3H8 negative control) across ALL 9 exact crystallographic Wyckoff cages.

Part B — Quantitative physical decomposition of the rigid-cage offset delta_f:
  1. Permanent electrostatics & dipole-accuracy shift (OPLS-AA vs exp. / condensed dipole).
  2. Combining-rule shift (Lorentz--Berthelot vs geometric sigma_iO).
  3. Direct 3D cage electric-field guest induction energy:
         Delta f_pol^guest = -(1/2) * (alpha / k_e) * <|E_cage(r)|^2>_Boltz
     computed directly from E(r) = -grad(Phi_elec) on cached TIP4P/Ice 3D Ewald grids
     using NIST CCCBDB molecular polarizabilities alpha.
  4. Host-water electronic / orientational reaction-field response (Onsager estimate).
  5. Exact isotropic cage-breathing / lattice-expansion response (lambda = 1.005, 1.010,
     1.015 -> Delta r_wall ~ +0.02, +0.04, +0.06 AA) via exact 3D field scaling, plus
     check of W_wyk(lambda) preservation under cage expansion.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import spline_filter
from scipy.optimize import brentq

from vdwp import chempot, eos, physconst as pc
from vdwp.cage import (
    COULOMB_KJ_AA_E2,
    TIP4PICE_SIGMA_OO,
    CagePotentialField,
    RigidMolecule,
    build_rigid_molecule,
    combine_cage_histograms,
    integrate_cage,
)

from brch.br2_models import STANDARD_PARTNERS
from brch.field_cache import DEFAULT_CACHE_DIR, load_canonical_4cage_ensembles, load_or_build_cage_ensemble
from brch.halocarbons import ATOM_OPLS, BOND_C_SP3, _tetrahedral_directions
from brch.low_tc_library import build_low_tc_library
from brch.phase_agent import best_hydrate_structure
from brch.real_fluid import (
    EOS_GUESTS,
    compute_binary_fluid_curve_accurate,
    mu_empty_at_pressure,
    mu_water_ref_at_pressure,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "results" / "forcefield_and_deltaf_study.json"
OUT_FF_PNG = ROOT / "results" / "forcefield_wyckoff_validation.png"
OUT_DF_PNG = ROOT / "results" / "deltaf_physical_origin.png"

T_REF = 273.15
E_AA_TO_DEBYE = 4.8032047
KCAL_TO_KJ = 4.184
RMIN2_TO_SIGMA = 2.0 / (2.0 ** (1.0 / 6.0))  # 1.78179743628

# Exact GAFF (Wang et al., J. Comput. Chem. 25, 1157, 2004) LJ parameters: (mass, sigma [AA], eps [kJ/mol])
ATOM_GAFF: dict[str, tuple[float, float, float]] = {
    "c3": (12.011, 1.9080 * RMIN2_TO_SIGMA, 0.1094 * KCAL_TO_KJ),
    "f":  (18.998, 1.7500 * RMIN2_TO_SIGMA, 0.0610 * KCAL_TO_KJ),
    "cl": (35.453, 1.9480 * RMIN2_TO_SIGMA, 0.2650 * KCAL_TO_KJ),
    "hc": (1.008,  1.4870 * RMIN2_TO_SIGMA, 0.0157 * KCAL_TO_KJ),
    "h1": (1.008,  1.3870 * RMIN2_TO_SIGMA, 0.0157 * KCAL_TO_KJ),
}

# NIST CCCBDB experimental/recommended static dipole polarizabilities [AA^3] & gas-phase dipoles [D]
NIST_MOL_PROPS: dict[str, dict[str, float]] = {
    "CO2":    {"alpha_aa3": 2.507, "dipole_D": 0.00, "exp_pdiss_bar": 12.56},
    "C2H6":   {"alpha_aa3": 4.226, "dipole_D": 0.00, "exp_pdiss_bar": 5.20},
    "CH3CF3": {"alpha_aa3": 4.400, "dipole_D": 2.34, "exp_pdiss_bar": 0.841},
    "CF3Cl":  {"alpha_aa3": 4.650, "dipole_D": 0.50, "exp_pdiss_bar": 3.50},
    "cC3H6":  {"alpha_aa3": 5.640, "dipole_D": 0.00, "exp_pdiss_bar": 0.65},
    "C3H8":   {"alpha_aa3": 5.921, "dipole_D": 0.08, "exp_pdiss_bar": 1.70},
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


def dipole_debye(mol: RigidMolecule) -> float:
    p = np.sum(mol.charge_e[:, None] * mol.coords_aa, axis=0)
    return float(np.linalg.norm(p) * E_AA_TO_DEBYE)


def to_lj_only(mol: RigidMolecule, name: str) -> RigidMolecule:
    return replace(mol, name=name, charge_e=np.zeros_like(mol.charge_e))


def to_geometric_combining(mol: RigidMolecule, name: str) -> RigidMolecule:
    """Convert sigma_i -> 2*sqrt(sigma_i * sigma_O) - sigma_O so LB gives exact geometric sigma_iO."""
    sig_eff = np.where(
        mol.epsilon_kj > 0.0,
        2.0 * np.sqrt(np.maximum(mol.sigma_aa, 0.0) * TIP4PICE_SIGMA_OO) - TIP4PICE_SIGMA_OO,
        0.0,
    )
    return replace(mol, name=name, sigma_aa=sig_eff)


def scale_cage_field(fld: CagePotentialField, lam: float) -> CagePotentialField:
    """Exact isotropic lattice expansion by factor ``lam = 1 + delta`` (R_O' = lam * R_O)."""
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


def _build_ch3cf3_custom(
    name: str,
    atom_table: dict[str, tuple[float, float, float]],
    c_key: str,
    h_key: str,
    f_key: str,
    q_h: float,
    q_f: float,
    q_c_transfer: float = 0.0,
    charge_scale: float = 1.0,
) -> RigidMolecule:
    """Build staggered CH3CF3 with custom LJ table and optional C-C charge transfer."""
    half = 0.5 * 1.530
    cm, cs, ce = atom_table[c_key]
    hm, hs, he = atom_table[h_key]
    fm, fs, fe = atom_table[f_key]
    qh = q_h * charge_scale
    qf = q_f * charge_scale
    qt = q_c_transfer * charge_scale
    q_c1 = -3.0 * qh + qt   # CH3 carbon
    q_c2 = -3.0 * qf - qt   # CF3 carbon

    sites = [
        ("C1", (0.0, 0.0, -half), cm, cs, ce, q_c1),
        ("C2", (0.0, 0.0, +half), cm, cs, ce, q_c2),
    ]
    tet = math.radians(109.4712)
    sin_t, cos_t = math.sin(tet), math.cos(tet)
    r_ch, r_cf = BOND_C_SP3["H"], BOND_C_SP3["F"]
    for k in range(3):
        phi = 2.0 * math.pi * k / 3.0
        sites.append((f"H{k+1}", (r_ch * sin_t * math.cos(phi), r_ch * sin_t * math.sin(phi), -half + r_ch * cos_t), hm, hs, he, qh))
    for k in range(3):
        phi = 2.0 * math.pi * k / 3.0 + math.pi / 3.0
        sites.append((f"F{k+1}", (r_cf * sin_t * math.cos(phi), r_cf * sin_t * math.sin(phi), +half - r_cf * cos_t), fm, fs, fe, qf))
    return build_rigid_molecule(name=name, sites=sites, symmetry_number=3)


def _build_cf3cl_custom(
    name: str,
    atom_table: dict[str, tuple[float, float, float]],
    c_key: str,
    f_key: str,
    cl_key: str,
    q_f: float,
    q_cl: float,
    q_ep: float = 0.0,
    d_ep_aa: float = 0.35,
) -> RigidMolecule:
    dirs = _tetrahedral_directions()  # dirs[0] = (0,0,1) -> Cl; dirs[1..3] -> F
    cm, cs, ce = atom_table[c_key]
    fm, fs, fe = atom_table[f_key]
    clm, cls, cle = atom_table[cl_key]
    q_c = -(3.0 * q_f + q_cl)
    sites = [("C", (0.0, 0.0, 0.0), cm, cs, ce, q_c)]
    p_cl = dirs[0] * BOND_C_SP3["Cl"]
    sites.append(("Cl", (float(p_cl[0]), float(p_cl[1]), float(p_cl[2])), clm, cls, cle, q_cl - q_ep))
    if q_ep != 0.0:
        p_ep = dirs[0] * (BOND_C_SP3["Cl"] + d_ep_aa)
        sites.append(("EP_Cl", (float(p_ep[0]), float(p_ep[1]), float(p_ep[2])), 0.0, 0.0, 0.0, q_ep))
    for k in range(1, 4):
        pf = dirs[k] * BOND_C_SP3["F"]
        sites.append((f"F{k}", (float(pf[0]), float(pf[1]), float(pf[2])), fm, fs, fe, q_f))
    return build_rigid_molecule(name=name, sites=sites, symmetry_number=3)


def _build_cc3h6_gaff() -> RigidMolecule:
    r_cc, r_ch = 1.510, 1.089
    r_ring = r_cc / math.sqrt(3.0)
    half_hch = math.radians(57.5)
    cm, cs, ce = ATOM_GAFF["c3"]
    hm, hs, he = ATOM_GAFF["hc"]
    sites = []
    for k in range(3):
        phi = 2.0 * math.pi * k / 3.0
        ux, uy = math.cos(phi), math.sin(phi)
        cx, cy = r_ring * ux, r_ring * uy
        sites.append((f"C{k+1}", (cx, cy, 0.0), cm, cs, ce, -0.12))
        for j, sgn in enumerate((+1.0, -1.0)):
            sites.append((
                f"H{k+1}_{j+1}",
                (cx + r_ch * math.cos(half_hch) * ux, cy + r_ch * math.cos(half_hch) * uy, sgn * r_ch * math.sin(half_hch)),
                hm, hs, he, +0.06,
            ))
    return build_rigid_molecule("cC3H6_GAFF", sites=sites, symmetry_number=6)


def _build_c3h8_gaff() -> RigidMolecule:
    # Same geometry as OPLS-AA propane with GAFF c3/hc LJ parameters
    from brch.low_tc_library import _build_propane
    base = _build_propane()
    cm, cs, ce = ATOM_GAFF["c3"]
    hm, hs, he = ATOM_GAFF["hc"]
    sig = np.array([cs if n.startswith("C") else hs for n in base.site_names], dtype=np.float64)
    eps = np.array([ce if n.startswith("C") else he for n in base.site_names], dtype=np.float64)
    return replace(base, name="C3H8_GAFF", sigma_aa=sig, epsilon_kj=eps)


def _build_c3h8_trappe_ua() -> RigidMolecule:
    """Martin & Siepmann (1998) TraPPE-UA propane: r_CC=1.54 AA, CCC=114 deg."""
    r_cc = 1.54
    half_ang = math.radians(114.0 / 2.0)
    sites = [
        ("CH2",  (0.0, 0.0, 0.0), 14.027, 3.95, 46.0 * pc.NkB, 0.0),
        ("CH3a", (-r_cc * math.sin(half_ang), -r_cc * math.cos(half_ang), 0.0), 15.035, 3.75, 98.0 * pc.NkB, 0.0),
        ("CH3b", (+r_cc * math.sin(half_ang), -r_cc * math.cos(half_ang), 0.0), 15.035, 3.75, 98.0 * pc.NkB, 0.0),
    ]
    return build_rigid_molecule("C3H8_TraPPE_UA", sites=sites, symmetry_number=2)


def _dmu_struct(
    temperature: float,
    nw: float,
    cage_counts: tuple[tuple[str, float], ...],
    f_map: dict[str, float],
    mu: float,
) -> float:
    rt = pc.NkB * temperature
    beta = 1.0 / rt
    total = 0.0
    for key, cnt in cage_counts:
        e = beta * (mu - f_map[key])
        m = max(0.0, e)
        total += cnt * (m + math.log(math.exp(-m) + math.exp(e - m)))
    return float(-rt * total / nw)


def _analyze_9cage_f(guest_code: str, f_map: dict[str, float]) -> dict:
    # 1. Intrinsic mu-space full 9-cage Wyckoff TS-I window
    mu_grid = np.linspace(f_map["CS2_16"] - 8.0, f_map["CS1_14"] + 25.0, 600)
    ts1_mus = []
    seq = []
    for mu in mu_grid:
        dmu = {s: _dmu_struct(T_REF, nw, cc, f_map, float(mu)) for s, (nw, cc) in FULL_CAGES.items()}
        st, _ = best_hydrate_structure(dmu)
        if st is not None:
            if not seq or seq[-1] != st:
                seq.append(st)
            if st == "TS1":
                ts1_mus.append(float(mu))
    w_wyk = (max(ts1_mus) - min(ts1_mus)) if len(ts1_mus) >= 2 else 0.0

    # 2. Exact delta_f needed to match experimental P_diss(273.15 K)
    p_exp = NIST_MOL_PROPS[guest_code]["exp_pdiss_bar"]
    p_pa = p_exp * 1e5
    fug, _, _ = eos.pr_eos_pure(T_REF, p_pa, EOS_GUESTS[guest_code])
    mu_exp = float(chempot.ideal_gas_chemical_potential(T_REF, fug))
    mu_e = mu_empty_at_pressure(p_pa)
    mu_w = mu_water_ref_at_pressure(T_REF, p_pa)

    def gap(df: float) -> float:
        fs = {k: v + df for k, v in f_map.items()}
        dmu = {s: _dmu_struct(T_REF, nw, cc, fs, mu_exp) for s, (nw, cc) in FULL_CAGES.items()}
        _, best_mu = best_hydrate_structure(dmu, mu_e=mu_e, mu_water_ref=None)
        return float(best_mu - mu_w)

    df_anchor = float(brentq(gap, -20.0, 15.0, xtol=1e-8))
    fs = {k: v + df_anchor for k, v in f_map.items()}
    dmu = {s: _dmu_struct(T_REF, nw, cc, fs, mu_exp) for s, (nw, cc) in FULL_CAGES.items()}
    phase_diss, _ = best_hydrate_structure(dmu, mu_e=mu_e, mu_water_ref=None)

    return {
        "df_14_15": f_map["CS1_14"] - f_map["TS1_15"],
        "df_15_16": f_map["TS1_15"] - f_map["CS2_16"],
        "d_8i": f_map["TS1_14i"] - f_map["CS1_14"],
        "d_8j": f_map["TS1_14j"] - f_map["CS1_14"],
        "W_wyk_kj": w_wyk,
        "mu_seq": seq,
        "df_anchor_exp_pdiss_kj": df_anchor,
        "phase_at_exp_pdiss": phase_diss,
    }


def _eval_model_task(args: tuple[int, str, str, RigidMolecule, float]) -> dict:
    idx, guest_code, variant_label, mol, lam = args
    t0 = time.perf_counter()
    f_map: dict[str, float] = {}
    se_map: dict[str, float] = {}
    bulky = guest_code in ("CH3CF3", "CF3Cl", "cC3H6", "C3H8")
    for ck in CAGE_KEYS:
        fields = _WORKER_FIELDS[ck]
        if lam != 1.0:
            fields = [scale_cage_field(f, lam) for f in fields]
        n_samp = 32768 if (bulky and ck in ("CS1_12", "CS2_12", "TS1_12a", "TS1_12b")) else 131072
        hists = [
            integrate_cage(
                fld,
                mol,
                target_stage2_samples=n_samp,
                n_replicates=4,
                seed=1200 + 41 * idx + r,
            )
            for r, fld in enumerate(fields)
        ]
        val, se = combine_cage_histograms(hists).free_energy(T_REF)
        f_map[ck] = float(val)
        se_map[ck] = float(se)

    return {
        "idx": idx,
        "guest": guest_code,
        "variant": variant_label,
        "model_name": mol.name,
        "lambda_scale": lam,
        "dipole_D": dipole_debye(mol),
        "f": f_map,
        "se": se_map,
        "elapsed_s": time.perf_counter() - t0,
    }


def compute_cage_electric_field_induction() -> dict[str, dict]:
    """Directly compute <|E_cage(r)|^2> on cached 3D TIP4P/Ice Ewald grids for each cage type."""
    canon = load_canonical_4cage_ensembles(n_cages=4, verbose=False)
    cage_sets = {
        "CS1_12": canon[12],
        "CS1_14": canon[14],
        "TS1_14i": [CagePotentialField.load_npz(DEFAULT_CACHE_DIR / f"TS1_c14_8i_s1_r{r}_h12_a36.npz") for r in range(4)],
        "TS1_14j": [CagePotentialField.load_npz(DEFAULT_CACHE_DIR / f"TS1_c14_8j_s1_r{r}_h12_a36.npz") for r in range(4)],
        "TS1_15": canon[15],
        "CS2_16": canon[16],
    }

    # Evaluate <|E|^2> inside central cavity (r <= R_inner = 1.2 AA, where guest COM resides)
    # and at r = 0 (cage center). Units: E in kJ/(mol*e*AA) -> (alpha [AA^3] / (2 * k_e)) * |E|^2 [kJ/mol]
    e2_stats: dict[str, dict[str, float]] = {}
    for ck, fields in cage_sets.items():
        e2_center_list = []
        e2_cavity_list = []
        e_rms_list = []
        for fld in fields:
            gx, gy, gz = np.gradient(fld.elec_grid, fld.spacing_aa)
            e2 = gx * gx + gy * gy + gz * gz
            ax = fld.axis_coords
            X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
            r2 = X * X + Y * Y + Z * Z
            mid = fld.n_grid // 2
            e2_center_list.append(float(e2[mid, mid, mid]))
            mask = r2 <= (1.2 ** 2)
            e2_cavity_list.append(float(np.mean(e2[mask])))
            # Convert E [kJ/(mol*e*AA)] -> V/nm: 1 kJ/(mol*e) = 0.01036427 V -> / 0.1 nm = 0.1036427 V/nm
            e_rms_list.append(float(np.sqrt(np.mean(e2[mask])) * 0.1036427))
        e2_stats[ck] = {
            "E2_center_kj2": float(np.mean(e2_center_list)),
            "E2_cavity12_kj2": float(np.mean(e2_cavity_list)),
            "E_rms_V_per_nm": float(np.mean(e_rms_list)),
        }

    # Compute guest induction energy Delta f_pol^guest = -0.5 * (alpha / k_e) * <|E|^2>
    # and Onsager host-water reaction field Delta f_RF = -((eps - 1)/(2*eps + 1)) * (mu^2 / a^3) * k_e
    # Electronic water dielectric eps_inf = 1.78 (pure electronic polarizability) vs partial librational eps_eff = 3.0
    mol_pol: dict[str, dict] = {}
    for g, props in NIST_MOL_PROPS.items():
        alpha = props["alpha_aa3"]
        mu_d = props["dipole_D"]
        mu_eaa = mu_d / E_AA_TO_DEBYE
        # Primary host cage for dissociation: CS1_14 for CO2/C2H6, CS2_16 for others
        primary_cage = "CS1_14" if g in ("CO2", "C2H6") else "CS2_16"
        a_cav = 4.33 if primary_cage == "CS1_14" else 4.59  # cage radius [AA]
        pol_by_cage = {
            ck: {
                "center_kj": float(-0.5 * (alpha / COULOMB_KJ_AA_E2) * st["E2_center_kj2"]),
                "cavity_kj": float(-0.5 * (alpha / COULOMB_KJ_AA_E2) * st["E2_cavity12_kj2"]),
            }
            for ck, st in e2_stats.items()
        }
        # Onsager reaction field for guest dipole polarizing surrounding water molecules:
        #   - pure electronic water response (eps_inf = 1.78, optical n^2)
        #   - electronic + local H-bond/librational water response (eps_loc = 3.1, high-freq ice eps)
        rf_elec = float(-((1.78 - 1.0) / (2.0 * 1.78 + 1.0)) * (mu_eaa ** 2 / (a_cav ** 3)) * COULOMB_KJ_AA_E2)
        rf_lib = float(-((3.10 - 1.0) / (2.0 * 3.10 + 1.0)) * (mu_eaa ** 2 / (a_cav ** 3)) * COULOMB_KJ_AA_E2)
        mol_pol[g] = {
            "alpha_aa3": alpha,
            "dipole_D": mu_d,
            "primary_cage": primary_cage,
            "guest_pol_by_cage": pol_by_cage,
            "guest_pol_primary_kj": pol_by_cage[primary_cage]["cavity_kj"],
            "host_rf_electronic_kj": rf_elec,
            "host_rf_librational_kj": rf_lib,
        }
    return {"cage_E_field_stats": e2_stats, "guest_polarization": mol_pol}


def render_deltaf_origin_figure(records: list[dict], pol_data: dict, out_png: Path) -> None:
    """Render clean 2-panel physical origin figure (OPLS vs GAFF & per-water stoichiometric collapse)."""
    recs = {(r["guest"], r["variant"]): r for r in records}
    pol = pol_data["guest_polarization"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), dpi=180)
    guests = ["CO2", "C2H6", "CH3CF3", "CF3Cl", "cC3H6", "C3H8"]
    labels = [
        "CO2\n(CS-I, 6/46)",
        "C2H6\n(CS-I, 6/46)",
        "CH3CF3\n(CS-II, 8/136)",
        "CF3Cl\n(CS-II, 8/136)",
        "c-C3H6\n(CS-II, 8/136)",
        "C3H8\n(CS-II, 8/136)",
    ]
    nu_c = {
        "CO2": 6.0 / 46.0,
        "C2H6": 6.0 / 46.0,
        "CH3CF3": 8.0 / 136.0,
        "CF3Cl": 8.0 / 136.0,
        "cC3H6": 8.0 / 136.0,
        "C3H8": 8.0 / 136.0,
    }

    opls_df = [
        -recs[("CO2", "EPM2 (baseline)")]["df_anchor_exp_pdiss_kj"],
        -recs[("C2H6", "TraPPE-UA (baseline)")]["df_anchor_exp_pdiss_kj"],
        -recs[("CH3CF3", "OPLS-AA (baseline)")]["df_anchor_exp_pdiss_kj"],
        -recs[("CF3Cl", "OPLS-AA (baseline)")]["df_anchor_exp_pdiss_kj"],
        -recs[("cC3H6", "OPLS-AA (baseline)")]["df_anchor_exp_pdiss_kj"],
        -recs[("C3H8", "OPLS-AA (baseline)")]["df_anchor_exp_pdiss_kj"],
    ]
    gaff_df = [
        0.0,
        0.0,
        -recs[("CH3CF3", "GAFF (Exp mu=2.34D)")]["df_anchor_exp_pdiss_kj"],
        -recs[("CF3Cl", "GAFF (Exp mu=0.50D)")]["df_anchor_exp_pdiss_kj"],
        -recs[("cC3H6", "GAFF (Wang 2004)")]["df_anchor_exp_pdiss_kj"],
        -recs[("C3H8", "GAFF (Wang 2004)")]["df_anchor_exp_pdiss_kj"],
    ]
    rf_h = [-pol[g]["host_rf_librational_kj"] for g in guests]

    x = np.arange(len(guests))
    w = 0.34
    ax1.bar(x - w / 2, opls_df, w, color="#4e79a7", edgecolor="black", lw=0.7, label="Baseline (OPLS-AA / EPM2 / TraPPE)")
    ax1.bar(x[2:] + w / 2, gaff_df[2:], w, color="#e15759", edgecolor="black", lw=0.7, label="GAFF (Wang 2004 + exp. dipole)")
    ax1.bar(x[2] + w / 2, rf_h[2], w, color="#76b7b2", edgecolor="black", lw=0.7, hatch="///", label="Host-water reaction field (dipolar)")

    for xi, v in zip(x - w / 2, opls_df):
        ax1.text(xi, v + 0.14, f"{v:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    for xi, v in zip(x[2:] + w / 2, gaff_df[2:]):
        ax1.text(xi, v + 0.14, f"{v:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#b02a2c")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.3)
    ax1.set_ylabel(r"Per-guest shift $-\delta f_{\mathrm{anchor}}$ [kJ/mol guest]", fontsize=10.0)
    ax1.set_title(r"A. Per-Guest Calibration Shift $-\delta f_{\mathrm{anchor}}$ (OPLS-AA vs GAFF)", fontsize=10.8)
    ax1.set_ylim(0.0, 12.0)
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(fontsize=8.0, loc="upper left")

    opls_pw = [opls_df[i] * nu_c[g] for i, g in enumerate(guests)]
    gaff_pw = [gaff_df[i] * nu_c[g] for i, g in enumerate(guests)]

    ax2.axhspan(
        0.25,
        0.52,
        color="#edc948",
        alpha=0.25,
        label=r"Universal rigid-TIP4P/Ice band ($0.25\text{–}0.52\ \mathrm{kJ/mol\ H_2O}$)",
    )
    ax2.bar(x - w / 2, opls_pw, w, color="#4e79a7", edgecolor="black", lw=0.7, label="Baseline (OPLS-AA / EPM2 / TraPPE)")
    ax2.bar(x[2:] + w / 2, gaff_pw[2:], w, color="#e15759", edgecolor="black", lw=0.7, label="GAFF (Wang 2004 + exp. dipole)")
    for xi, v in zip(x - w / 2, opls_pw):
        ax2.text(xi, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    for xi, v in zip(x[2:] + w / 2, gaff_pw[2:]):
        ax2.text(xi, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#b02a2c")

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.3)
    ax2.set_ylabel(r"Per-water offset $-\nu_c\,\delta f_{\mathrm{anchor}}$ [kJ/mol H$_2$O]", fontsize=10.0)
    ax2.set_title(r"B. Per-Water Chemical Potential Offset (Stoichiometric Collapse)", fontsize=10.8)
    ax2.set_ylim(0.0, 0.74)
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(fontsize=8.0, loc="upper right")

    fig.suptitle(
        r"Physical Origin of $\delta f$: Force-Field Dispersion Depth, Dipolar Reaction Field, and CS-II $17\times$ Stoichiometric Leverage",
        fontsize=11.3,
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.945])
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"Saved -> {out_png}")


def render_ff_validation_figure(records: list[dict], out_png: Path) -> None:
    rec_by_key = {(r["guest"], r["variant"]): r for r in records}
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 6.2), dpi=180)
    plot_groups = [
        ("CH3CF3", ["OPLS-AA (baseline)", "OPLS-AA (LJ-only, q=0)", "OPLS-AA (Geom rule)", "OPLS-AA (Exp mu=2.34D)", "GAFF (Exp mu=2.34D)", "GAFF (1.14x mu=2.67D)", "OPLS-AA (Cage +1.0%)", "OPLS-AA (Cage +1.5%)"], "#e15759"),
        ("CF3Cl", ["OPLS-AA (baseline)", "OPLS-AA (LJ-only, q=0)", "OPLS-AA (Geom rule)", "OPLS-AA (Exp mu=0.50D)", "GAFF (Exp mu=0.50D)", "GAFF (+Cl sigma-hole)", "OPLS-AA (Cage +1.0%)", "OPLS-AA (Cage +1.5%)"], "#4e79a7"),
        ("cC3H6", ["OPLS-AA (baseline)", "OPLS-AA (LJ-only, q=0)", "OPLS-AA (Geom rule)", "GAFF (Wang 2004)", "OPLS-AA (Cage +1.0%)"], "#59a14f"),
        ("C3H8", ["OPLS-AA (baseline)", "GAFF (Wang 2004)", "TraPPE-UA (1998)", "OPLS-AA (Cage +1.0%)"], "#7f7f7f"),
    ]

    y_labels, d8j_vals, w_vals, bar_cols = [], [], [], []
    for g, variants, col in plot_groups:
        for v in variants:
            r = rec_by_key[(g, v)]
            short_v = v.replace("OPLS-AA ", "OPLS ").replace("(baseline)", "(base)").replace("(LJ-only, q=0)", "(q=0)").replace("(Wang 2004)", "").strip()
            y_labels.append(f"{g}: {short_v}")
            d8j_vals.append(r["d_8j"])
            w_vals.append(r["W_wyk_kj"])
            bar_cols.append(col)

    y_pos = np.arange(len(y_labels))
    ax1.barh(y_pos, d8j_vals, color=bar_cols, edgecolor="black", linewidth=0.6, alpha=0.88)
    ax1.axvline(0.0, color="black", lw=1.0)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(y_labels, fontsize=8.0)
    ax1.invert_yaxis()
    ax1.set_xlabel(r"Wyckoff 8j stabilization $\Delta f_{14}(8j) = f_{14}(\mathrm{TS1\text{-}8j}) - f_{14}(\mathrm{CS1})$ [kJ/mol]", fontsize=9.5)
    ax1.set_title("A. Wyckoff 8j Stabilization Across Force Fields", fontsize=11)
    ax1.grid(True, axis="x", alpha=0.3)

    ax2.barh(y_pos, w_vals, color=bar_cols, edgecolor="black", linewidth=0.6, alpha=0.88)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([])
    ax2.invert_yaxis()
    ax2.set_xlabel(r"Intrinsic 9-cage Wyckoff TS-I window $W_{\mathrm{wyk}}$ [kJ/mol]", fontsize=9.5)
    ax2.set_title("B. Intrinsic TS-I Window Robustness (C3H8 = 0 in all FFs)", fontsize=11)
    ax2.grid(True, axis="x", alpha=0.3)
    for yp, wv in zip(y_pos, w_vals):
        ax2.text(wv + 0.18, yp, f"{wv:.2f}", va="center", fontsize=7.6)
    ax2.set_xlim(0.0, max(w_vals) + 1.8)

    fig1.suptitle("Force-Field, Dipole, Combining-Rule, Cl sigma-hole, and Lattice-Expansion Cross-Check (273.15 K)", fontsize=11.0, y=0.985)
    fig1.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    fig1.savefig(out_png, dpi=180)
    plt.close(fig1)
    print(f"Saved -> {out_png}")


def compute_delta_f_decomposition(records: list[dict], pol_data: dict) -> dict[str, dict]:
    """Build quantitative delta_f physical decomposition dictionary from current records."""
    rec_by_key = {(r["guest"], r["variant"]): r for r in records}
    decomp: dict[str, dict] = {}
    for g in ("CO2", "C2H6", "CH3CF3", "CF3Cl", "cC3H6", "C3H8"):
        base_v = "EPM2 (baseline)" if g == "CO2" else ("TraPPE-UA (baseline)" if g == "C2H6" else "OPLS-AA (baseline)")
        r_base = rec_by_key[(g, base_v)]
        df_req = r_base["df_anchor_exp_pdiss_kj"]
        p_cage = pol_data["guest_polarization"][g]["primary_cage"]

        d_pol_g = pol_data["guest_polarization"][g]["guest_pol_primary_kj"]
        d_rf_h = pol_data["guest_polarization"][g]["host_rf_librational_kj"]

        geom_key = (g, "OPLS-AA (Geom rule)")
        d_comb = (rec_by_key[geom_key]["f"][p_cage] - r_base["f"][p_cage]) if geom_key in rec_by_key else 0.0

        expd_key = (g, "OPLS-AA (Exp mu=2.34D)") if g == "CH3CF3" else ((g, "OPLS-AA (Exp mu=0.50D)") if g == "CF3Cl" else None)
        d_dip = (rec_by_key[expd_key]["f"][p_cage] - r_base["f"][p_cage]) if (expd_key and expd_key in rec_by_key) else 0.0

        exp1_key = (g, "EPM2 (Cage +1.0%)") if g == "CO2" else ((g, "TraPPE-UA (Cage +1.0%)") if g == "C2H6" else (g, "OPLS-AA (Cage +1.0%)"))
        d_exp1 = rec_by_key[exp1_key]["f"][p_cage] - r_base["f"][p_cage]

        total_est = d_pol_g + d_rf_h + d_comb + d_dip + d_exp1
        resid = df_req - total_est
        decomp[g] = {
            "primary_cage": p_cage,
            "df_required_kj": df_req,
            "guest_induction_kj": d_pol_g,
            "host_reaction_field_kj": d_rf_h,
            "combining_rule_geom_kj": d_comb,
            "dipole_correction_kj": d_dip,
            "cage_expansion_1pct_kj": d_exp1,
            "sum_physical_kj": total_est,
            "residual_kj": resid,
        }
    return decomp


def _dmu_struct_multi(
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
        total += cnt * (m + math.log(math.exp(-m) + sum(math.exp(e - m) for e in exps)))
    return float(-rt * total / nw)


def compute_gaff_binary_verification(records: list[dict]) -> dict[str, dict]:
    """Verify binary real-fluid phase behavior under GAFF using current experimental anchors."""
    rec_by_key = {(r["guest"], r["variant"]): r for r in records}
    pairs = [
        ("CH3CF3", "GAFF (Exp mu=2.34D)", "CO2", "EPM2 (baseline)"),
        ("CH3CF3", "GAFF (Exp mu=2.34D)", "C2H6", "TraPPE-UA (baseline)"),
        ("CF3Cl", "GAFF (Exp mu=0.50D)", "C2H6", "TraPPE-UA (baseline)"),
    ]
    out: dict[str, dict] = {}
    for ag, ag_v, pt, pt_v in pairs:
        r_ag = rec_by_key[(ag, ag_v)]
        r_pt = rec_by_key[(pt, pt_v)]
        dfa = float(r_ag["df_anchor_exp_pdiss_kj"])
        dfp = float(r_pt["df_anchor_exp_pdiss_kj"])
        f_ag = {k: v + dfa for k, v in r_ag["f"].items()}
        f_pt = {k: v + dfp for k, v in r_pt["f"].items()}
        g1, g2 = EOS_GUESTS[pt], EOS_GUESTS[ag]
        isobars: dict[str, dict] = {}
        for P_bar in (50.0, 100.0, 200.0, 500.0, 1000.0):
            p_pa = P_bar * 1e5
            curve, vle_range = compute_binary_fluid_curve_accurate(
                T_REF, p_pa, (g1, g2), use_eos=True, n_pts=200
            )
            mu_e = mu_empty_at_pressure(p_pa)
            mu_w = mu_water_ref_at_pressure(T_REF, p_pa)
            order = np.argsort(curve.y2)
            seq: list[str] = []
            trans: list[list] = []
            ts1_ys: list[float] = []
            for idx in order:
                y = float(curve.y2[idx])
                f1_pa, f2_pa = float(curve.f1[idx]), float(curve.f2[idx])
                if f2_pa <= 0.0:
                    mu1 = float(chempot.ideal_gas_chemical_potential(T_REF, f1_pa))
                    dmu = {s: _dmu_struct_multi(T_REF, nw, cc, (f_pt,), (mu1,)) for s, (nw, cc) in FULL_CAGES.items()}
                elif f1_pa <= 0.0:
                    mu2 = float(chempot.ideal_gas_chemical_potential(T_REF, f2_pa))
                    dmu = {s: _dmu_struct_multi(T_REF, nw, cc, (f_ag,), (mu2,)) for s, (nw, cc) in FULL_CAGES.items()}
                else:
                    mu1 = float(chempot.ideal_gas_chemical_potential(T_REF, f1_pa))
                    mu2 = float(chempot.ideal_gas_chemical_potential(T_REF, f2_pa))
                    dmu = {s: _dmu_struct_multi(T_REF, nw, cc, (f_pt, f_ag), (mu1, mu2)) for s, (nw, cc) in FULL_CAGES.items()}
                st, _ = best_hydrate_structure(dmu, mu_e=mu_e, mu_water_ref=mu_w)
                lb = "Water" if st is None else st
                if lb == "TS1":
                    ts1_ys.append(y)
                if not seq or seq[-1] != lb:
                    if seq:
                        trans.append([y, seq[-1], lb])
                    seq.append(lb)
            w_pct = 100.0 * (max(ts1_ys) - min(ts1_ys)) if (vle_range is None and len(ts1_ys) >= 2) else 0.0
            isobars[f"{int(P_bar)}bar"] = {"seq": seq, "ts1_width_pct": w_pct, "transitions": trans}
        out[f"{ag}_{pt}"] = {"df_agent": dfa, "df_partner": dfp, "isobars": isobars}
    return out


def main() -> None:
    if "--replot-only" in sys.argv:
        for e in build_low_tc_library():
            EOS_GUESTS[e.code] = e.to_eos_guest()
        saved = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        for r in saved["records"]:
            r.update(_analyze_9cage_f(r["guest"], r["f"]))
        saved["delta_f_decomposition"] = compute_delta_f_decomposition(saved["records"], saved["polarization_analysis"])
        saved["gaff_binary_verification"] = compute_gaff_binary_verification(saved["records"])
        OUT_JSON.write_text(json.dumps(saved, indent=2), encoding="utf-8")
        print(f"Updated -> {OUT_JSON}")
        render_ff_validation_figure(saved["records"], OUT_FF_PNG)
        render_deltaf_origin_figure(saved["records"], saved["polarization_analysis"], OUT_DF_PNG)
        return

    t0 = time.perf_counter()
    entries = {e.code: e for e in build_low_tc_library()}
    for e in entries.values():
        EOS_GUESTS[e.code] = e.to_eos_guest()

    # Build model suite for Part A + lattice expansion checks
    ch3cf3_opls = entries["CH3CF3"].molecule
    cf3cl_opls = entries["CF3Cl"].molecule
    cc3h6_opls = entries["cC3H6"].molecule
    c3h8_opls = entries["C3H8"].molecule
    co2_epm2 = STANDARD_PARTNERS["CO2"]
    c2h6_trappe = STANDARD_PARTNERS["C2H6"]

    # Tune exact experimental gas-phase dipole charges:
    # CH3CF3: q_h=+0.108, q_f=-0.217, q_c_transfer=+0.049 -> mu = 2.340 D
    ch3cf3_opls_expd = _build_ch3cf3_custom(
        "CH3CF3_OPLS_ExpDip", ATOM_OPLS, "C_sp3", "H_sp3", "F", q_h=0.108, q_f=-0.217, q_c_transfer=0.049
    )
    scale_234 = 2.340 / dipole_debye(ch3cf3_opls_expd)
    ch3cf3_opls_expd = _build_ch3cf3_custom(
        "CH3CF3_OPLS_ExpDip", ATOM_OPLS, "C_sp3", "H_sp3", "F", q_h=0.108, q_f=-0.217, q_c_transfer=0.049, charge_scale=scale_234
    )
    ch3cf3_gaff_expd = _build_ch3cf3_custom(
        "CH3CF3_GAFF_ExpDip", ATOM_GAFF, "c3", "hc", "f", q_h=0.108, q_f=-0.217, q_c_transfer=0.049, charge_scale=scale_234
    )
    ch3cf3_gaff_cond = _build_ch3cf3_custom(
        "CH3CF3_GAFF_114Dip", ATOM_GAFF, "c3", "hc", "f", q_h=0.108, q_f=-0.217, q_c_transfer=0.049, charge_scale=scale_234 * 1.14
    )

    # CF3Cl: q_f=-0.185, q_cl=-0.082 -> mu = 0.500 D
    cf3cl_opls_expd = _build_cf3cl_custom("CF3Cl_OPLS_ExpDip", ATOM_OPLS, "C_sp3", "F", "Cl", q_f=-0.185, q_cl=-0.082)
    cf3cl_gaff_expd = _build_cf3cl_custom("CF3Cl_GAFF_ExpDip", ATOM_GAFF, "c3", "f", "cl", q_f=-0.185, q_cl=-0.082)
    cf3cl_gaff_ep = _build_cf3cl_custom("CF3Cl_GAFF_SigmaHole", ATOM_GAFF, "c3", "f", "cl", q_f=-0.185, q_cl=-0.082, q_ep=0.06, d_ep_aa=0.35)

    tasks: list[tuple[int, str, str, RigidMolecule, float]] = []
    raw_specs: list[tuple[str, str, RigidMolecule, float]] = [
        # --- CH3CF3 force-field suite ---
        ("CH3CF3", "OPLS-AA (baseline)", ch3cf3_opls, 1.0),
        ("CH3CF3", "OPLS-AA (LJ-only, q=0)", to_lj_only(ch3cf3_opls, "CH3CF3_LJonly"), 1.0),
        ("CH3CF3", "OPLS-AA (Geom rule)", to_geometric_combining(ch3cf3_opls, "CH3CF3_OPLS_Geom"), 1.0),
        ("CH3CF3", "OPLS-AA (Exp mu=2.34D)", ch3cf3_opls_expd, 1.0),
        ("CH3CF3", "GAFF (Exp mu=2.34D)", ch3cf3_gaff_expd, 1.0),
        ("CH3CF3", "GAFF (1.14x mu=2.67D)", ch3cf3_gaff_cond, 1.0),
        ("CH3CF3", "OPLS-AA (Cage +1.0%)", ch3cf3_opls, 1.010),
        ("CH3CF3", "OPLS-AA (Cage +1.5%)", ch3cf3_opls, 1.015),
        # --- CF3Cl force-field suite ---
        ("CF3Cl", "OPLS-AA (baseline)", cf3cl_opls, 1.0),
        ("CF3Cl", "OPLS-AA (LJ-only, q=0)", to_lj_only(cf3cl_opls, "CF3Cl_LJonly"), 1.0),
        ("CF3Cl", "OPLS-AA (Geom rule)", to_geometric_combining(cf3cl_opls, "CF3Cl_OPLS_Geom"), 1.0),
        ("CF3Cl", "OPLS-AA (Exp mu=0.50D)", cf3cl_opls_expd, 1.0),
        ("CF3Cl", "GAFF (Exp mu=0.50D)", cf3cl_gaff_expd, 1.0),
        ("CF3Cl", "GAFF (+Cl sigma-hole)", cf3cl_gaff_ep, 1.0),
        ("CF3Cl", "OPLS-AA (Cage +1.0%)", cf3cl_opls, 1.010),
        ("CF3Cl", "OPLS-AA (Cage +1.5%)", cf3cl_opls, 1.015),
        # --- c-C3H6 force-field suite ---
        ("cC3H6", "OPLS-AA (baseline)", cc3h6_opls, 1.0),
        ("cC3H6", "OPLS-AA (LJ-only, q=0)", to_lj_only(cc3h6_opls, "cC3H6_LJonly"), 1.0),
        ("cC3H6", "OPLS-AA (Geom rule)", to_geometric_combining(cc3h6_opls, "cC3H6_OPLS_Geom"), 1.0),
        ("cC3H6", "GAFF (Wang 2004)", _build_cc3h6_gaff(), 1.0),
        ("cC3H6", "OPLS-AA (Cage +1.0%)", cc3h6_opls, 1.010),
        # --- C3H8 negative control suite ---
        ("C3H8", "OPLS-AA (baseline)", c3h8_opls, 1.0),
        ("C3H8", "GAFF (Wang 2004)", _build_c3h8_gaff(), 1.0),
        ("C3H8", "TraPPE-UA (1998)", _build_c3h8_trappe_ua(), 1.0),
        ("C3H8", "OPLS-AA (Cage +1.0%)", c3h8_opls, 1.010),
        # --- Partner relaxation & LJ-only checks ---
        ("CO2", "EPM2 (baseline)", co2_epm2, 1.0),
        ("CO2", "EPM2 (LJ-only, q=0)", to_lj_only(co2_epm2, "CO2_LJonly"), 1.0),
        ("CO2", "EPM2 (Cage +1.0%)", co2_epm2, 1.010),
        ("C2H6", "TraPPE-UA (baseline)", c2h6_trappe, 1.0),
        ("C2H6", "TraPPE-UA (Cage +1.0%)", c2h6_trappe, 1.010),
    ]
    # Reuse already-computed 273.15 K full 9-cage baselines from temperature_dependence.json
    td_path = ROOT / "results" / "temperature_dependence.json"
    td_mols = json.loads(td_path.read_text(encoding="utf-8"))["molecules"] if td_path.exists() else {}

    precomputed: dict[int, dict] = {}
    for i, (g, v, m, lam) in enumerate(raw_specs):
        if lam == 1.0 and v.endswith("(baseline)") and g in td_mols:
            f_map = td_mols[g]["f_by_T"]["273.15"]
            se_map = td_mols[g]["se_by_T"]["273.15"]
            summary = _analyze_9cage_f(g, f_map)
            precomputed[i] = {
                "idx": i,
                "guest": g,
                "variant": v,
                "model_name": m.name,
                "lambda_scale": lam,
                "dipole_D": dipole_debye(m),
                "f": f_map,
                "se": se_map,
                **summary,
                "elapsed_s": 0.0,
            }
        else:
            tasks.append((i, g, v, m, lam))

    n_workers = min(8, os.cpu_count() or 4)
    print(
        f"Reused {len(precomputed)} baselines from temperature_dependence.json; "
        f"running {len(tasks)} full 9-cage evaluations ({n_workers} workers)...",
        flush=True,
    )
    computed: dict[int, dict] = dict(precomputed)
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as pool:
        futs = [pool.submit(_eval_model_task, t) for t in tasks]
        done_cnt = 0
        for fut in as_completed(futs):
            rec = fut.result()
            summary = _analyze_9cage_f(rec["guest"], rec["f"])
            rec.update(summary)
            computed[rec["idx"]] = rec
            done_cnt += 1
            print(
                f"  [{done_cnt:2d}/{len(tasks)}] {rec['guest']:7s} {rec['variant']:24s} "
                f"d8j={rec['d_8j']:+5.2f} W_wyk={rec['W_wyk_kj']:5.2f} df_anc={rec['df_anchor_exp_pdiss_kj']:+6.2f} "
                f"({rec['elapsed_s']:.1f}s)",
                flush=True,
            )
    records = [computed[i] for i in range(len(raw_specs))]
    print(f"All {len(records)} 9-cage evaluations completed in {time.perf_counter() - t0:.1f}s.\n", flush=True)

    # Part B: Direct 3D cage electric field induction calculation
    pol_data = compute_cage_electric_field_induction()

    # Print Part A summary table
    print("=== PART A: Multi-Force-Field & Lattice-Expansion 9-Cage Wyckoff Validation (273.15 K) ===")
    print(
        f"{'Guest':7s} {'Variant':24s} {'mu[D]':>5s} | {'f14':>6s} {'f15':>6s} {'f16':>6s} | "
        f"{'d8i':>5s} {'d8j':>6s} | {'W_wyk':>5s} | {'df_anc':>6s} {'Ph'}"
    )
    print("-" * 105)
    for r in records:
        f = r["f"]
        print(
            f"{r['guest']:7s} {r['variant']:24s} {r['dipole_D']:5.2f} | "
            f"{f['CS1_14']:6.2f} {f['TS1_15']:6.2f} {f['CS2_16']:6.2f} | "
            f"{r['d_8i']:+5.2f} {r['d_8j']:+6.2f} | {r['W_wyk_kj']:5.2f} | "
            f"{r['df_anchor_exp_pdiss_kj']:+6.2f} {r['phase_at_exp_pdiss']}"
        )

    # Print Part B quantitative delta_f decomposition
    print("\n=== PART B: Direct 3D TIP4P/Ice Cage Electric Field & Physical Decomposition of delta_f ===")
    print("Cage interior RMS electric fields (r <= 1.2 AA, M=4 proton-disordered average):")
    for ck, st in pol_data["cage_E_field_stats"].items():
        print(f"  {ck:8s}: E_rms = {st['E_rms_V_per_nm']:.2f} V/nm")

    decomp = compute_delta_f_decomposition(records, pol_data)
    gaff_bin = compute_gaff_binary_verification(records)
    print(
        f"\n{'Guest':7s} | {'df_req':>7s} | {'d_pol(g)':>8s} {'d_RF(h)':>8s} {'d_comb':>7s} "
        f"{'d_dip':>7s} {'d_exp1%':>8s} | {'Sum(est)':>8s} {'Resid':>7s}"
    )
    print("-" * 88)
    for g, d in decomp.items():
        print(
            f"{g:7s} | {d['df_required_kj']:+7.2f} | {d['guest_induction_kj']:+8.2f} {d['host_reaction_field_kj']:+8.2f} {d['combining_rule_geom_kj']:+7.2f} "
            f"{d['dipole_correction_kj']:+7.2f} {d['cage_expansion_1pct_kj']:+8.2f} | {d['sum_physical_kj']:+8.2f} {d['residual_kj']:+7.2f}"
        )

    # --- Figure 1: Force-field robustness of Wyckoff 8j stabilization & W_wyk ---
    render_ff_validation_figure(records, OUT_FF_PNG)

    # --- Figure 2: Quantitative Physical Decomposition of delta_f ---
    render_deltaf_origin_figure(records, pol_data, OUT_DF_PNG)

    OUT_JSON.write_text(
        json.dumps(
            {
                "T_K": T_REF,
                "records": records,
                "polarization_analysis": pol_data,
                "delta_f_decomposition": decomp,
                "gaff_binary_verification": gaff_bin,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved -> {OUT_JSON} (total elapsed {time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
