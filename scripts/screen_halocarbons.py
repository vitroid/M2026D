"""Stage 2b: High-throughput 4-cage screening of 31 real halocarbons & controls.

Evaluates:
  1. Proton-disorder-averaged (M=4) 4-cage free energies f_12, f_14, f_15, f_16 at 273.15 K
  2. Pure-component selectivity (validation against experimental CS-I/CS-II + TS-I margin)
  3. Binary mixed-hydrate Phase Change Agent behavior with CH4, Xe, CO2, Ar, N2, C2H6
     at P = 10, 30, 50 bar (both with realistic P_sat ceiling and unbounded)
  4. MT2022 structure-selectivity plane plot + summary table.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from vdwp import crystals
from vdwp.cage import CagePotentialField, RigidMolecule, combine_cage_histograms, integrate_cage

from brch.br2_models import STANDARD_PARTNERS
from brch.field_cache import load_canonical_4cage_ensembles
from brch.halocarbons import build_halocarbon_library
from brch.phase_agent import evaluate_binary_transitions, evaluate_pure_selectivity

T_STUDY = 273.15
ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "results" / "halocarbon_screening.json"
OUT_PNG = ROOT / "results" / "halocarbon_mt2022_map.png"
BR2_JSON = ROOT / "results" / "br2_study.json"


def compute_4cage_f(
    mol: RigidMolecule,
    ensembles: dict[int, list[CagePotentialField]],
    target_stage2_samples: int = 131_072,
) -> tuple[dict[int, float], dict[int, float], float]:
    t0 = time.perf_counter()
    f_map: dict[int, float] = {}
    se_map: dict[int, float] = {}
    for ct, fields in ensembles.items():
        histos = [
            integrate_cage(
                fld,
                mol,
                target_stage2_samples=target_stage2_samples,
                n_replicates=4,
                seed=4096 + idx * 131,
            )
            for idx, fld in enumerate(fields)
        ]
        ens = combine_cage_histograms(histos)
        fc, se = ens.free_energy(T_STUDY)
        f_map[ct] = fc
        se_map[ct] = se
    return f_map, se_map, time.perf_counter() - t0


def plot_mt2022_map(records: list[dict], out_path: Path) -> None:
    """Plot screened halocarbons on the MT2022 Figure 1 structure-selectivity plane."""
    from itertools import combinations

    fig, ax = plt.subplots(figsize=(7.5, 6.8))
    mu_e = crystals.mu_e
    x_grid = np.linspace(-0.25, 0.75, 200)
    y_grid = np.linspace(-0.25, 0.75, 200)

    for s1, s2 in combinations(crystals.names, 2):
        A = crystals.ratios[s1][0] - crystals.ratios[s2][0]
        B = crystals.ratios[s1][1] - crystals.ratios[s2][1]
        C = mu_e[s1] - mu_e[s2]
        if A == 0 and B == 0:
            continue
        if A == 0:
            ax.plot(x_grid, np.full_like(x_grid, -C / B), "--", color="gray", lw=0.9, alpha=0.6)
        elif B == 0:
            ax.plot(np.full_like(y_grid, -C / A), y_grid, "--", color="gray", lw=0.9, alpha=0.6)
        else:
            ax.plot(x_grid, (-C - A * x_grid) / B, "--", color="gray", lw=0.9, alpha=0.6)

    # Shade exact stable phase regions on (X, Y) plane
    XX, YY = np.meshgrid(np.linspace(-0.2, 0.7, 300), np.linspace(-0.2, 0.7, 300))
    # Relative to HS1: mu_S - mu_HS1 = (mu_e[S] - mu_e[HS1]) + r1*X + r2*Y
    phase_idx = np.zeros_like(XX, dtype=int)
    vals = []
    for s in crystals.names:
        r1, r2, _ = crystals.ratios[s]
        vals.append((mu_e[s] - mu_e["HS1"]) + r1 * XX + r2 * YY)
    phase_idx = np.argmin(np.stack(vals, axis=0), axis=0)
    ax.contourf(
        XX, YY, phase_idx, levels=[-0.5, 0.5, 1.5, 2.5, 3.5],
        colors=["#d8f3dc", "#d0e1f9", "#fde2e4", "#fff1c1"], alpha=0.65,
    )
    ax.contour(XX, YY, phase_idx, levels=[0.5, 1.5, 2.5], colors="black", linewidths=1.3)

    ax.text(-0.08, 0.58, "CS-I", fontsize=14, fontweight="bold", color="#1b4332")
    ax.text(0.50, -0.05, "CS-II", fontsize=14, fontweight="bold", color="#1d3557")
    ax.text(0.18, 0.50, "TS-I", fontsize=14, fontweight="bold", color="#9d0208")
    ax.text(0.52, 0.58, "HS-I", fontsize=14, fontweight="bold", color="#7f4f24")

    colors = {
        "C1-HFC": "#2a9d8f",
        "C1-PFC": "#264653",
        "C1-Cl": "#457b9d",
        "C1-Br": "#e76f51",
        "C1-I": "#d62828",
        "C1-HCFC": "#6a4c93",
        "C1-CFC": "#8d99ae",
        "C1-Halon": "#f4a261",
        "C2-HFO": "#e63946",
        "C2-Cl-alkene": "#c1121f",
        "C2-PFC-alkene": "#fb8500",
        "C2-HFC": "#118ab2",
        "C2-PFC": "#073b4c",
        "C2-Cl": "#3a86ff",
        "Control-Halogen": "#000000",
        "Control-SF6": "#555555",
    }

    for rec in records:
        x, y = rec["xy_at_sat"]
        if not (-0.25 <= x <= 0.75 and -0.25 <= y <= 0.75):
            continue
        col = colors.get(rec["family"], "#333333")
        is_hit = rec["max_capped_transitions"] >= 2 or rec["any_ts1_visited"]
        marker = "*" if is_hit else "o"
        ms = 140 if is_hit else 45
        ax.scatter(x, y, s=ms, c=col, marker=marker, edgecolors="black", linewidths=0.7, zorder=5)
        ax.annotate(
            rec["code"],
            (x, y),
            xytext=(4, 3),
            textcoords="offset points",
            fontsize=7.5,
            fontweight="bold" if is_hit else "normal",
        )

    ax.set_xlim(-0.20, 0.70)
    ax.set_ylim(-0.20, 0.70)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$(\Delta\mu_c^{\mathrm{CS1}} - \Delta\mu_c^{\mathrm{HS1}})\;/\;\mathrm{kJ\,mol^{-1}}$", fontsize=11)
    ax.set_ylabel(r"$(\Delta\mu_c^{\mathrm{CS2}} - \Delta\mu_c^{\mathrm{HS1}})\;/\;\mathrm{kJ\,mol^{-1}}$", fontsize=11)
    ax.set_title("Real Halocarbons on the MT2022 Structure-Selectivity Plane (273.15 K)", fontsize=12)
    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


# Worker globals for ProcessPoolExecutor (each worker loads cached fields once)
_WORKER_ENSEMBLES: dict[int, list[CagePotentialField]] | None = None
_WORKER_PARTNER_F: dict[str, dict[int, float]] | None = None


def _init_worker(partner_f: dict[str, dict[int, float]]) -> None:
    global _WORKER_ENSEMBLES, _WORKER_PARTNER_F
    _WORKER_ENSEMBLES = load_canonical_4cage_ensembles(
        n_cages=4, spacing_aa=0.12, ewald_alpha=0.36, verbose=False
    )
    _WORKER_PARTNER_F = partner_f


def _screen_one_entry(entry_idx: int) -> tuple[int, dict]:
    assert _WORKER_ENSEMBLES is not None and _WORKER_PARTNER_F is not None
    entry = build_halocarbon_library()[entry_idx]
    fm, sem, dt = compute_4cage_f(entry.molecule, _WORKER_ENSEMBLES, target_stage2_samples=131_072)
    pure = evaluate_pure_selectivity(entry.code, fm, T_STUDY, p_sat_pa=entry.p_sat_273k_pa)

    binary_res: dict[str, dict] = {}
    best_cap_desc = "-"
    best_cap_score = (-1, -1)
    best_uncap_desc = "-"
    best_uncap_score = (-1, -1)
    any_ts1 = pure.phase_at_sat == "TS1" or ("TS1" in pure.phases_unbounded)
    max_cap_trans = 0
    max_uncap_trans = 0

    for pname in ["CH4", "Xe", "CO2", "Ar", "N2", "C2H6"]:
        for P_bar in [10.0, 30.0, 50.0]:
            r_cap = evaluate_binary_transitions(
                pname,
                _WORKER_PARTNER_F[pname],
                entry.code,
                fm,
                temperature=T_STUDY,
                pressure_pa=P_bar * 1e5,
                agent_p_sat_pa=entry.p_sat_273k_pa,
            )
            r_unc = evaluate_binary_transitions(
                pname,
                _WORKER_PARTNER_F[pname],
                entry.code,
                fm,
                temperature=T_STUDY,
                pressure_pa=P_bar * 1e5,
                agent_p_sat_pa=None,
            )
            key = f"{pname}_{int(P_bar)}bar"
            binary_res[key] = {
                "capped_seq": list(r_cap.phase_sequence),
                "capped_n_trans": r_cap.n_transitions,
                "capped_ts1": r_cap.ts1_visited,
                "capped_transitions": r_cap.transition_points,
                "uncapped_seq": list(r_unc.phase_sequence),
                "uncapped_n_trans": r_unc.n_transitions,
                "uncapped_ts1": r_unc.ts1_visited,
            }
            if r_cap.ts1_visited or r_unc.ts1_visited:
                any_ts1 = True
            max_cap_trans = max(max_cap_trans, r_cap.n_transitions)
            max_uncap_trans = max(max_uncap_trans, r_unc.n_transitions)

            sc_cap = (int(r_cap.ts1_visited), r_cap.n_transitions)
            if sc_cap > best_cap_score and r_cap.n_transitions > 0:
                best_cap_score = sc_cap
                best_cap_desc = f"{pname}@{int(P_bar)}b:{'->'.join(r_cap.phase_sequence)}"

            sc_unc = (int(r_unc.ts1_visited), r_unc.n_transitions)
            if sc_unc > best_uncap_score and r_unc.n_transitions > 0:
                best_uncap_score = sc_unc
                best_uncap_desc = f"{pname}@{int(P_bar)}b:{'->'.join(r_unc.phase_sequence)}"

    rec = {
        "code": entry.code,
        "formula": entry.formula,
        "family": entry.family,
        "exp_pure_structure": entry.exp_pure_structure,
        "p_sat_bar": None if entry.p_sat_273k_pa is None else entry.p_sat_273k_pa / 1e5,
        "p_diss_bar": None if pure.p_diss_pa is None else pure.p_diss_pa / 1e5,
        "phase_at_diss": pure.phase_at_diss,
        "phase_at_sat": pure.phase_at_sat,
        "phases_below_sat": list(pure.phases_below_sat),
        "phases_unbounded": list(pure.phases_unbounded),
        "ts1_margin_at_sat_kj": pure.ts1_margin_at_sat_kj,
        "xy_at_sat": list(pure.xy_at_sat),
        "f_cages": fm,
        "se_cages": sem,
        "elapsed_s": dt,
        "any_ts1_visited": any_ts1,
        "max_capped_transitions": max_cap_trans,
        "max_uncapped_transitions": max_uncap_trans,
        "best_capped_mix": best_cap_desc,
        "best_uncapped_mix": best_uncap_desc,
        "binary": binary_res,
    }
    return entry_idx, rec


def main() -> None:
    t0_all = time.perf_counter()
    ensembles = load_canonical_4cage_ensembles(n_cages=4, spacing_aa=0.12, ewald_alpha=0.36, verbose=False)

    # Load partner gas 4-cage free energies from br2_study.json (or compute if absent)
    if BR2_JSON.exists():
        partner_f = {
            k: {int(ck): float(cv) for ck, cv in v.items()}
            for k, v in json.loads(BR2_JSON.read_text(encoding="utf-8"))["partners"]["f_cages"].items()
        }
    else:
        partner_f = {}
        for pname, pmol in STANDARD_PARTNERS.items():
            fm, _, _ = compute_4cage_f(pmol, ensembles)
            partner_f[pname] = fm

    library = build_halocarbon_library()
    n_workers = min(8, os.cpu_count() or 4)
    print(
        f"=== Screening {len(library)} real halocarbons & controls ({n_workers} parallel workers) ===",
        flush=True,
    )
    print(
        f"{'Code':13s} {'Exp':7s} {'Pred@Psat':9s} {'f12':6s} {'f14':6s} {'f15':6s} {'f16':6s} "
        f"{'Pdiss':7s} {'Psat':6s} {'TS1mrg':7s} {'BestMix(<=Psat)':28s} {'BestMix(uncap)'}",
        flush=True,
    )

    records_by_idx: dict[int, dict] = {}
    with ProcessPoolExecutor(
        max_workers=n_workers, initializer=_init_worker, initargs=(partner_f,)
    ) as pool:
        futures = [pool.submit(_screen_one_entry, i) for i in range(len(library))]
        for fut in as_completed(futures):
            idx, r = fut.result()
            records_by_idx[idx] = r
            fm = r["f_cages"]
            pd_bar = r["p_diss_bar"] if r["p_diss_bar"] is not None else float("nan")
            ps_bar = r["p_sat_bar"] if r["p_sat_bar"] is not None else float("inf")
            pred_lbl = r["phase_at_sat"] or ((r["phase_at_diss"] + "*") if r["phase_at_diss"] else "None")
            print(
                f"{r['code']:13s} {r['exp_pure_structure']:7s} {pred_lbl:9s} "
                f"{fm[12]:6.1f} {fm[14]:6.1f} {fm[15]:6.1f} {fm[16]:6.1f} "
                f"{pd_bar:7.3f} {ps_bar:6.2f} {r['ts1_margin_at_sat_kj']:+7.3f} "
                f"{r['best_capped_mix']:28s} {r['best_uncapped_mix']}",
                flush=True,
            )

    records = [records_by_idx[i] for i in range(len(library))]

    # Sort ranking by: (any_ts1_visited desc, max_capped_transitions desc, ts1_margin asc)
    ranked = sorted(
        records,
        key=lambda r: (
            -int(r["any_ts1_visited"]),
            -r["max_capped_transitions"],
            r["ts1_margin_at_sat_kj"],
        ),
    )
    print("\n=== Top 12 Phase Change Agent Candidates (ranked by multi-transition & TS-I proximity) ===")
    for i, r in enumerate(ranked[:12], 1):
        print(
            f"  {i:2d}. {r['code']:13s} ({r['formula']:22s}) | TS1_margin={r['ts1_margin_at_sat_kj']:+.4f} kJ/mol "
            f"| max_trans(<=Psat)={r['max_capped_transitions']} | TS1={r['any_ts1_visited']} "
            f"| best: {r['best_capped_mix']}"
        )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(
            {"T_K": T_STUDY, "elapsed_s": time.perf_counter() - t0_all, "records": records},
            indent=2,
        ),
        encoding="utf-8",
    )
    plot_mt2022_map(records, OUT_PNG)
    print(f"\nCompleted 31-molecule screen in {time.perf_counter() - t0_all:.1f} s.")
    print(f"Saved JSON -> {OUT_JSON}")
    print(f"Saved Map  -> {OUT_PNG}")


if __name__ == "__main__":
    main()
