"""Stage 2a: Real Br2 4-cage free energies, TS-I selectivity, and Phase Change Agent test."""

from __future__ import annotations

import json
import time
from pathlib import Path

from vdwp import physconst as pc
from vdwp.cage import CagePotentialField, RigidMolecule, combine_cage_histograms, integrate_cage

from brch.br2_models import BR2_PSAT_273K_PA, STANDARD_PARTNERS, make_br2_singer
from brch.field_cache import load_canonical_4cage_ensembles, load_or_build_cage_ensemble
from brch.phase_agent import evaluate_binary_transitions, evaluate_pure_selectivity

T_STUDY = 273.15
RESULTS_PATH = Path(__file__).resolve().parents[1] / "results" / "br2_study.json"


def compute_4cage_free_energies(
    mol: RigidMolecule,
    ensembles: dict[int, list[CagePotentialField]],
    temperature: float = T_STUDY,
    target_stage2_samples: int = 262_144,
) -> tuple[dict[int, float], dict[int, float], float]:
    """Compute proton-disorder-averaged f_c^cfg(T) across cages {12, 14, 15, 16}."""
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
                seed=2026 + idx * 101,
            )
            for idx, fld in enumerate(fields)
        ]
        ens = combine_cage_histograms(histos)
        fc, se = ens.free_energy(temperature)
        f_map[ct] = fc
        se_map[ct] = se
    return f_map, se_map, time.perf_counter() - t0


def main() -> None:
    t_all = time.perf_counter()
    print("=== [1] Loading/building cached TIP4P/Ice 4-cage ensembles (M=4 proton configs, h=0.12 AA) ===")
    ensembles = load_canonical_4cage_ensembles(n_cages=4, spacing_aa=0.12, ewald_alpha=0.36)
    # Also check TS1's own 14-hedron vs CS1's 14-hedron!
    ts1_14_fields = load_or_build_cage_ensemble("TS1", 14, n_cages=4, spacing_aa=0.12, ewald_alpha=0.36)

    print("\n=== [2] Partner gases: 4-cage f_c^cfg(273.15 K) [kJ/mol] ===")
    partner_f: dict[str, dict[int, float]] = {}
    partner_se: dict[str, dict[int, float]] = {}
    for pname, pmol in STANDARD_PARTNERS.items():
        fm, sem, dt = compute_4cage_free_energies(pmol, ensembles)
        partner_f[pname] = fm
        partner_se[pname] = sem
        pure = evaluate_pure_selectivity(pname, fm, T_STUDY)
        pd_bar = pure.p_diss_pa / 1e5 if pure.p_diss_pa is not None else float("nan")
        print(
            f"  {pname:5s} ({dt:4.1f}s) | 12:{fm[12]:6.2f} 14:{fm[14]:6.2f} 15:{fm[15]:6.2f} 16:{fm[16]:6.2f} "
            f"| P_diss={pd_bar:6.2f} bar -> {pure.phase_at_diss} (seq: {'->'.join(pure.phases_unbounded)})"
        )

    print("\n=== [3] Real Br2 (Singer / Dureckova-Alavi-Woo 2016) sigma-hole sweep ===")
    br2_models = [make_br2_singer(q_ep=q, d_ep_aa=0.45) for q in [0.00, 0.05, 0.10, 0.15, 0.20]]
    br2_results = {}
    for bmol in br2_models:
        fm, sem, dt = compute_4cage_free_energies(bmol, ensembles)
        # Also evaluate TS1's own 14-hedron for direct comparison
        ts1_h14 = combine_cage_histograms(
            [integrate_cage(f, bmol, target_stage2_samples=262_144, n_replicates=4, seed=3000 + i) for i, f in enumerate(ts1_14_fields)]
        )
        f14_ts1, se14_ts1 = ts1_h14.free_energy(T_STUDY)

        pure = evaluate_pure_selectivity(bmol.name, fm, T_STUDY, p_sat_pa=BR2_PSAT_273K_PA)
        pd_kpa = pure.p_diss_pa / 1e3 if pure.p_diss_pa is not None else float("nan")
        print(
            f"  {bmol.name:14s} ({dt:4.1f}s) | "
            f"12:{fm[12]:6.2f} 14:{fm[14]:6.2f} (TS1-14:{f14_ts1:6.2f}) 15:{fm[15]:6.2f} 16:{fm[16]:6.2f} | "
            f"P_diss={pd_kpa:6.2f} kPa (Psat=8.05) | @Psat:{pure.phase_at_sat} | "
            f"TS1_margin={pure.ts1_margin_at_sat_kj:+.4f} kJ/mol | "
            f"seq(<=Psat):{'->'.join(pure.phases_below_sat)} | seq(all):{'->'.join(pure.phases_unbounded)}"
        )

        # Evaluate binary Phase Change Agent behavior across partners and pressures
        bin_summary = {}
        for pname in ["CH4", "Xe", "CO2", "Ar", "N2", "C2H6"]:
            for P_bar in [10.0, 50.0]:
                # With realistic liquid-Br2 vapor-pressure ceiling
                r_cap = evaluate_binary_transitions(
                    pname,
                    partner_f[pname],
                    bmol.name,
                    fm,
                    temperature=T_STUDY,
                    pressure_pa=P_bar * 1e5,
                    agent_p_sat_pa=BR2_PSAT_273K_PA,
                )
                # Without vapor-pressure cap (hypothetical gas-phase ceiling check)
                r_uncap = evaluate_binary_transitions(
                    pname,
                    partner_f[pname],
                    bmol.name,
                    fm,
                    temperature=T_STUDY,
                    pressure_pa=P_bar * 1e5,
                    agent_p_sat_pa=None,
                )
                bin_summary[f"{pname}_{int(P_bar)}bar"] = {
                    "capped_seq": list(r_cap.phase_sequence),
                    "capped_n_trans": r_cap.n_transitions,
                    "capped_ts1": r_cap.ts1_visited,
                    "capped_transitions": r_cap.transition_points,
                    "uncapped_seq": list(r_uncap.phase_sequence),
                    "uncapped_n_trans": r_uncap.n_transitions,
                    "uncapped_ts1": r_uncap.ts1_visited,
                }
        br2_results[bmol.name] = {
            "f_cages": fm,
            "se_cages": sem,
            "f14_ts1": f14_ts1,
            "se14_ts1": se14_ts1,
            "p_diss_kpa": pd_kpa,
            "phase_at_sat": pure.phase_at_sat,
            "phases_below_sat": list(pure.phases_below_sat),
            "phases_unbounded": list(pure.phases_unbounded),
            "ts1_margin_at_sat_kj": pure.ts1_margin_at_sat_kj,
            "xy_at_sat": list(pure.xy_at_sat),
            "binary": bin_summary,
        }

    print("\n=== [4] Binary Mixed-Hydrate Phase Sequences with Real Br2 (50 bar, T=273.15 K) ===")
    for bname, bdata in br2_results.items():
        print(f"  [{bname}]")
        for pname in ["CH4", "Xe", "CO2", "Ar", "N2", "C2H6"]:
            b50 = bdata["binary"][f"{pname}_50bar"]
            b10 = bdata["binary"][f"{pname}_10bar"]
            print(
                f"    + {pname:4s} | 10bar(<=Psat): {' -> '.join(b10['capped_seq']):28s} "
                f"| 50bar(<=Psat): {' -> '.join(b50['capped_seq']):28s} "
                f"| 50bar(uncapped): {' -> '.join(b50['uncapped_seq'])}"
            )

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(
        json.dumps(
            {
                "T_K": T_STUDY,
                "partners": {"f_cages": partner_f, "se_cages": partner_se},
                "br2_models": br2_results,
                "elapsed_s": time.perf_counter() - t_all,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nDone in {time.perf_counter() - t_all:.1f} s. Saved -> {RESULTS_PATH}")


if __name__ == "__main__":
    main()
