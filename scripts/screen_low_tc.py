"""Wave-2 parallel low-Tc screening WITH Wyckoff 8i/8j TS-I + PR-EOS + binary VLE."""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from vdwp import chempot, eos, physconst as pc, vdWP
from vdwp.cage import CagePotentialField, combine_cage_histograms, integrate_cage

from brch.field_cache import DEFAULT_CACHE_DIR, load_canonical_4cage_ensembles
from brch.low_tc_library import LowTcEntry, build_low_tc_library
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
BR2_JSON = ROOT / "results" / "br2_study.json"
WYCK_JSON = ROOT / "results" / "ts1_wyckoff_14hedra.json"
OUT_JSON = ROOT / "results" / "low_tc_screening.json"
OUT_PNG = ROOT / "results" / "low_tc_phase_agent_map.png"

_WORKER_FIELDS: dict[str, list[CagePotentialField]] = {}


def _init_worker() -> None:
    canon = load_canonical_4cage_ensembles(n_cages=4, verbose=False)
    _WORKER_FIELDS["12"] = canon[12]
    _WORKER_FIELDS["14"] = canon[14]
    _WORKER_FIELDS["15"] = canon[15]
    _WORKER_FIELDS["16"] = canon[16]
    _WORKER_FIELDS["14i"] = [
        CagePotentialField.load_npz(DEFAULT_CACHE_DIR / f"TS1_c14_8i_s1_r{r}_h12_a36.npz")
        for r in range(4)
    ]
    _WORKER_FIELDS["14j"] = [
        CagePotentialField.load_npz(DEFAULT_CACHE_DIR / f"TS1_c14_8j_s1_r{r}_h12_a36.npz")
        for r in range(4)
    ]


def _eval_one_molecule(idx_and_entry: tuple[int, LowTcEntry]) -> dict:
    idx, entry = idx_and_entry
    t0 = time.perf_counter()
    T = 273.15
    f_map: dict[str, float] = {}
    se_map: dict[str, float] = {}
    for key in ("12", "14", "14i", "14j", "15", "16"):
        hists = [
            integrate_cage(
                fld,
                entry.molecule,
                target_stage2_samples=131072,
                n_replicates=4,
                seed=500 + 23 * idx + r,
            )
            for r, fld in enumerate(_WORKER_FIELDS[key])
        ]
        comb = combine_cage_histograms(hists)
        val, se = comb.free_energy(T)
        f_map[key] = float(val)
        se_map[key] = float(se)

    # Check intrinsic thermodynamic TS-I window in mu-space (Wyckoff vs isotropic)
    mu_grid = np.linspace(f_map["16"] - 8.0, f_map["14"] + 25.0, 500)
    f_iso = {12: f_map["12"], 14: f_map["14"], 15: f_map["15"], 16: f_map["16"]}
    f_wyk = {"12": f_map["12"], "14i": f_map["14i"], "14j": f_map["14j"], "15": f_map["15"]}

    seq_iso, seq_wyk = [], []
    ts1_mu_iso, ts1_mu_wyk = [], []
    for mu in mu_grid:
        dmu = {
            s: float(v)
            for s, v in vdWP.calculate_chemical_potential_by_occupation(
                T, f_iso, float(mu), STRUCTURES_MT2022
            ).items()
        }
        st_iso, _ = best_hydrate_structure(dmu)
        if st_iso is not None:
            if not seq_iso or seq_iso[-1] != st_iso:
                seq_iso.append(st_iso)
            if st_iso == "TS1":
                ts1_mu_iso.append(float(mu))

        dmu_w = dict(dmu)
        dmu_w["TS1"] = dmu_ts1_wyckoff(T, (f_wyk,), (float(mu),))
        st_w, _ = best_hydrate_structure(dmu_w)
        if st_w is not None:
            if not seq_wyk or seq_wyk[-1] != st_w:
                seq_wyk.append(st_w)
            if st_w == "TS1":
                ts1_mu_wyk.append(float(mu))

    return {
        "code": entry.code,
        "label": entry.label,
        "family": entry.family,
        "tc_k": entry.tc_k,
        "pc_mpa": entry.pc_mpa,
        "omega": entry.omega,
        "exp_pure_structure": entry.exp_pure_structure,
        "exp_p_diss_273k_bar": entry.exp_p_diss_273k_bar,
        "f": f_map,
        "se": se_map,
        "df_14_15": f_map["14"] - f_map["15"],
        "df_15_16": f_map["15"] - f_map["16"],
        "d_8i": f_map["14i"] - f_map["14"],
        "d_8j": f_map["14j"] - f_map["14"],
        "d_wyck_mean": 0.5 * (f_map["14i"] + f_map["14j"]) - f_map["14"],
        "iso_mu_seq": seq_iso,
        "iso_ts1_width_kj": (max(ts1_mu_iso) - min(ts1_mu_iso)) if len(ts1_mu_iso) >= 2 else 0.0,
        "wyk_mu_seq": seq_wyk,
        "wyk_ts1_width_kj": (max(ts1_mu_wyk) - min(ts1_mu_wyk)) if len(ts1_mu_wyk) >= 2 else 0.0,
        "elapsed_s": time.perf_counter() - t0,
    }


def main() -> None:
    t_start = time.perf_counter()
    entries = build_low_tc_library()
    entry_map = {e.code: e for e in entries}
    for e in entries:
        EOS_GUESTS[e.code] = e.to_eos_guest()

    n_workers = min(8, os.cpu_count() or 4)
    print(f"Screening {len(entries)} low-Tc molecules across 6 TIP4P/Ice cage ensembles ({n_workers} workers)...")
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as pool:
        records = list(pool.map(_eval_one_molecule, enumerate(entries)))

    print(f"\nCompleted 6-cage integration of {len(records)} molecules in {time.perf_counter() - t_start:.1f}s\n")

    # Print comprehensive table
    print(
        f"{'Code':11s} {'Tc[K]':>6s} {'f14':>6s} {'f15':>6s} {'f16':>6s} | "
        f"{'14-15':>6s} {'15-16':>6s} | {'d8i':>5s} {'d8j':>6s} | "
        f"{'W_iso':>5s} {'W_wyk':>5s} | {'Wyck seq':14s} {'Exp'}"
    )
    print("-" * 116)
    for r in sorted(records, key=lambda x: (-x["wyk_ts1_width_kj"], x["tc_k"])):
        f = r["f"]
        print(
            f"{r['code']:11s} {r['tc_k']:6.1f} {f['14']:6.1f} {f['15']:6.1f} {f['16']:6.1f} | "
            f"{r['df_14_15']:6.2f} {r['df_15_16']:6.2f} | {r['d_8i']:+5.2f} {r['d_8j']:+6.2f} | "
            f"{r['iso_ts1_width_kj']:5.2f} {r['wyk_ts1_width_kj']:5.2f} | "
            f"{'->'.join(r['wyk_mu_seq']):14s} {r['exp_pure_structure']}"
        )

    # Real-fluid PR-EOS + VLE + Wyckoff analysis on all molecules with wyk_ts1_width_kj > 0
    br2 = json.loads(BR2_JSON.read_text(encoding="utf-8"))
    wyck_ref = json.loads(WYCK_JSON.read_text(encoding="utf-8"))
    partner_f = {
        k: {int(ck): float(cv) for ck, cv in v.items()}
        for k, v in br2["partners"]["f_cages"].items()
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

    T = 273.15
    ts1_candidates = [r for r in records if r["wyk_ts1_width_kj"] > 0.0]
    print(f"\n=== Real-Fluid PR-EOS + Wyckoff TS-I Pure & Binary Analysis ({len(ts1_candidates)} TS-I hits) ===")

    real_fluid_results: dict[str, dict] = {}
    for r in sorted(ts1_candidates, key=lambda x: (-x["wyk_ts1_width_kj"], x["tc_k"])):
        code = r["code"]
        f_iso = {12: r["f"]["12"], 14: r["f"]["14"], 15: r["f"]["15"], 16: r["f"]["16"]}
        f_wyk = {"12": r["f"]["12"], "14i": r["f"]["14i"], "14j": r["f"]["14j"], "15": r["f"]["15"]}

        pure_shifts = {}
        for shift in (-6.0, -8.0):
            sc = scan_pure_real_fluid(
                code, f_iso, T, delta_f_shift_kj=shift, p_max_bar=5000.0, ts1_wyckoff_f=f_wyk
            )
            pure_shifts[f"s{int(abs(shift))}"] = sc.__dict__

        s6 = pure_shifts["s6"]
        s8 = pure_shifts["s8"]
        w6 = f"[{s6['ts1_pressure_window_bar'][0]:.0f},{s6['ts1_pressure_window_bar'][1]:.0f}]" if s6["ts1_pressure_window_bar"] else "-"
        w8 = f"[{s8['ts1_pressure_window_bar'][0]:.0f},{s8['ts1_pressure_window_bar'][1]:.0f}]" if s8["ts1_pressure_window_bar"] else "-"
        pd6 = f"{s6['p_diss_bar']:.2f}" if s6["p_diss_bar"] is not None else "None"
        pd8 = f"{s8['p_diss_bar']:.2f}" if s8["p_diss_bar"] is not None else "None"
        print(
            f"  {code:11s} (Tc={r['tc_k']:5.1f}K, W_wyk={r['wyk_ts1_width_kj']:4.2f}): "
            f"s=-6: Pd={pd6:>6s}b {'->'.join(s6['phases_up_to_500mpa']):13s} TS1={w6:11s} | "
            f"s=-8: Pd={pd8:>6s}b {'->'.join(s8['phases_up_to_500mpa']):13s} TS1={w8:11s}"
        )

        # Binary scan at shift=-6 (partner=-2) across 50, 100, 200, 500, 1000 bar
        bin_hits = {}
        for shift in (-6.0, -8.0):
            for pname in ("CO2", "C2H6", "CH4", "Xe"):
                for P_bar in (50.0, 100.0, 200.0, 500.0, 1000.0):
                    res = scan_binary_real_fluid(
                        pname,
                        partner_f[pname],
                        code,
                        f_iso,
                        temperature=T,
                        pressure_bar=P_bar,
                        delta_f_agent_kj=shift,
                        delta_f_partner_kj=-2.0,
                        ts1_wyckoff_partner=w_partners[pname],
                        ts1_wyckoff_agent=f_wyk,
                    )
                    if res.ts1_visited:
                        bin_hits[f"{pname}_{int(P_bar)}b_s{int(abs(shift))}"] = {
                            "has_vle": res.has_vle,
                            "vle_y2_range": res.vle_y2_range,
                            "phase_sequence": list(res.phase_sequence),
                            "transitions": list(res.transitions),
                        }
        # Summarize lowest-pressure 1-phase binary TS-I hit at shift=-6
        s6_hits = [
            (int(k.split("_")[1][:-1]), k, v)
            for k, v in bin_hits.items()
            if k.endswith("_s6") and not v["has_vle"]
        ]
        if s6_hits:
            s6_hits.sort(key=lambda x: x[0])
            best_p, best_k, best_v = s6_hits[0]
            t_str = ", ".join(f"y={y:.2f}:{a}->{b}" for y, a, b in best_v["transitions"])
            print(f"      -> Lowest-P 1-phase binary TS-I (s=-6): {best_k} ({' -> '.join(best_v['phase_sequence'])} | {t_str})")

        real_fluid_results[code] = {"pure": pure_shifts, "binary_ts1_hits": bin_hits}

    # Save JSON
    OUT_JSON.write_text(
        json.dumps({"T_K": T, "records": records, "real_fluid": real_fluid_results}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved -> {OUT_JSON}")

    # Generate 2-panel summary plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6), dpi=180)

    # Panel A: Effective (TS1-14_mean - f15) vs (f15 - f16), colored by Tc, size by W_wyk
    xs = [r["f"]["15"] - r["f"]["16"] for r in records]
    ys = [0.5 * (r["f"]["14i"] + r["f"]["14j"]) - r["f"]["15"] for r in records]
    tcs = [r["tc_k"] for r in records]
    ws = [r["wyk_ts1_width_kj"] for r in records]

    sc = ax1.scatter(
        xs, ys, c=tcs, cmap="coolwarm", vmin=240, vmax=410,
        s=[45 + 45 * w for w in ws], edgecolors=["black" if w > 0 else "gray" for w in ws],
        linewidths=[1.5 if w > 0 else 0.7 for w in ws], zorder=3,
    )
    for r, x, y in zip(records, xs, ys):
        if -1.0 <= x <= 12.0 and -2.0 <= y <= 24.0:
            fw = "bold" if r["wyk_ts1_width_kj"] > 0.5 else "normal"
            ax1.annotate(r["code"], (x, y), xytext=(4, 3), textcoords="offset points", fontsize=7.5, fontweight=fw)

    cbar = fig.colorbar(sc, ax=ax1, pad=0.02)
    cbar.set_label(r"Critical temperature $T_c$ [K]", fontsize=9.5)
    ax1.set_xlim(-1.0, 11.5)
    ax1.set_ylim(-2.0, 23.0)
    ax1.set_xlabel(r"$f_{15} - f_{16}$ [kJ/mol]", fontsize=10.5)
    ax1.set_ylabel(r"$\bar{f}_{14}^{\mathrm{TS1}} - f_{15}$ [kJ/mol]", fontsize=10.5)
    ax1.set_title("A. Low-$T_c$ Cage-Selectivity Map (size $\\propto$ TS-I window)", fontsize=11)
    ax1.grid(True, alpha=0.3)

    # Panel B: Wyckoff 8j vs 8i shift relative to CS1-14
    d8i = [r["d_8i"] for r in records]
    d8j = [r["d_8j"] for r in records]
    sc2 = ax2.scatter(
        d8i, d8j, c=ws, cmap="viridis", vmin=0.0, vmax=max(ws) if ws else 5.0,
        s=70, edgecolors="black", linewidths=0.8, zorder=3,
    )
    ax2.axhline(0.0, color="gray", ls="--", lw=0.8)
    ax2.axvline(0.0, color="gray", ls="--", lw=0.8)
    # Line d8i + d8j = 0 (net zero mean stabilization)
    lim_x = np.linspace(-2.5, 4.5, 50)
    ax2.plot(lim_x, -lim_x, color="crimson", ls=":", lw=1.1, label=r"$\Delta f_{14}(8i)+\Delta f_{14}(8j)=0$")
    for r, x, y in zip(records, d8i, d8j):
        if -2.5 <= x <= 4.5 and -4.5 <= y <= 4.5:
            fw = "bold" if r["wyk_ts1_width_kj"] > 0.5 else "normal"
            ax2.annotate(r["code"], (x, y), xytext=(4, 3), textcoords="offset points", fontsize=7.5, fontweight=fw)

    cbar2 = fig.colorbar(sc2, ax=ax2, pad=0.02)
    cbar2.set_label(r"Wyckoff TS-I window $W_{\mathrm{TS1}}$ [kJ/mol]", fontsize=9.5)
    ax2.set_xlim(-2.2, 4.2)
    ax2.set_ylim(-4.2, 3.8)
    ax2.set_xlabel(r"$f_{14}(\mathrm{TS1\text{-}8i}) - f_{14}(\mathrm{CS1})$ [kJ/mol]", fontsize=10.5)
    ax2.set_ylabel(r"$f_{14}(\mathrm{TS1\text{-}8j}) - f_{14}(\mathrm{CS1})$ [kJ/mol]", fontsize=10.5)
    ax2.set_title("B. TS-I Wyckoff 8i/8j Stabilization (below red line favors TS-I)", fontsize=11)
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"Saved -> {OUT_PNG}")


if __name__ == "__main__":
    main()
