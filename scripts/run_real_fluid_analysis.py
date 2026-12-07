"""Real-fluid (Peng--Robinson EOS + binary VLE + V_m*P) analysis of top halocarbon hits & Br2."""

from __future__ import annotations

import json
from pathlib import Path

from brch.real_fluid import EOS_GUESTS, scan_binary_real_fluid, scan_pure_real_fluid

ROOT = Path(__file__).resolve().parents[1]
HALO_JSON = ROOT / "results" / "halocarbon_screening.json"
BR2_JSON = ROOT / "results" / "br2_study.json"
OUT_JSON = ROOT / "results" / "real_fluid_analysis.json"


def main() -> None:
    halo = json.loads(HALO_JSON.read_text(encoding="utf-8"))
    br2 = json.loads(BR2_JSON.read_text(encoding="utf-8"))
    partner_f = {
        k: {int(ck): float(cv) for ck, cv in v.items()}
        for k, v in br2["partners"]["f_cages"].items()
    }
    rec_map = {r["code"]: r for r in halo["records"]}

    T = 273.15
    candidates = ["CH2Cl2", "C2H5Cl", "CH3I", "CH2FCF3", "CF3Cl", "CH3CF3"]
    # Also test real Br2_Singer_LJ
    f_by_name = {c: {int(k): float(v) for k, v in rec_map[c]["f_cages"].items()} for c in candidates}
    f_by_name["Br2"] = {
        int(k): float(v) for k, v in br2["br2_models"]["Br2_Singer_LJ"]["f_cages"].items()
    }

    print("=== [1] Real-Fluid PR-EOS Chemical Potential Ceiling vs Hydrostatic Pressure (T=273.15 K) ===")
    print(f"{'Guest':10s} {'mu@1b':8s} {'mu@100b':8s} {'mu@1000b':9s} {'mu@5000b':9s} | {'Raw OPLS seq (<=500 MPa)':26s} {'TS1 P-win [bar]'}")
    pure_summary = {}
    for name in candidates + ["Br2"]:
        sc_raw = scan_pure_real_fluid(name, f_by_name[name], T, delta_f_shift_kj=0.0, p_max_bar=5000.0)
        win = (
            f"[{sc_raw.ts1_pressure_window_bar[0]:.0f}, {sc_raw.ts1_pressure_window_bar[1]:.0f}]"
            if sc_raw.ts1_pressure_window_bar
            else "-"
        )
        print(
            f"{name:10s} {sc_raw.mu_at_1bar:8.2f} {sc_raw.mu_at_100bar:8.2f} "
            f"{sc_raw.mu_at_1000bar:9.2f} {sc_raw.mu_at_5000bar:9.2f} | "
            f"{'->'.join(sc_raw.phases_up_to_500mpa):26s} {win}"
        )
        pure_summary[name] = {"raw": sc_raw.__dict__}

    print("\n=== [2] Effect of Binding Calibration (delta_f = -6, -8, -10 kJ/mol, matching exp P_diss) ===")
    for shift in [-6.0, -8.0, -10.0]:
        print(f"  --- Uniform binding shift delta_f = {shift:+.1f} kJ/mol ---")
        for name in candidates + ["Br2"]:
            sc = scan_pure_real_fluid(name, f_by_name[name], T, delta_f_shift_kj=shift, p_max_bar=5000.0)
            pd = f"{sc.p_diss_bar:.3f}" if sc.p_diss_bar is not None else "None"
            win = (
                f"[{sc.ts1_pressure_window_bar[0]:.0f}, {sc.ts1_pressure_window_bar[1]:.0f}] bar"
                if sc.ts1_pressure_window_bar
                else "-"
            )
            print(
                f"    {name:10s} | P_diss={pd:>8s} bar | seq(<=500MPa)={'->'.join(sc.phases_up_to_500mpa):20s} | TS1: {win}"
            )
            pure_summary[name][f"shift_{int(abs(shift))}"] = sc.__dict__

    print("\n=== [3] Binary Mixtures with EXACT PR-EOS + Binary VLE Convex Hull (T=273.15 K) ===")
    bin_summary = {}
    for shift in [0.0, -6.0, -10.0]:
        print(f"\n  --- Agent binding shift delta_f = {shift:+.1f} kJ/mol (partner shift = -2.0 if shift<0 else 0) ---")
        p_shift = -2.0 if shift < 0 else 0.0
        hits_count = 0
        for name in candidates + ["Br2"]:
            for pname in ["CO2", "C2H6", "CH4", "Xe"]:
                for P_bar in [30.0, 50.0, 100.0, 200.0, 500.0, 1000.0]:
                    res = scan_binary_real_fluid(
                        pname,
                        partner_f[pname],
                        name,
                        f_by_name[name],
                        temperature=T,
                        pressure_bar=P_bar,
                        delta_f_agent_kj=shift,
                        delta_f_partner_kj=p_shift,
                    )
                    if res.ts1_visited or res.n_hydrate_transitions >= 2:
                        hits_count += 1
                        vle_str = (
                            f"VLE[{res.vle_y2_range[0]:.3f}..{res.vle_y2_range[1]:.3f}]"
                            if res.vle_y2_range
                            else ("VLE" if res.has_vle else "1-phase")
                        )
                        t_str = ", ".join(f"y={y:.3g}:{a}->{b}" for y, a, b in res.transitions)
                        print(
                            f"    {name:8s} + {pname:4s} @ {P_bar:6.0f} bar ({vle_str:18s}): "
                            f"{' -> '.join(res.phase_sequence):24s} | {t_str}"
                        )
                        bin_summary[f"{name}_{pname}_{int(P_bar)}b_s{int(abs(shift))}"] = {
                            "has_vle": res.has_vle,
                            "vle_y2_range": res.vle_y2_range,
                            "phase_sequence": list(res.phase_sequence),
                            "n_transitions": res.n_hydrate_transitions,
                            "ts1_visited": res.ts1_visited,
                            "transitions": list(res.transitions),
                        }
        if hits_count == 0:
            print("    (No TS-I or >=2 hydrate transitions survived real PR-EOS + VLE at this shift!)")

    OUT_JSON.write_text(
        json.dumps({"T_K": T, "pure": pure_summary, "binary_hits": bin_summary}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
