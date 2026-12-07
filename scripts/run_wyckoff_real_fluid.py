"""Real-fluid (PR-EOS + VLE + V_m*P) analysis with exact Wyckoff 8i/8j TS-I 14-hedra."""

from __future__ import annotations

import json
from pathlib import Path

from brch.real_fluid import scan_binary_real_fluid, scan_pure_real_fluid

ROOT = Path(__file__).resolve().parents[1]
HALO_JSON = ROOT / "results" / "halocarbon_screening.json"
BR2_JSON = ROOT / "results" / "br2_study.json"
WYCK_JSON = ROOT / "results" / "ts1_wyckoff_14hedra.json"
OUT_JSON = ROOT / "results" / "real_fluid_wyckoff_analysis.json"


def _make_ts1_wyckoff(f_base: dict[int, float], wyck: dict[str, float]) -> dict[str, float]:
    return {
        "12": float(f_base[12]),
        "14i": float(wyck["f14_TS1_8i"]),
        "14j": float(wyck["f14_TS1_8j"]),
        "15": float(f_base[15]),
    }


def main() -> None:
    halo = json.loads(HALO_JSON.read_text(encoding="utf-8"))
    br2 = json.loads(BR2_JSON.read_text(encoding="utf-8"))
    wyck = json.loads(WYCK_JSON.read_text(encoding="utf-8"))

    partner_f = {
        k: {int(ck): float(cv) for ck, cv in v.items()}
        for k, v in br2["partners"]["f_cages"].items()
    }
    rec_map = {r["code"]: r for r in halo["records"]}

    T = 273.15
    candidates = ["CF3Cl", "CH2FCF3", "CH3CF3", "CH2Cl2", "C2H5Cl", "CH3I", "Br2"]
    f_by_name = {
        c: {int(k): float(v) for k, v in rec_map[c]["f_cages"].items()}
        for c in candidates
        if c != "Br2"
    }
    f_by_name["Br2"] = {
        int(k): float(v) for k, v in br2["br2_models"]["Br2_Singer_LJ"]["f_cages"].items()
    }

    w_agents = {c: _make_ts1_wyckoff(f_by_name[c], wyck[c]) for c in candidates}
    w_partners = {p: _make_ts1_wyckoff(partner_f[p], wyck[p]) for p in ("CH4", "CO2", "C2H6", "Xe")}

    print("=== [1] Pure Real-Fluid (PR-EOS + V_m*P) WITH Wyckoff 8i/8j TS-I 14-hedra ===")
    pure_out: dict[str, dict] = {}
    for shift in [0.0, -4.0, -6.0, -8.0, -10.0]:
        print(f"\n  --- Uniform binding shift delta_f = {shift:+.1f} kJ/mol ---")
        for c in candidates:
            sc_iso = scan_pure_real_fluid(c, f_by_name[c], T, delta_f_shift_kj=shift, p_max_bar=5000.0)
            sc_wyk = scan_pure_real_fluid(
                c,
                f_by_name[c],
                T,
                delta_f_shift_kj=shift,
                p_max_bar=5000.0,
                ts1_wyckoff_f=w_agents[c],
            )
            pd = f"{sc_wyk.p_diss_bar:.3f}" if sc_wyk.p_diss_bar is not None else "None"
            w_iso = (
                f"[{sc_iso.ts1_pressure_window_bar[0]:.1f}, {sc_iso.ts1_pressure_window_bar[1]:.1f}]"
                if sc_iso.ts1_pressure_window_bar
                else "-"
            )
            w_wyk = (
                f"[{sc_wyk.ts1_pressure_window_bar[0]:.1f}, {sc_wyk.ts1_pressure_window_bar[1]:.1f}]"
                if sc_wyk.ts1_pressure_window_bar
                else "-"
            )
            print(
                f"    {c:8s} | P_diss={pd:>8s} bar | "
                f"Wyck seq={'->'.join(sc_wyk.phases_up_to_500mpa):18s} | "
                f"TS1(Wyck)={w_wyk:16s} vs TS1(iso)={w_iso}"
            )
            pure_out.setdefault(c, {})[f"shift_{int(abs(shift))}"] = {
                "wyckoff": sc_wyk.__dict__,
                "isotropic": sc_iso.__dict__,
            }

    print("\n=== [2] Binary Real-Fluid (PR-EOS + VLE + Wyckoff 8i/8j TS-I) ===")
    bin_out: dict[str, dict] = {}
    for shift in [0.0, -6.0, -8.0, -10.0]:
        p_shift = -2.0 if shift < 0 else 0.0
        print(f"\n  --- Agent shift = {shift:+.1f} kJ/mol (partner shift = {p_shift:+.1f}) ---")
        for c in ["CF3Cl", "CH2FCF3", "CH3CF3", "CH2Cl2", "CH3I", "Br2"]:
            for pname in ["CO2", "C2H6", "CH4", "Xe"]:
                for P_bar in [20.0, 50.0, 100.0, 200.0, 500.0, 1000.0]:
                    res = scan_binary_real_fluid(
                        pname,
                        partner_f[pname],
                        c,
                        f_by_name[c],
                        temperature=T,
                        pressure_bar=P_bar,
                        delta_f_agent_kj=shift,
                        delta_f_partner_kj=p_shift,
                        ts1_wyckoff_partner=w_partners[pname],
                        ts1_wyckoff_agent=w_agents[c],
                    )
                    if res.ts1_visited or res.n_hydrate_transitions >= 2:
                        vle_str = (
                            f"VLE[{res.vle_y2_range[0]:.3f}..{res.vle_y2_range[1]:.3f}]"
                            if res.vle_y2_range
                            else ("VLE" if res.has_vle else "1-phase")
                        )
                        t_str = ", ".join(f"y={y:.3g}:{a}->{b}" for y, a, b in res.transitions)
                        print(
                            f"    {c:8s} + {pname:4s} @ {P_bar:6.0f} bar ({vle_str:18s}): "
                            f"{' -> '.join(res.phase_sequence):26s} | {t_str}"
                        )
                        bin_out[f"{c}_{pname}_{int(P_bar)}b_s{int(abs(shift))}"] = {
                            "has_vle": res.has_vle,
                            "vle_y2_range": res.vle_y2_range,
                            "phase_sequence": list(res.phase_sequence),
                            "n_transitions": res.n_hydrate_transitions,
                            "ts1_visited": res.ts1_visited,
                            "transitions": list(res.transitions),
                        }

    OUT_JSON.write_text(
        json.dumps({"T_K": T, "wyckoff_f14": wyck, "pure": pure_out, "binary_hits": bin_out}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
