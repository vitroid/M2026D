"""Compile reproducible 8-class design-rule dataset (25 low-Tc + 11 high-Tc/control molecules).

Reuses results/low_tc_screening.json, results/halocarbon_screening.json,
results/ts1_wyckoff_14hedra.json, and results/br2_buckingham_study.json, and evaluates
Wyckoff 8i/8j 14-hedron shifts for remaining high-Tc Wave-1 halocarbons from cached 3D fields.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from vdwp import vdWP
from vdwp.cage import CagePotentialField, combine_cage_histograms, integrate_cage

from brch.field_cache import DEFAULT_CACHE_DIR, load_canonical_4cage_ensembles
from brch.halocarbons import build_halocarbon_library
from brch.phase_agent import STRUCTURES_MT2022, best_hydrate_structure
from brch.real_fluid import dmu_ts1_wyckoff

ROOT = Path(__file__).resolve().parents[1]
LOW_TC_JSON = ROOT / "results" / "low_tc_screening.json"
HALO_JSON = ROOT / "results" / "halocarbon_screening.json"
WYCK14_JSON = ROOT / "results" / "ts1_wyckoff_14hedra.json"
BR2_JSON = ROOT / "results" / "br2_buckingham_study.json"
OUT_JSON = ROOT / "results" / "design_rule_8class_data.json"

# NIST WebBook critical temperatures [K] for high-Tc / supplementary Wave-1 molecules
NIST_TC_K: dict[str, float] = {
    "CH3I": 528.0,
    "CH2Cl2": 510.0,
    "C2H5Cl": 460.4,
    "CHF2Br": 412.0,
    "CHCl2F": 451.6,
    "CHCl3": 536.4,
    "CH3Br": 431.4,
    "CH3Cl": 416.3,
    "CH2ClF": 425.0,
    "CH2CHCl": 425.0,
    "CF3I": 396.5,
    "CF2Cl2": 385.1,
    "Cl2": 417.0,
    "Br2": 588.0,
}


def _compute_w_wyk_6cage(
    f12: float, f14: float, f14i: float, f14j: float, f15: float, f16: float, temperature: float = 273.15
) -> float:
    """Compute intrinsic Wyckoff TS-I window width W_wyk [kJ/mol] using the same mu-scan as screen_low_tc.py."""
    mu_grid = np.linspace(f16 - 8.0, f14 + 25.0, 500)
    f_iso = {12: f12, 14: f14, 15: f15, 16: f16}
    f_wyk = {"12": f12, "14i": f14i, "14j": f14j, "15": f15}
    ts1_mus: list[float] = []
    for mu in mu_grid:
        dmu = {
            s: float(v)
            for s, v in vdWP.calculate_chemical_potential_by_occupation(
                temperature, f_iso, float(mu), STRUCTURES_MT2022
            ).items()
        }
        dmu["TS1"] = dmu_ts1_wyckoff(temperature, (f_wyk,), (float(mu),))
        st_w, _ = best_hydrate_structure(dmu)
        if st_w == "TS1":
            ts1_mus.append(float(mu))
    return (max(ts1_mus) - min(ts1_mus)) if len(ts1_mus) >= 2 else 0.0


def classify_3cond(df14_15: float, df15_16: float, d8i: float, d8j: float, tc_k: float) -> tuple[bool, bool, bool, int]:
    c1 = (10.0 <= df14_15 <= 18.0) and (1.8 <= df15_16 <= 7.5)
    c2 = (d8j <= -1.2) and ((d8i + d8j) < 0.0)
    c3 = tc_k <= 400.0
    # Class index 1..8 matching (OOO, OOX, OXO, OXX, XOO, XOX, XXO, XXX)
    idx_map = {
        (True, True, True): 1,
        (True, True, False): 2,
        (True, False, True): 3,
        (True, False, False): 4,
        (False, True, True): 5,
        (False, True, False): 6,
        (False, False, True): 7,
        (False, False, False): 8,
    }
    return c1, c2, c3, idx_map[(c1, c2, c3)]


def main() -> None:
    T = 273.15
    low_tc = json.loads(LOW_TC_JSON.read_text(encoding="utf-8"))["records"]
    halo = {r["code"]: r for r in json.loads(HALO_JSON.read_text(encoding="utf-8"))["records"]}
    wyck14 = json.loads(WYCK14_JSON.read_text(encoding="utf-8"))
    br2 = json.loads(BR2_JSON.read_text(encoding="utf-8"))["models"]["Buck_2016_q015"]

    rows: list[dict] = []
    seen: set[str] = set()

    # 1. All 25 low-Tc Wave-2 molecules
    for r in low_tc:
        c = r["code"]
        seen.add(c)
        c1, c2, c3, cls = classify_3cond(r["df_14_15"], r["df_15_16"], r["d_8i"], r["d_8j"], r["tc_k"])
        rows.append({
            "code": c,
            "label": r["label"],
            "source": "low_tc_screening",
            "tc_k": round(float(r["tc_k"]), 1),
            "df_14_15": round(float(r["df_14_15"]), 2),
            "df_15_16": round(float(r["df_15_16"]), 2),
            "d_8i": round(float(r["d_8i"]), 2),
            "d_8j": round(float(r["d_8j"]), 2),
            "W_wyk_kj": round(float(r["wyk_ts1_width_kj"]), 2),
            "c1": c1, "c2": c2, "c3": c3, "class_id": cls,
        })

    # 2. High-Tc & supplementary Wave-1 molecules (already in ts1_wyckoff_14hedra.json or newly evaluated)
    canon = load_canonical_4cage_ensembles(n_cages=4, verbose=False)
    f14_cs1 = canon[14]
    f14_8i = [CagePotentialField.load_npz(DEFAULT_CACHE_DIR / f"TS1_c14_8i_s1_r{r}_h12_a36.npz") for r in range(4)]
    f14_8j = [CagePotentialField.load_npz(DEFAULT_CACHE_DIR / f"TS1_c14_8j_s1_r{r}_h12_a36.npz") for r in range(4)]
    lib = {e.code: e for e in build_halocarbon_library()}

    supp_codes = ["CH3I", "CHF2Br", "CH2Cl2", "C2H5Cl", "CHCl2F", "CH2CHCl", "CF3I", "CH3Br", "CHCl3", "CH3Cl", "Cl2"]
    for code in supp_codes:
        if code in seen:
            continue
        hr = halo[code]
        fc = hr["f_cages"]
        df14_15 = float(fc["14"] - fc["15"])
        df15_16 = float(fc["15"] - fc["16"])
        if code in wyck14:
            w = wyck14[code]
            d8i = float(w["f14_TS1_8i"] - w["f14_CS1"])
            d8j = float(w["f14_TS1_8j"] - w["f14_CS1"])
        else:
            mol = lib[code].molecule
            def _fe(fields, base_seed):
                hs = [integrate_cage(f, mol, target_stage2_samples=65536, n_replicates=4, seed=base_seed + r) for r, f in enumerate(fields)]
                val, _ = combine_cage_histograms(hs).free_energy(T)
                return float(val)
            v0 = _fe(f14_cs1, 100)
            d8i = _fe(f14_8i, 200) - v0
            d8j = _fe(f14_8j, 300) - v0
        tc = NIST_TC_K[code]
        w_wyk = _compute_w_wyk_6cage(
            float(fc["12"]),
            float(fc["14"]),
            float(fc["14"]) + d8i,
            float(fc["14"]) + d8j,
            float(fc["15"]),
            float(fc["16"]),
            temperature=T,
        )
        c1, c2, c3, cls = classify_3cond(df14_15, df15_16, d8i, d8j, tc)
        rows.append({
            "code": code,
            "label": hr["formula"],
            "source": "wave1_wyckoff",
            "tc_k": round(tc, 1),
            "df_14_15": round(df14_15, 2),
            "df_15_16": round(df15_16, 2),
            "d_8i": round(d8i, 2),
            "d_8j": round(d8j, 2),
            "W_wyk_kj": round(float(w_wyk), 2),
            "c1": c1, "c2": c2, "c3": c3, "class_id": cls,
        })

    # 3. Br2 (Buckingham + 5-site sigma-hole control)
    c1, c2, c3, cls = classify_3cond(br2["df_14_15"], br2["df_15_16"], br2["d_8i"], br2["d_8j"], NIST_TC_K["Br2"])
    rows.append({
        "code": "Br2",
        "label": "Br2 (Buckingham)",
        "source": "br2_buckingham_study",
        "tc_k": 588.0,
        "df_14_15": round(float(br2["df_14_15"]), 2),
        "df_15_16": round(float(br2["df_15_16"]), 2),
        "d_8i": round(float(br2["d_8i"]), 2),
        "d_8j": round(float(br2["d_8j"]), 2),
        "W_wyk_kj": 0.0,
        "c1": c1, "c2": c2, "c3": c3, "class_id": cls,
    })

    by_cls: dict[int, list[str]] = {i: [] for i in range(1, 9)}
    for row in rows:
        by_cls[row["class_id"]].append(row["code"])

    OUT_JSON.write_text(
        json.dumps({"T_K": T, "criteria": {"c1": "10<=df14_15<=18 and 1.8<=df15_16<=7.5", "c2": "d8j<=-1.2 and d8i+d8j<0", "c3": "Tc<=400"}, "by_class": by_cls, "rows": rows}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved {len(rows)} molecules -> {OUT_JSON}")
    for i in range(1, 9):
        print(f"  Class {i}: {by_cls[i]}")


if __name__ == "__main__":
    main()
