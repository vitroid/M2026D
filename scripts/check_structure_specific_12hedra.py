"""Check structure-specific 12-hedra (CS1-12 vs CS2-12 vs TS1-12a[8] & TS1-12b[2]) for all partners & top agents."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from vdwp.cage import (
    CagePotentialField,
    build_cage_potential_field,
    combine_cage_histograms,
    extract_cage_environment,
    generate_tip4pice_lattice,
    integrate_cage,
)

from brch.br2_models import STANDARD_PARTNERS
from brch.field_cache import DEFAULT_CACHE_DIR, load_canonical_4cage_ensembles, load_or_build_cage_ensemble
from brch.low_tc_library import build_low_tc_library

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "results" / "structure_specific_12hedra.json"


def _load_or_build_ts1_12(ts1, tag: str, indices: list[int], n: int = 4) -> list[CagePotentialField]:
    out = []
    for r in range(n):
        p = DEFAULT_CACHE_DIR / f"TS1_c12_{tag}_s1_r{r}_h12_a36.npz"
        if p.exists():
            out.append(CagePotentialField.load_npz(p))
        else:
            env = extract_cage_environment(ts1, indices[r])
            fld = build_cage_potential_field(env, spacing_aa=0.12, ewald_alpha=0.36)
            fld.save_npz(p)
            out.append(fld)
    return out


def main() -> None:
    t0 = time.perf_counter()
    T = 273.15
    canon = load_canonical_4cage_ensembles(n_cages=4, verbose=False)
    f_cs1_12 = canon[12]
    f_cs2_12 = load_or_build_cage_ensemble("CS2", 12, n_cages=4, verbose=True)

    # Split TS1 supercell 12-hedra into 8-fold (topo n12=2) and 2-fold (topo n12=4)
    ts1 = generate_tip4pice_lattice("TS1", seed=1)  # (1,1,2) supercell -> 16 of 12a + 4 of 12b
    pos, sizes, box = ts1.cage_centers, ts1.cage_types, np.diag(ts1.cell)

    def pbc_dist(a, b):
        d = a - b
        d -= box * np.round(d / box)
        return float(np.linalg.norm(d))

    idx_12a, idx_12b = [], []
    for i in ts1.cage_indices(12):
        n12 = sum(
            1 for j in range(len(pos))
            if j != i and sizes[j] == 12 and pbc_dist(pos[i], pos[j]) < 7.2
        )
        (idx_12b if n12 == 4 else idx_12a).append(i)

    print(f"TS1 supercell 12-hedra: 12a(8/172)={len(idx_12a)}, 12b(2/172)={len(idx_12b)}")
    f_ts1_12a = _load_or_build_ts1_12(ts1, "8fold", idx_12a, n=4)
    f_ts1_12b = _load_or_build_ts1_12(ts1, "2fold", idx_12b, n=4)
    print(f"All 12-hedron field ensembles ready in {time.perf_counter() - t0:.1f}s.\n")

    low_tc = {e.code: e.molecule for e in build_low_tc_library()}
    mols = {
        "CH4": STANDARD_PARTNERS["CH4"],
        "CO2": STANDARD_PARTNERS["CO2"],
        "Xe": STANDARD_PARTNERS["Xe"],
        "C2H6": STANDARD_PARTNERS["C2H6"],
        "Ar": STANDARD_PARTNERS["Ar"],
        "N2": STANDARD_PARTNERS["N2"],
        "cC3H6": low_tc["cC3H6"],
        "CHF2Cl": low_tc["CHF2Cl"],
        "CH3CHF2": low_tc["CH3CHF2"],
        "CF3Cl": low_tc["CF3Cl"],
        "CH3CF3": low_tc["CH3CF3"],
        "CH2FCF3": low_tc["CH2FCF3"],
    }

    def eval_ens(fields, mol):
        hists = [
            integrate_cage(f, mol, target_stage2_samples=131072, n_replicates=4, seed=700 + i)
            for i, f in enumerate(fields)
        ]
        val, se = combine_cage_histograms(hists).free_energy(T)
        return float(val), float(se)

    print(
        f"{'Guest':10s} {'CS1-12':>8s} {'CS2-12':>8s} {'TS1-12a':>8s} {'TS1-12b':>8s} | "
        f"{'d(CS2)':>7s} {'d(12a)':>7s} {'d(12b)':>7s}"
    )
    print("-" * 74)
    out = {}
    for name, mol in mols.items():
        v_cs1, s1 = eval_ens(f_cs1_12, mol)
        v_cs2, s2 = eval_ens(f_cs2_12, mol)
        v_12a, sa = eval_ens(f_ts1_12a, mol)
        v_12b, sb = eval_ens(f_ts1_12b, mol)
        out[name] = {
            "f12_CS1": v_cs1, "se_CS1": s1,
            "f12_CS2": v_cs2, "se_CS2": s2,
            "f12_TS1_8": v_12a, "se_TS1_8": sa,
            "f12_TS1_2": v_12b, "se_TS1_2": sb,
        }
        print(
            f"{name:10s} {v_cs1:8.2f} {v_cs2:8.2f} {v_12a:8.2f} {v_12b:8.2f} | "
            f"{v_cs2-v_cs1:+7.2f} {v_12a-v_cs1:+7.2f} {v_12b-v_cs1:+7.2f}"
        )

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_JSON} (elapsed {time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
