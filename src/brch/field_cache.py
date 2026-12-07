"""External-to-Dropbox disk cache for TIP4P/Ice 3D cage potential field ensembles."""

from __future__ import annotations

import os
from pathlib import Path

from vdwp.cage import (
    CagePotentialField,
    StructureName,
    build_cage_potential_field,
    extract_cage_environment,
    generate_tip4pice_lattice,
)

DEFAULT_CACHE_DIR = Path(
    os.environ.get("BRCH_FIELD_CACHE", str(Path.home() / ".cache" / "brch" / "fields"))
)

# Canonical 4-cage mapping (one representative crystal host per cage type, matching MT2022):
#   12 -> CS1 (5^12), 14 -> CS1 (5^12 6^2), 15 -> TS1 (5^12 6^3), 16 -> CS2 (5^12 6^4)
CANONICAL_CAGE_HOST: dict[int, StructureName] = {
    12: "CS1",
    14: "CS1",
    15: "TS1",
    16: "CS2",
}


def field_cache_path(
    structure: StructureName,
    cage_type: int,
    replica_idx: int,
    *,
    spacing_aa: float = 0.12,
    ewald_alpha: float = 0.36,
    seed: int = 1,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> Path:
    h_tag = f"h{int(round(spacing_aa * 100)):02d}"
    a_tag = f"a{int(round(ewald_alpha * 100)):02d}"
    return cache_dir / f"{structure}_c{cage_type}_s{seed}_r{replica_idx}_{h_tag}_{a_tag}.npz"


def load_or_build_cage_ensemble(
    structure: StructureName,
    cage_type: int,
    n_cages: int = 4,
    *,
    spacing_aa: float = 0.12,
    ewald_alpha: float = 0.36,
    seed: int = 1,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    verbose: bool = True,
) -> list[CagePotentialField]:
    """Load (or build and cache outside Dropbox) ``n_cages`` proton-disordered 3D cage fields."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    fields: list[CagePotentialField] = []
    missing_reps: list[int] = []

    for r in range(n_cages):
        p = field_cache_path(
            structure,
            cage_type,
            r,
            spacing_aa=spacing_aa,
            ewald_alpha=ewald_alpha,
            seed=seed,
            cache_dir=cache_dir,
        )
        if p.exists():
            fields.append(CagePotentialField.load_npz(p))
        else:
            missing_reps.append(r)

    if not missing_reps:
        return fields

    if verbose:
        print(
            f"[field_cache] Building {len(missing_reps)}/{n_cages} TIP4P/Ice fields for "
            f"{structure} {cage_type}-hedron (h={spacing_aa:.2f} AA) -> {cache_dir}"
        )
    lattice = generate_tip4pice_lattice(structure, seed=seed)
    c_indices = lattice.cage_indices(cage_type)
    if len(c_indices) < n_cages:
        raise ValueError(
            f"{structure} supercell has only {len(c_indices)} cages of type {cage_type}, "
            f"requested {n_cages}."
        )

    # Rebuild ordered list [0..n_cages-1]
    out: list[CagePotentialField] = []
    loaded_iter = iter(fields)
    for r in range(n_cages):
        p = field_cache_path(
            structure,
            cage_type,
            r,
            spacing_aa=spacing_aa,
            ewald_alpha=ewald_alpha,
            seed=seed,
            cache_dir=cache_dir,
        )
        if r in missing_reps:
            env = extract_cage_environment(lattice, c_indices[r])
            fld = build_cage_potential_field(env, spacing_aa=spacing_aa, ewald_alpha=ewald_alpha)
            fld.save_npz(p)
            out.append(fld)
        else:
            out.append(next(loaded_iter))
    return out


def load_canonical_4cage_ensembles(
    n_cages: int = 4,
    *,
    spacing_aa: float = 0.12,
    ewald_alpha: float = 0.36,
    seed: int = 1,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    verbose: bool = True,
) -> dict[int, list[CagePotentialField]]:
    """Load or build cached 3D field ensembles for all 4 canonical cages {12, 14, 15, 16}."""
    return {
        ct: load_or_build_cage_ensemble(
            host,
            ct,
            n_cages=n_cages,
            spacing_aa=spacing_aa,
            ewald_alpha=ewald_alpha,
            seed=seed,
            cache_dir=cache_dir,
            verbose=verbose,
        )
        for ct, host in CANONICAL_CAGE_HOST.items()
    }
