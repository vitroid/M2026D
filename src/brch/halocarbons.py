"""Curated 30-molecule halocarbon & control library (OPLS-AA nonbonded + 273 K P_sat).

All geometries are constructed from standard experimental bond lengths and bond angles.
Non-bonded LJ parameters follow standard OPLS-AA (Jorgensen et al. 1996; Watkins &
Jorgensen 2001) with charge-neutral partial charges. Experimental 273.15 K saturation
vapor pressures P_sat and known experimental pure hydrate structures are included for
validation and liquid-phase separation ceiling checks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from vdwp.cage import RigidMolecule, build_rigid_molecule

# Standard OPLS-AA Lennard-Jones parameters: (mass [g/mol], sigma [AA], epsilon [kJ/mol])
ATOM_OPLS: dict[str, tuple[float, float, float]] = {
    "C_sp3": (12.011, 3.50, 0.276144),
    "C_sp2": (12.011, 3.55, 0.317984),
    "H_sp3": (1.008, 2.50, 0.125520),
    "H_sp2": (1.008, 2.42, 0.125520),
    "F": (18.998, 2.95, 0.221752),
    "Cl": (35.453, 3.40, 1.255200),
    "Br": (79.904, 3.47, 1.966480),
    "I": (126.904, 3.75, 2.510400),
    "S_sf6": (32.065, 3.25, 1.046000),
    "F_sf6": (18.998, 2.95, 0.221752),
}

# Typical C-X single bond lengths [AA]
BOND_C_SP3: dict[str, float] = {"H": 1.090, "F": 1.350, "Cl": 1.775, "Br": 1.939, "I": 2.139}
BOND_C_SP2: dict[str, float] = {"H": 1.085, "F": 1.335, "Cl": 1.730}


@dataclass(frozen=True)
class HalocarbonEntry:
    """Halocarbon candidate with RigidMolecule, 273.15 K P_sat, and experimental reference."""

    code: str
    formula: str
    family: str
    molecule: RigidMolecule
    p_sat_273k_pa: float | None  # None if supercritical at 273.15 K
    exp_pure_structure: str  # Known experimental structure ('CS1', 'CS2', 'unknown', etc.)


def _tetrahedral_directions() -> list[np.ndarray]:
    """Return 4 exact unit vectors pointing to the vertices of a regular tetrahedron."""
    v = np.array(
        [
            [0.0, 0.0, 1.0],
            [math.sqrt(8.0 / 9.0), 0.0, -1.0 / 3.0],
            [-math.sqrt(2.0 / 9.0), math.sqrt(2.0 / 3.0), -1.0 / 3.0],
            [-math.sqrt(2.0 / 9.0), -math.sqrt(2.0 / 3.0), -1.0 / 3.0],
        ],
        dtype=np.float64,
    )
    return [row / np.linalg.norm(row) for row in v]


def _build_c1_methane(
    name: str,
    substituents: tuple[str, str, str, str],
    q_subs: tuple[float, float, float, float],
    symm: int,
) -> RigidMolecule:
    """Build a tetrahedral C(X1)(X2)(X3)(X4) molecule with exact neutrality."""
    dirs = _tetrahedral_directions()
    q_c = -sum(q_subs)
    c_mass, c_sig, c_eps = ATOM_OPLS["C_sp3"]
    sites = [("C", (0.0, 0.0, 0.0), c_mass, c_sig, c_eps, q_c)]
    for i, (el, q) in enumerate(zip(substituents, q_subs)):
        key = "H_sp3" if el == "H" else el
        mass, sig, eps = ATOM_OPLS[key]
        pos = dirs[i] * BOND_C_SP3[el]
        sites.append((f"{el}{i + 1}", (float(pos[0]), float(pos[1]), float(pos[2])), mass, sig, eps, q))
    return build_rigid_molecule(name=name, sites=sites, symmetry_number=symm)


def _build_c2_alkene(
    name: str,
    left_subs: tuple[str, str],  # (top, bottom) on C1 at -x
    right_subs: tuple[str, str],  # (top, bottom) on C2 at +x
    q_left: tuple[float, float],
    q_right: tuple[float, float],
    symm: int,
    r_cc: float = 1.335,
) -> RigidMolecule:
    """Build planar C2X4 alkene in the xy-plane with 120 deg sp2 bond angles."""
    half = 0.5 * r_cc
    c_mass, c_sig, c_eps = ATOM_OPLS["C_sp2"]
    q_c1 = -sum(q_left)
    q_c2 = -sum(q_right)
    sites = [
        ("C1", (-half, 0.0, 0.0), c_mass, c_sig, c_eps, q_c1),
        ("C2", (+half, 0.0, 0.0), c_mass, c_sig, c_eps, q_c2),
    ]
    ang = math.radians(60.0)
    # C1 bonds go to (-cos60, +/- sin60), C2 bonds go to (+cos60, +/- sin60)
    for idx, (el, q, sgn) in enumerate(
        [
            (left_subs[0], q_left[0], +1.0),
            (left_subs[1], q_left[1], -1.0),
        ]
    ):
        key = "H_sp2" if el == "H" else el
        m, s, e = ATOM_OPLS[key]
        r = BOND_C_SP2[el]
        sites.append((f"{el}L{idx + 1}", (-half - r * math.cos(ang), sgn * r * math.sin(ang), 0.0), m, s, e, q))
    for idx, (el, q, sgn) in enumerate(
        [
            (right_subs[0], q_right[0], +1.0),
            (right_subs[1], q_right[1], -1.0),
        ]
    ):
        key = "H_sp2" if el == "H" else el
        m, s, e = ATOM_OPLS[key]
        r = BOND_C_SP2[el]
        sites.append((f"{el}R{idx + 1}", (+half + r * math.cos(ang), sgn * r * math.sin(ang), 0.0), m, s, e, q))
    return build_rigid_molecule(name=name, sites=sites, symmetry_number=symm)


def _build_c2_alkane_staggered(
    name: str,
    left_subs: tuple[str, str, str],
    right_subs: tuple[str, str, str],
    q_left: tuple[float, float, float],
    q_right: tuple[float, float, float],
    symm: int,
    r_cc: float = 1.530,
) -> RigidMolecule:
    """Build staggered tetrahedral C2X6 ethane derivative along the z-axis."""
    half = 0.5 * r_cc
    c_mass, c_sig, c_eps = ATOM_OPLS["C_sp3"]
    q_c1 = -sum(q_left)
    q_c2 = -sum(q_right)
    sites = [
        ("C1", (0.0, 0.0, -half), c_mass, c_sig, c_eps, q_c1),
        ("C2", (0.0, 0.0, +half), c_mass, c_sig, c_eps, q_c2),
    ]
    tet_angle = math.radians(109.4712)
    sin_t = math.sin(tet_angle)
    cos_t = math.cos(tet_angle)  # -1/3

    # C1 at -half: substituents point outward toward -z (z = -half + r*cos_t)
    for k, (el, q) in enumerate(zip(left_subs, q_left)):
        key = "H_sp3" if el == "H" else el
        m, s, e = ATOM_OPLS[key]
        r = BOND_C_SP3[el]
        phi = 2.0 * math.pi * k / 3.0
        sites.append(
            (f"{el}L{k + 1}", (r * sin_t * math.cos(phi), r * sin_t * math.sin(phi), -half + r * cos_t), m, s, e, q)
        )
    # C2 at +half: staggered by +60 deg, substituents point outward toward +z (z = +half - r*cos_t)
    for k, (el, q) in enumerate(zip(right_subs, q_right)):
        key = "H_sp3" if el == "H" else el
        m, s, e = ATOM_OPLS[key]
        r = BOND_C_SP3[el]
        phi = 2.0 * math.pi * k / 3.0 + math.pi / 3.0
        sites.append(
            (f"{el}R{k + 1}", (r * sin_t * math.cos(phi), r * sin_t * math.sin(phi), +half - r * cos_t), m, s, e, q)
        )
    return build_rigid_molecule(name=name, sites=sites, symmetry_number=symm)


def _build_sf6() -> RigidMolecule:
    """Octahedral SF6 control molecule (r_SF = 1.564 AA, CS-II control)."""
    sm, ss, se = ATOM_OPLS["S_sf6"]
    fm, fs, fe = ATOM_OPLS["F_sf6"]
    r = 1.564
    q_f = -0.11
    sites = [("S", (0.0, 0.0, 0.0), sm, ss, se, -6.0 * q_f)]
    for i, d in enumerate([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]):
        sites.append((f"F{i + 1}", (r * d[0], r * d[1], r * d[2]), fm, fs, fe, q_f))
    return build_rigid_molecule("SF6", sites=sites, symmetry_number=24)


def _build_cl2() -> RigidMolecule:
    """2-site LJ Cl2 dihalogen control (Dureckova et al. 2016: r=1.988 AA, sig=3.332, eps=1.482 kJ/mol)."""
    half = 0.5 * 1.988
    eps_kj = 0.3543 * 4.184
    return build_rigid_molecule(
        "Cl2",
        sites=[
            ("Cl1", (0.0, 0.0, +half), 35.453, 3.332, eps_kj, 0.0),
            ("Cl2", (0.0, 0.0, -half), 35.453, 3.332, eps_kj, 0.0),
        ],
        symmetry_number=2,
    )


def build_halocarbon_library() -> list[HalocarbonEntry]:
    """Return 30 curated halocarbons + control molecules spanning CS-I / TS-I / CS-II."""
    return [
        # --- Group 1: C1 Fluoromethanes (HFC / PFC) ---
        HalocarbonEntry(
            "CH3F", "CH3F (R-41)", "C1-HFC",
            _build_c1_methane("CH3F", ("F", "H", "H", "H"), (-0.22, 0.06, 0.06, 0.06), symm=3),
            18.8e5, "CS1",
        ),
        HalocarbonEntry(
            "CH2F2", "CH2F2 (R-32)", "C1-HFC",
            _build_c1_methane("CH2F2", ("F", "F", "H", "H"), (-0.20, -0.20, 0.10, 0.10), symm=2),
            8.13e5, "CS1",
        ),
        HalocarbonEntry(
            "CHF3", "CHF3 (R-23)", "C1-HFC",
            _build_c1_methane("CHF3", ("F", "F", "F", "H"), (-0.16, -0.16, -0.16, 0.12), symm=3),
            25.0e5, "CS1",
        ),
        HalocarbonEntry(
            "CF4", "CF4 (R-14)", "C1-PFC",
            _build_c1_methane("CF4", ("F", "F", "F", "F"), (-0.12, -0.12, -0.12, -0.12), symm=12),
            None, "CS1",  # Tc = 227.5 K (supercritical at 273 K)
        ),
        # --- Group 2: C1 Chloro/Bromo/Iodo-methanes & Mixed Halomethanes ---
        HalocarbonEntry(
            "CH3Cl", "CH3Cl (R-40)", "C1-Cl",
            _build_c1_methane("CH3Cl", ("Cl", "H", "H", "H"), (-0.20, 0.06, 0.06, 0.06), symm=3),
            2.54e5, "CS1",
        ),
        HalocarbonEntry(
            "CH3Br", "CH3Br (R-40B1)", "C1-Br",
            _build_c1_methane("CH3Br", ("Br", "H", "H", "H"), (-0.20, 0.06, 0.06, 0.06), symm=3),
            0.88e5, "CS1",
        ),
        HalocarbonEntry(
            "CH3I", "CH3I", "C1-I",
            _build_c1_methane("CH3I", ("I", "H", "H", "H"), (-0.16, 0.06, 0.06, 0.06), symm=3),
            0.187e5, "CS2",
        ),
        HalocarbonEntry(
            "CH2ClF", "CH2ClF (R-31)", "C1-HCFC",
            _build_c1_methane("CH2ClF", ("Cl", "F", "H", "H"), (-0.18, -0.20, 0.10, 0.10), symm=1),
            1.47e5, "CS1",
        ),
        HalocarbonEntry(
            "CHF2Cl", "CHF2Cl (R-22)", "C1-HCFC",
            _build_c1_methane("CHF2Cl", ("Cl", "F", "F", "H"), (-0.14, -0.16, -0.16, 0.12), symm=1),
            4.98e5, "CS1",
        ),
        HalocarbonEntry(
            "CF3Cl", "CF3Cl (R-13)", "C1-CFC",
            _build_c1_methane("CF3Cl", ("Cl", "F", "F", "F"), (-0.10, -0.12, -0.12, -0.12), symm=3),
            19.7e5, "CS2",
        ),
        HalocarbonEntry(
            "CF3Br", "CF3Br (Halon-1301)", "C1-Halon",
            _build_c1_methane("CF3Br", ("Br", "F", "F", "F"), (-0.10, -0.12, -0.12, -0.12), symm=3),
            8.36e5, "CS2",
        ),
        HalocarbonEntry(
            "CF3I", "CF3I (FIC-13I1)", "C1-I",
            _build_c1_methane("CF3I", ("I", "F", "F", "F"), (-0.08, -0.12, -0.12, -0.12), symm=3),
            2.15e5, "CS2",
        ),
        HalocarbonEntry(
            "CHF2Br", "CHF2Br (Halon-1201)", "C1-Halon",
            _build_c1_methane("CHF2Br", ("Br", "F", "F", "H"), (-0.14, -0.16, -0.16, 0.12), symm=1),
            1.75e5, "unknown",
        ),
        HalocarbonEntry(
            "CH2Cl2", "CH2Cl2 (R-30)", "C1-Cl",
            _build_c1_methane("CH2Cl2", ("Cl", "Cl", "H", "H"), (-0.16, -0.16, 0.10, 0.10), symm=2),
            0.19e5, "CS2",
        ),
        HalocarbonEntry(
            "CHCl2F", "CHCl2F (R-21)", "C1-HCFC",
            _build_c1_methane("CHCl2F", ("Cl", "Cl", "F", "H"), (-0.14, -0.14, -0.16, 0.12), symm=1),
            0.71e5, "CS2",
        ),
        HalocarbonEntry(
            "CF2Cl2", "CF2Cl2 (R-12)", "C1-CFC",
            _build_c1_methane("CF2Cl2", ("Cl", "Cl", "F", "F"), (-0.10, -0.10, -0.12, -0.12), symm=2),
            3.08e5, "CS2",
        ),
        HalocarbonEntry(
            "CHCl3", "CHCl3 (R-20)", "C1-Cl",
            _build_c1_methane("CHCl3", ("Cl", "Cl", "Cl", "H"), (-0.12, -0.12, -0.12, 0.14), symm=3),
            0.081e5, "CS2",
        ),
        # --- Group 3: C2 Elongated Fluoro/Chloro-Alkenes (Br2-like anisotropic rods!) ---
        HalocarbonEntry(
            "CH2CHF", "CH2=CHF (R-1141)", "C2-HFO",
            _build_c2_alkene("CH2CHF", ("H", "H"), ("F", "H"), (0.115, 0.115), (-0.18, 0.115), symm=1),
            13.7e5, "unknown",
        ),
        HalocarbonEntry(
            "CH2CF2", "CH2=CF2 (R-1132a)", "C2-HFO",
            _build_c2_alkene("CH2CF2", ("H", "H"), ("F", "F"), (0.115, 0.115), (-0.16, -0.16), symm=2),
            20.8e5, "unknown",
        ),
        HalocarbonEntry(
            "trans_CHFCHF", "trans-CHF=CHF (R-1132E)", "C2-HFO",
            _build_c2_alkene("trans_CHFCHF", ("F", "H"), ("H", "F"), (-0.18, 0.115), (0.115, -0.18), symm=2),
            5.5e5, "unknown",
        ),
        HalocarbonEntry(
            "cis_CHFCHF", "cis-CHF=CHF (R-1132Z)", "C2-HFO",
            _build_c2_alkene("cis_CHFCHF", ("F", "H"), ("F", "H"), (-0.18, 0.115), (-0.18, 0.115), symm=2),
            4.0e5, "unknown",
        ),
        HalocarbonEntry(
            "CH2CHCl", "CH2=CHCl (R-1140)", "C2-Cl-alkene",
            _build_c2_alkene("CH2CHCl", ("H", "H"), ("Cl", "H"), (0.115, 0.115), (-0.16, 0.115), symm=1),
            1.72e5, "CS1/CS2",
        ),
        HalocarbonEntry(
            "C2F4", "CF2=CF2 (TFE)", "C2-PFC-alkene",
            _build_c2_alkene("C2F4", ("F", "F"), ("F", "F"), (-0.12, -0.12), (-0.12, -0.12), symm=4),
            17.0e5, "unknown",
        ),
        # --- Group 4: C2 Fluoro/Chloro-Alkanes (HFC / PFC) ---
        HalocarbonEntry(
            "C2H5F", "CH3CH2F (R-161)", "C2-HFC",
            _build_c2_alkane_staggered("C2H5F", ("H", "H", "H"), ("F", "H", "H"), (0.06, 0.06, 0.06), (-0.22, 0.06, 0.06), symm=1),
            4.35e5, "CS1/CS2",
        ),
        HalocarbonEntry(
            "CH3CHF2", "CH3CHF2 (R-152a)", "C2-HFC",
            _build_c2_alkane_staggered("CH3CHF2", ("H", "H", "H"), ("F", "F", "H"), (0.06, 0.06, 0.06), (-0.20, -0.20, 0.10), symm=1),
            2.64e5, "CS1/CS2",
        ),
        HalocarbonEntry(
            "CH3CF3", "CH3CF3 (R-143a)", "C2-HFC",
            _build_c2_alkane_staggered("CH3CF3", ("H", "H", "H"), ("F", "F", "F"), (0.06, 0.06, 0.06), (-0.16, -0.16, -0.16), symm=3),
            6.23e5, "CS2",
        ),
        HalocarbonEntry(
            "CH2FCF3", "CH2FCF3 (R-134a)", "C2-HFC",
            _build_c2_alkane_staggered("CH2FCF3", ("F", "H", "H"), ("F", "F", "F"), (-0.20, 0.08, 0.08), (-0.16, -0.16, -0.16), symm=1),
            2.93e5, "CS2",
        ),
        HalocarbonEntry(
            "C2F6", "C2F6 (R-116)", "C2-PFC",
            _build_c2_alkane_staggered("C2F6", ("F", "F", "F"), ("F", "F", "F"), (-0.12, -0.12, -0.12), (-0.12, -0.12, -0.12), symm=6),
            18.6e5, "CS2",
        ),
        HalocarbonEntry(
            "C2H5Cl", "CH3CH2Cl (R-160)", "C2-Cl",
            _build_c2_alkane_staggered("C2H5Cl", ("H", "H", "H"), ("Cl", "H", "H"), (0.06, 0.06, 0.06), (-0.20, 0.06, 0.06), symm=1),
            0.62e5, "CS2",
        ),
        # --- Controls: Cl2 (CS-I dihalogen) & SF6 (CS-II spherical) ---
        HalocarbonEntry("Cl2", "Cl2", "Control-Halogen", _build_cl2(), 3.70e5, "CS1"),
        HalocarbonEntry("SF6", "SF6", "Control-SF6", _build_sf6(), 12.6e5, "CS2"),
    ]

