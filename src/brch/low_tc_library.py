"""Wave-2 targeted low-Tc (<= 400 K) molecular library for Wyckoff TS-I + PR-EOS screening.

Covers eco-friendly HFCs, ultra-low-GWP HFOs, fluorinated ethers, non-halogenated ethers
(DME), small cyclic/alkene/alkane hydrocarbons, and low-Tc inorganic fluorides, together
with NIST critical constants (Tc, Pc, omega) for Peng--Robinson EOS + binary VLE analysis.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from vdwp.cage import RigidMolecule, build_rigid_molecule
from vdwp.models import GuestParams

from brch.halocarbons import (
    ATOM_OPLS,
    BOND_C_SP2,
    BOND_C_SP3,
    _build_c2_alkane_staggered,
    _build_c2_alkene,
    build_halocarbon_library,
)

# Additional OPLS-AA atom types: (mass [g/mol], sigma [AA], epsilon [kJ/mol])
EXTRA_OPLS: dict[str, tuple[float, float, float]] = {
    "O_ether": (15.999, 2.90, 0.585760),
    "O_sulfone": (15.999, 2.96, 0.711280),
    "S_sulfone": (32.065, 3.55, 1.046000),
    "N_nf3": (14.007, 3.25, 0.711280),
}


@dataclass(frozen=True)
class LowTcEntry:
    """Low-Tc candidate molecule with NIST Peng--Robinson EOS constants."""

    code: str
    label: str
    family: str
    molecule: RigidMolecule
    tc_k: float
    pc_mpa: float
    omega: float
    exp_pure_structure: str
    exp_p_diss_273k_bar: float | None = None  # Literature 273 K dissociation pressure if known

    def to_eos_guest(self) -> GuestParams:
        return GuestParams(
            name=self.code,
            a=0.0,
            sigma=3.5,
            eps_k=150.0,
            Tc=self.tc_k,
            Pc=self.pc_mpa * 1e6,
            omega=self.omega,
        )


def _add_methyl_or_cf3(
    sites: list[tuple[str, tuple[float, float, float], float, float, float, float]],
    prefix: str,
    c_pos: np.ndarray,
    axis_inward: np.ndarray,
    subs: tuple[str, str, str],
    q_subs: tuple[float, float, float],
    q_c_extra: float = 0.0,
    phi0: float = 0.0,
) -> None:
    """Attach a tetrahedral C(X1,X2,X3) group at ``c_pos`` pointing away from ``axis_inward``."""
    u = -axis_inward / np.linalg.norm(axis_inward)  # outward direction
    ref = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(u, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)

    c_m, c_s, c_e = ATOM_OPLS["C_sp3"]
    q_c = -sum(q_subs) + q_c_extra
    sites.append((f"C_{prefix}", (float(c_pos[0]), float(c_pos[1]), float(c_pos[2])), c_m, c_s, c_e, q_c))

    # Angle from outward axis u to each C-X bond = 180 - 109.47 = 70.5288 deg (cos = 1/3, sin = sqrt(8/9))
    cos_a = 1.0 / 3.0
    sin_a = math.sqrt(8.0 / 9.0)
    for k, (el, q) in enumerate(zip(subs, q_subs)):
        key = "H_sp3" if el == "H" else el
        m, s, e = ATOM_OPLS[key]
        r = BOND_C_SP3[el]
        phi = phi0 + 2.0 * math.pi * k / 3.0
        d = cos_a * u + sin_a * (math.cos(phi) * e1 + math.sin(phi) * e2)
        p = c_pos + r * d
        sites.append((f"{el}_{prefix}{k + 1}", (float(p[0]), float(p[1]), float(p[2])), m, s, e, q))


def _build_ether(
    name: str,
    left_subs: tuple[str, str, str],
    right_subs: tuple[str, str, str],
    q_left: tuple[float, float, float],
    q_right: tuple[float, float, float],
    q_o: float,
    symm: int,
    q_c_left_extra: float = 0.0,
    q_c_right_extra: float = 0.0,
) -> RigidMolecule:
    """Build bent C-O-C ether (r_CO = 1.410 AA, angle COC = 111.7 deg) in xy-plane."""
    r_co = 1.410
    half_ang = math.radians(111.7 / 2.0)
    om, osig, oeps = EXTRA_OPLS["O_ether"]
    sites: list[tuple[str, tuple[float, float, float], float, float, float, float]] = [
        ("O", (0.0, 0.0, 0.0), om, osig, oeps, q_o)
    ]
    c1 = np.array([-r_co * math.sin(half_ang), -r_co * math.cos(half_ang), 0.0])
    c2 = np.array([+r_co * math.sin(half_ang), -r_co * math.cos(half_ang), 0.0])
    # Inward vector points from C back to O
    _add_methyl_or_cf3(sites, "L", c1, -c1, left_subs, q_left, q_c_extra=q_c_left_extra, phi0=0.0)
    _add_methyl_or_cf3(sites, "R", c2, -c2, right_subs, q_right, q_c_extra=q_c_right_extra, phi0=0.0)
    return build_rigid_molecule(name=name, sites=sites, symmetry_number=symm)


def _build_cyclopropane() -> RigidMolecule:
    """All-atom OPLS-AA cyclopropane (D3h, r_CC=1.510 AA, r_CH=1.089 AA, HCH=115 deg)."""
    r_cc = 1.510
    r_ring = r_cc / math.sqrt(3.0)
    r_ch = 1.089
    half_hch = math.radians(57.5)
    cm, cs, ce = ATOM_OPLS["C_sp3"]
    hm, hs, he = ATOM_OPLS["H_sp3"]
    sites = []
    for k in range(3):
        phi = 2.0 * math.pi * k / 3.0
        ux, uy = math.cos(phi), math.sin(phi)
        cx, cy = r_ring * ux, r_ring * uy
        sites.append((f"C{k + 1}", (cx, cy, 0.0), cm, cs, ce, -0.12))
        for j, sgn in enumerate((+1.0, -1.0)):
            hx = cx + r_ch * math.cos(half_hch) * ux
            hy = cy + r_ch * math.cos(half_hch) * uy
            hz = sgn * r_ch * math.sin(half_hch)
            sites.append((f"H{k + 1}_{j + 1}", (hx, hy, hz), hm, hs, he, +0.06))
    return build_rigid_molecule("cC3H6", sites=sites, symmetry_number=6)


def _build_propane() -> RigidMolecule:
    """All-atom OPLS-AA propane (C2v, r_CC=1.529 AA, angle CCC=112.7 deg)."""
    r_cc = 1.529
    half_ang = math.radians(112.7 / 2.0)
    cm, cs, ce = ATOM_OPLS["C_sp3"]
    hm, hs, he = ATOM_OPLS["H_sp3"]
    sites: list[tuple[str, tuple[float, float, float], float, float, float, float]] = [
        ("C2", (0.0, 0.0, 0.0), cm, cs, ce, -0.12),
    ]
    # Central CH2 hydrogens point in +y and +/-z
    r_ch = BOND_C_SP3["H"]
    half_hch = math.radians(107.8 / 2.0)
    sites.append(("H2a", (0.0, +r_ch * math.cos(half_hch), +r_ch * math.sin(half_hch)), hm, hs, he, +0.06))
    sites.append(("H2b", (0.0, +r_ch * math.cos(half_hch), -r_ch * math.sin(half_hch)), hm, hs, he, +0.06))

    c1 = np.array([-r_cc * math.sin(half_ang), -r_cc * math.cos(half_ang), 0.0])
    c3 = np.array([+r_cc * math.sin(half_ang), -r_cc * math.cos(half_ang), 0.0])
    _add_methyl_or_cf3(sites, "1", c1, -c1, ("H", "H", "H"), (0.06, 0.06, 0.06))
    _add_methyl_or_cf3(sites, "3", c3, -c3, ("H", "H", "H"), (0.06, 0.06, 0.06))
    return build_rigid_molecule("C3H8", sites=sites, symmetry_number=2)


def _build_c3_propene_deriv(
    name: str,
    c1_subs: tuple[str, str],  # =C1(sub_top, sub_bot) at x=-half
    c2_sub: str,               # -C2(sub_bot)= at x=+half
    c3_subs: tuple[str, str, str],
    q_c1: tuple[float, float],
    q_c2_sub: float,
    q_c3: tuple[float, float, float],
) -> RigidMolecule:
    """Build planar C1=C2-C3(X3) propene / HFO-1234yf / HFO-1234ze(E)."""
    r_double = 1.335
    r_single = 1.500
    c2m, c2s, c2e = ATOM_OPLS["C_sp2"]
    sites: list[tuple[str, tuple[float, float, float], float, float, float, float]] = [
        ("C1", (-0.5 * r_double, 0.0, 0.0), c2m, c2s, c2e, -sum(q_c1)),
        ("C2", (+0.5 * r_double, 0.0, 0.0), c2m, c2s, c2e, -q_c2_sub),
    ]
    ang = math.radians(60.0)
    for idx, (el, q, sgn) in enumerate([(c1_subs[0], q_c1[0], +1.0), (c1_subs[1], q_c1[1], -1.0)]):
        key = "H_sp2" if el == "H" else el
        m, s, e = ATOM_OPLS[key]
        r = BOND_C_SP2[el]
        sites.append((f"{el}1_{idx + 1}", (-0.5 * r_double - r * math.cos(ang), sgn * r * math.sin(ang), 0.0), m, s, e, q))

    # C2 bottom substituent at -60 deg from +x
    key = "H_sp2" if c2_sub == "H" else c2_sub
    m, s, e = ATOM_OPLS[key]
    r = BOND_C_SP2[c2_sub]
    sites.append((f"{c2_sub}2", (+0.5 * r_double + r * math.cos(ang), -r * math.sin(ang), 0.0), m, s, e, q_c2_sub))

    # C3 attached at +60 deg from +x on C2
    c2_pos = np.array([+0.5 * r_double, 0.0, 0.0])
    c3_pos = c2_pos + r_single * np.array([math.cos(ang), +math.sin(ang), 0.0])
    _add_methyl_or_cf3(sites, "3", c3_pos, c2_pos - c3_pos, c3_subs, q_c3)
    return build_rigid_molecule(name=name, sites=sites, symmetry_number=1)


def _build_so2f2() -> RigidMolecule:
    """Sulfuryl fluoride SO2F2 (C2v: r_SO=1.405 AA, OSO=124 deg; r_SF=1.530 AA, FSF=96.1 deg)."""
    sm, ss, se = EXTRA_OPLS["S_sulfone"]
    om, osig, oeps = EXTRA_OPLS["O_sulfone"]
    fm, fs, fe = ATOM_OPLS["F"]
    r_so, a_so = 1.405, math.radians(124.0 / 2.0)
    r_sf, a_sf = 1.530, math.radians(96.1 / 2.0)
    sites = [
        ("S", (0.0, 0.0, 0.0), sm, ss, se, +0.80),
        ("O1", (+r_so * math.sin(a_so), 0.0, +r_so * math.cos(a_so)), om, osig, oeps, -0.25),
        ("O2", (-r_so * math.sin(a_so), 0.0, +r_so * math.cos(a_so)), om, osig, oeps, -0.25),
        ("F1", (0.0, +r_sf * math.sin(a_sf), -r_sf * math.cos(a_sf)), fm, fs, fe, -0.15),
        ("F2", (0.0, -r_sf * math.sin(a_sf), -r_sf * math.cos(a_sf)), fm, fs, fe, -0.15),
    ]
    return build_rigid_molecule("SO2F2", sites=sites, symmetry_number=2)


def _build_nf3() -> RigidMolecule:
    """Nitrogen trifluoride NF3 (C3v: r_NF=1.371 AA, FNF=102.2 deg)."""
    nm, ns, ne = EXTRA_OPLS["N_nf3"]
    fm, fs, fe = ATOM_OPLS["F"]
    r = 1.371
    # sin(theta) = 2/sqrt(3) * sin(FNF/2) where theta is angle from C3 axis
    sin_t = (2.0 / math.sqrt(3.0)) * math.sin(math.radians(102.2 / 2.0))
    cos_t = math.sqrt(max(0.0, 1.0 - sin_t * sin_t))
    sites = [("N", (0.0, 0.0, 0.0), nm, ns, ne, +0.30)]
    for k in range(3):
        phi = 2.0 * math.pi * k / 3.0
        sites.append((f"F{k + 1}", (r * sin_t * math.cos(phi), r * sin_t * math.sin(phi), -r * cos_t), fm, fs, fe, -0.10))
    return build_rigid_molecule("NF3", sites=sites, symmetry_number=3)


def build_low_tc_library() -> list[LowTcEntry]:
    """Return 25 low-Tc (<= 400 K) candidates spanning Wave-1 + Wave-2 families."""
    w1 = {e.code: e for e in build_halocarbon_library()}
    return [
        # --- New Wave-2 C2 HFCs & CFCs ---
        LowTcEntry(
            "CHF2CF3", "CHF2CF3 (R-125)", "C2-HFC",
            _build_c2_alkane_staggered("CHF2CF3", ("F", "F", "H"), ("F", "F", "F"), (-0.16, -0.16, 0.10), (-0.14, -0.14, -0.14), symm=1),
            339.18, 3.618, 0.3052, "CS2", 1.8,
        ),
        LowTcEntry(
            "CHF2CHF2", "CHF2CHF2 (R-134)", "C2-HFC",
            _build_c2_alkane_staggered("CHF2CHF2", ("F", "F", "H"), ("F", "F", "H"), (-0.16, -0.16, 0.10), (-0.16, -0.16, 0.10), symm=2),
            391.74, 4.640, 0.293, "CS2",
        ),
        LowTcEntry(
            "CH2FCH2F", "CH2FCH2F (R-152)", "C2-HFC",
            _build_c2_alkane_staggered("CH2FCH2F", ("F", "H", "H"), ("F", "H", "H"), (-0.20, 0.08, 0.08), (-0.20, 0.08, 0.08), symm=2),
            386.7, 4.34, 0.260, "unknown",
        ),
        LowTcEntry(
            "C2F5Cl", "CF3CF2Cl (R-115)", "C2-CFC",
            _build_c2_alkane_staggered("C2F5Cl", ("Cl", "F", "F"), ("F", "F", "F"), (-0.10, -0.12, -0.12), (-0.12, -0.12, -0.12), symm=1),
            353.10, 3.129, 0.253, "CS2",
        ),
        # --- New Wave-2 Low-GWP HFOs & Fluoroalkenes ---
        LowTcEntry(
            "CF2CFH", "CF2=CHF (R-1123)", "C2-HFO",
            _build_c2_alkene("CF2CFH", ("F", "F"), ("F", "H"), (-0.14, -0.14), (-0.16, 0.12), symm=1),
            331.73, 4.549, 0.2429, "unknown",
        ),
        LowTcEntry(
            "CF2CFCl", "CF2=CFCl (R-1113)", "C2-Cl-alkene",
            _build_c2_alkene("CF2CFCl", ("F", "F"), ("Cl", "F"), (-0.12, -0.12), (-0.10, -0.12), symm=1),
            378.85, 4.07, 0.297, "unknown",
        ),
        LowTcEntry(
            "HFO1234yf", "CF3CF=CH2 (HFO-1234yf)", "C3-HFO",
            _build_c3_propene_deriv("HFO1234yf", ("H", "H"), "F", ("F", "F", "F"), (0.115, 0.115), -0.16, (-0.12, -0.12, -0.12)),
            367.85, 3.382, 0.278, "CS2",
        ),
        LowTcEntry(
            "HFO1234zeE", "trans-CF3CH=CHF (HFO-1234zeE)", "C3-HFO",
            _build_c3_propene_deriv("HFO1234zeE", ("H", "F"), "H", ("F", "F", "F"), (0.115, -0.18), 0.115, (-0.12, -0.12, -0.12)),
            382.51, 3.636, 0.245, "unknown",
        ),
        # --- New Wave-2 Ethers (incl. DME, experimental TS-I / sII former!) ---
        LowTcEntry(
            "CH3OCH3", "CH3OCH3 (DME / RE-170)", "Ether",
            _build_ether("CH3OCH3", ("H", "H", "H"), ("H", "H", "H"), (0.03, 0.03, 0.03), (0.03, 0.03, 0.03), q_o=-0.40, symm=2, q_c_left_extra=+0.20, q_c_right_extra=+0.20),
            400.35, 5.337, 0.200, "CS2/TS1",
        ),
        LowTcEntry(
            "CF3OCH3", "CF3OCH3 (HFE-143a)", "HFE",
            _build_ether("CF3OCH3", ("F", "F", "F"), ("H", "H", "H"), (-0.12, -0.12, -0.12), (0.04, 0.04, 0.04), q_o=-0.36, symm=1, q_c_left_extra=+0.18, q_c_right_extra=+0.18),
            377.9, 3.80, 0.280, "unknown",
        ),
        # --- New Wave-2 Small Cyclic / Alkene / Alkane Hydrocarbons ---
        LowTcEntry(
            "cC3H6", "c-C3H6 (cyclopropane)", "Cyclic-HC",
            _build_cyclopropane(),
            398.30, 5.580, 0.134, "CS1/CS2", 0.65,
        ),
        LowTcEntry(
            "C3H6", "CH2=CHCH3 (propene)", "C3-HC",
            _build_c3_propene_deriv("C3H6", ("H", "H"), "H", ("H", "H", "H"), (0.115, 0.115), 0.115, (0.06, 0.06, 0.06)),
            364.21, 4.665, 0.143, "CS2", 4.6,
        ),
        LowTcEntry(
            "C3H8", "C3H8 (propane)", "C3-HC",
            _build_propane(),
            369.89, 4.251, 0.152, "CS2", 1.7,
        ),
        # --- New Wave-2 Low-Tc Inorganic Fluorides ---
        LowTcEntry(
            "SO2F2", "SO2F2 (sulfuryl fluoride)", "Inorg-F",
            _build_so2f2(),
            369.7, 3.96, 0.220, "CS2",
        ),
        LowTcEntry(
            "NF3", "NF3", "Inorg-F",
            _build_nf3(),
            239.35, 4.456, 0.135, "CS1",
        ),
        # --- Re-evaluated Wave-1 Low-Tc Candidates (with Wyckoff 8i/8j!) ---
        LowTcEntry("CF3Cl", "CF3Cl (R-13)", "C1-CFC", w1["CF3Cl"].molecule, 302.0, 3.87, 0.174, "CS2", 3.5),
        LowTcEntry("CH3CF3", "CH3CF3 (R-143a)", "C2-HFC", w1["CH3CF3"].molecule, 345.86, 3.761, 0.2615, "CS2", 0.841),
        LowTcEntry("CH2FCF3", "CH2FCF3 (R-134a)", "C2-HFC", w1["CH2FCF3"].molecule, 374.21, 4.059, 0.3268, "CS2", 1.5),
        LowTcEntry("CF3Br", "CF3Br (Halon-1301)", "C1-Halon", w1["CF3Br"].molecule, 340.15, 3.97, 0.171, "CS2", 1.2),
        LowTcEntry("C2F6", "C2F6 (R-116)", "C2-PFC", w1["C2F6"].molecule, 293.00, 3.039, 0.257, "CS2", 8.0),
        LowTcEntry("C2F4", "CF2=CF2 (TFE)", "C2-PFC-alkene", w1["C2F4"].molecule, 307.30, 3.94, 0.360, "unknown"),
        LowTcEntry("CH2CF2", "CH2=CF2 (R-1132a)", "C2-HFO", w1["CH2CF2"].molecule, 303.30, 4.46, 0.177, "unknown"),
        LowTcEntry("CHF2Cl", "CHF2Cl (R-22)", "C1-HCFC", w1["CHF2Cl"].molecule, 369.30, 4.99, 0.221, "CS1", 0.85),
        LowTcEntry("CH3CHF2", "CH3CHF2 (R-152a)", "C2-HFC", w1["CH3CHF2"].molecule, 386.41, 4.517, 0.275, "CS1/CS2", 0.6),
        LowTcEntry("SF6", "SF6", "Control-SF6", w1["SF6"].molecule, 318.79, 3.754, 0.210, "CS2", 0.8),
    ]
