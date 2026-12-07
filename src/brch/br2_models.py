"""Literature-grounded real Br2 models (with sigma-hole sweep) and standard partner gases."""

from __future__ import annotations

from dataclasses import dataclass

from vdwp import physconst as pc
from vdwp.cage import (
    AR_LJ,
    CH4_TRAPPE,
    N2_SPHERICAL,
    RigidMolecule,
    build_rigid_molecule,
    make_co2_epm2,
    make_monatomic_lj,
)

# NIST Antoine parameters for liquid Br2 (224.5 - 331.4 K, P in bar):
# log10(P_bar) = 2.94529 - 638.258 / (T - 115.144)  -> P_sat(273.15 K) = 8051 Pa (0.0805 bar)
BR2_PSAT_273K_PA = 8051.0

# Singer et al. / Dureckova, Woo & Alavi, J. Chem. Phys. 144, 044501 (2016)
# Br-Br bond length = 2.283 AA, sigma_Br = 3.538 AA, eps_Br = 0.5111 kcal/mol = 2.13844 kJ/mol
BR2_SINGER_BOND_AA = 2.283
BR2_SINGER_SIGMA_AA = 3.538
BR2_SINGER_EPS_KJ = 0.5111 * 4.184  # 2.1384424 kJ/mol (257.2 K)


def make_br2_singer(
    q_ep: float = 0.0,
    d_ep_aa: float = 0.45,
    name: str | None = None,
) -> RigidMolecule:
    """Create Singer / Dureckova-Woo-Alavi (2016) Br2 with optional axial sigma-hole extra points.

    With ``d_ep_aa = 0.45 AA``, the molecular quadrupole moment along the bond axis is:
        Theta_zz = 2 * q_ep * ((1.1415 + 0.45)^2 - 1.1415^2) = 2.460 * q_ep [e*AA^2]
                 = 3.941e-39 * q_ep [C*m^2]
    Thus ``q_ep = 0.10 e`` gives ``Theta_zz = 3.94e-40 C*m^2`` (right in the CCSD(T) 3-5e-40 range).
    """
    half = 0.5 * BR2_SINGER_BOND_AA
    mol_name = name or (f"Br2_q{int(round(q_ep * 100)):02d}" if q_ep > 0 else "Br2_Singer_LJ")
    if q_ep == 0.0:
        return build_rigid_molecule(
            name=mol_name,
            sites=[
                ("Br1", (0.0, 0.0, +half), 79.904, BR2_SINGER_SIGMA_AA, BR2_SINGER_EPS_KJ, 0.0),
                ("Br2", (0.0, 0.0, -half), 79.904, BR2_SINGER_SIGMA_AA, BR2_SINGER_EPS_KJ, 0.0),
            ],
            symmetry_number=2,
        )
    z_ep = half + d_ep_aa
    return build_rigid_molecule(
        name=mol_name,
        sites=[
            ("Br1", (0.0, 0.0, +half), 79.904, BR2_SINGER_SIGMA_AA, BR2_SINGER_EPS_KJ, -q_ep),
            ("Br2", (0.0, 0.0, -half), 79.904, BR2_SINGER_SIGMA_AA, BR2_SINGER_EPS_KJ, -q_ep),
            ("EP1", (0.0, 0.0, +z_ep), 0.0, 0.0, 0.0, +q_ep),
            ("EP2", (0.0, 0.0, -z_ep), 0.0, 0.0, 0.0, +q_ep),
        ],
        symmetry_number=2,
    )


def make_ethane_trappe() -> RigidMolecule:
    """TraPPE-UA 2-site rigid ethane (Martin & Siepmann 1998): r_CC=1.54 AA, sig=3.75 AA, eps/k=98 K."""
    return build_rigid_molecule(
        name="C2H6_TraPPE",
        sites=[
            ("CH3a", (0.0, 0.0, +0.77), 15.035, 3.75, 98.0 * pc.NkB, 0.0),
            ("CH3b", (0.0, 0.0, -0.77), 15.035, 3.75, 98.0 * pc.NkB, 0.0),
        ],
        symmetry_number=2,
    )


XE_LJ = make_monatomic_lj("Xe_LJ", sigma_aa=4.047, eps_k=231.0, mass=131.293)
CO2_EPM2 = make_co2_epm2()
C2H6_TRAPPE = make_ethane_trappe()

STANDARD_PARTNERS: dict[str, RigidMolecule] = {
    "CH4": CH4_TRAPPE,
    "Xe": XE_LJ,
    "CO2": CO2_EPM2,
    "Ar": AR_LJ,
    "N2": N2_SPHERICAL,
    "C2H6": C2H6_TRAPPE,
}


@dataclass(frozen=True)
class GuestSpec:
    """Guest molecule paired with its 273.15 K saturation vapor pressure (if condensable)."""

    molecule: RigidMolecule
    p_sat_273k_pa: float | None = None
    notes: str = ""
