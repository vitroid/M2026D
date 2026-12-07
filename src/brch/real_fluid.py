"""Real-fluid Peng--Robinson EOS + binary VLE + pressure-dependent empty-hydrate solver."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vdwp import chempot, crystals, eos, physconst as pc, reference, vdWP
from vdwp.models import GuestParams, SI_PP72

from brch.phase_agent import STRUCTURES_MT2022, best_hydrate_structure

# Reference pressure of TIP4P/Ice empty-hydrate data in vdwp.crystals
P0_TIP4PICE_PA = 5.0e6  # 5.0 MPa

# Exact TIP4P/Ice empty-hydrate molar volumes [cm^3/mol] from vdwp.crystals.tip4pice_data
VM_EMPTY_CM3: dict[str, float] = {
    s: float(raw.split()[2]) for s, raw in crystals.tip4pice_data.items()
}


def mu_empty_at_pressure(pressure_pa: float) -> dict[str, float]:
    """Empty-hydrate chemical potentials ``mu_e^S(P) = mu_e^S(P0) + V_m^S * (P - P0)`` [kJ/mol]."""
    dp_pa = pressure_pa - P0_TIP4PICE_PA
    # 1 cm^3/mol * 1 Pa = 1e-6 J/mol = 1e-9 kJ/mol
    return {
        s: float(crystals.mu_e[s] + VM_EMPTY_CM3[s] * dp_pa * 1e-9)
        for s in STRUCTURES_MT2022
    }


def mu_water_ref_at_pressure(temperature: float, pressure_pa: float) -> float:
    """Stable water/ice reference chemical potential on the TIP4P/Ice scale at (T, P)."""
    mu_e_p = mu_empty_at_pressure(pressure_pa)
    dmu_beta_w = reference.delta_mu_beta_water(temperature, pressure_pa, SI_PP72, water_phase="auto")
    return float(mu_e_p["CS1"] - dmu_beta_w)


# NIST / REFPROP critical constants (Tc [K], Pc [Pa], omega [-]) packaged as vdwp.GuestParams
# (a, sigma, eps_k fields are dummy placeholders because cage integrals come from vdwp.cage)
def _eos_guest(name: str, Tc: float, Pc_MPa: float, omega: float) -> GuestParams:
    return GuestParams(
        name=name, a=0.0, sigma=3.5, eps_k=150.0, Tc=Tc, Pc=Pc_MPa * 1e6, omega=omega
    )


EOS_GUESTS: dict[str, GuestParams] = {
    # Partner gases
    "CH4": _eos_guest("CH4", 190.56, 4.599, 0.0115),
    "CO2": _eos_guest("CO2", 304.13, 7.377, 0.2239),
    "C2H6": _eos_guest("C2H6", 305.32, 4.872, 0.0995),
    "Xe": _eos_guest("Xe", 289.73, 5.842, 0.0036),
    "Ar": _eos_guest("Ar", 150.69, 4.863, 0.0000),
    "N2": _eos_guest("N2", 126.19, 3.396, 0.0372),
    # Top halocarbon candidates + Br2
    "CH2Cl2": _eos_guest("CH2Cl2", 510.0, 6.08, 0.219),
    "C2H5Cl": _eos_guest("C2H5Cl", 460.4, 5.27, 0.274),
    "CH3I": _eos_guest("CH3I", 528.0, 7.37, 0.315),
    "CH2FCF3": _eos_guest("CH2FCF3", 374.21, 4.059, 0.3268),
    "CF3Cl": _eos_guest("CF3Cl", 302.0, 3.87, 0.174),
    "CH3CF3": _eos_guest("CH3CF3", 345.86, 3.761, 0.2615),
    "CH3Br": _eos_guest("CH3Br", 467.0, 8.61, 0.192),
    "CH3Cl": _eos_guest("CH3Cl", 416.25, 6.68, 0.153),
    "CHF2Cl": _eos_guest("CHF2Cl", 369.30, 4.99, 0.221),
    "CF3Br": _eos_guest("CF3Br", 340.15, 3.97, 0.171),
    "Br2": _eos_guest("Br2", 588.0, 10.34, 0.119),
}


def dmu_ts1_wyckoff(
    temperature: float,
    guests_f: tuple[dict[str, float], ...],
    guests_mu: tuple[float, ...],
) -> float:
    """Exact vdWP ``Delta mu`` for TS-I splitting its 16 fourteen-hedra into 8i (8) + 8j (8).

    Each dict in ``guests_f`` must contain keys ``"12"``, ``"14i"``, ``"14j"``, ``"15"``.
    """
    rt = pc.NkB * temperature
    beta = 1.0 / rt
    counts = (("12", 10.0), ("14i", 8.0), ("14j", 8.0), ("15", 4.0))
    total = 0.0
    for key, cnt in counts:
        # log(1 + sum_k exp(beta * (mu_k - f_k))) stably via logaddexp
        exps = [beta * (mu - f[key]) for f, mu in zip(guests_f, guests_mu, strict=True)]
        m = max(0.0, *exps)
        val = m + float(np.log(np.exp(-m) + sum(np.exp(e - m) for e in exps)))
        total += cnt * val
    return float(-rt * total / 172.0)


@dataclass(frozen=True)
class PureRealFluidScan:
    """Pure-component real-fluid (PR-EOS + V_m*P) phase sequence vs hydrostatic pressure."""

    guest_name: str
    temperature: float
    delta_f_shift_kj: float
    p_diss_bar: float | None
    phase_at_diss: str | None
    phases_up_to_500mpa: tuple[str, ...]
    ts1_pressure_window_bar: tuple[float, float] | None
    mu_at_1bar: float
    mu_at_100bar: float
    mu_at_1000bar: float
    mu_at_5000bar: float


def scan_pure_real_fluid(
    guest_name: str,
    f_cages: dict[int, float],
    temperature: float = 273.15,
    delta_f_shift_kj: float = 0.0,
    p_max_bar: float = 5000.0,
    n_pts: int = 300,
    f_by_structure: dict[str, dict[int, float]] | None = None,
    ts1_wyckoff_f: dict[str, float] | None = None,
) -> PureRealFluidScan:
    """Scan pure guest from 0.01 bar to ``p_max_bar`` with PR-EOS fugacity and V_m*P."""
    g_eos = EOS_GUESTS[guest_name]
    f_shifted = {k: v + delta_f_shift_kj for k, v in f_cages.items()}
    f_struct_shifted = (
        {s: {k: v + delta_f_shift_kj for k, v in fm.items()} for s, fm in f_by_structure.items()}
        if f_by_structure is not None
        else None
    )
    ts1_w_shifted = (
        {k: v + delta_f_shift_kj for k, v in ts1_wyckoff_f.items()}
        if ts1_wyckoff_f is not None
        else None
    )

    p_grid_bar = np.geomspace(0.01, p_max_bar, n_pts)
    seq: list[str] = []
    ts1_ps: list[float] = []
    p_diss: float | None = None
    phase_at_diss: str | None = None

    def _mu_pr(p_bar: float) -> float:
        fug, _, _ = eos.pr_eos_pure(temperature, p_bar * 1e5, g_eos)
        return float(chempot.ideal_gas_chemical_potential(temperature, fug))

    for p_bar in p_grid_bar:
        p_pa = float(p_bar * 1e5)
        mu_g = _mu_pr(float(p_bar))
        mu_e_p = mu_empty_at_pressure(p_pa)
        mu_w_ref = mu_water_ref_at_pressure(temperature, p_pa)

        if f_struct_shifted is None:
            dmu = {
                s: float(v)
                for s, v in vdWP.calculate_chemical_potential_by_occupation(
                    temperature, f_shifted, mu_g, STRUCTURES_MT2022
                ).items()
            }
        else:
            dmu = {
                s: float(
                    vdWP.calculate_chemical_potential_by_occupation(
                        temperature, f_struct_shifted[s], mu_g, (s,)
                    )[s]
                )
                for s in STRUCTURES_MT2022
            }
        if ts1_w_shifted is not None:
            dmu["TS1"] = dmu_ts1_wyckoff(temperature, (ts1_w_shifted,), (mu_g,))

        st, _ = best_hydrate_structure(dmu, mu_e=mu_e_p, mu_water_ref=mu_w_ref)
        if st is not None:
            if p_diss is None:
                p_diss = float(p_bar)
                phase_at_diss = st
            if not seq or seq[-1] != st:
                seq.append(st)
            if st == "TS1":
                ts1_ps.append(float(p_bar))

    return PureRealFluidScan(
        guest_name=guest_name,
        temperature=temperature,
        delta_f_shift_kj=delta_f_shift_kj,
        p_diss_bar=p_diss,
        phase_at_diss=phase_at_diss,
        phases_up_to_500mpa=tuple(seq),
        ts1_pressure_window_bar=(min(ts1_ps), max(ts1_ps)) if ts1_ps else None,
        mu_at_1bar=_mu_pr(1.0),
        mu_at_100bar=_mu_pr(100.0),
        mu_at_1000bar=_mu_pr(1000.0),
        mu_at_5000bar=_mu_pr(5000.0),
    )


@dataclass(frozen=True)
class BinaryRealFluidScan:
    """Binary mixture phase sequence along the exact PR-EOS + VLE fluid locus C_F(T, P)."""

    partner_name: str
    agent_name: str
    temperature: float
    pressure_bar: float
    has_vle: bool
    vle_y2_range: tuple[float, float] | None
    phase_sequence: tuple[str, ...]
    n_hydrate_transitions: int
    ts1_visited: bool
    transitions: tuple[tuple[float, str, str], ...]  # (y2, from_phase, to_phase)


def scan_binary_real_fluid(
    partner_name: str,
    f_partner: dict[int, float],
    agent_name: str,
    f_agent: dict[int, float],
    temperature: float = 273.15,
    pressure_bar: float = 100.0,
    delta_f_agent_kj: float = 0.0,
    delta_f_partner_kj: float = 0.0,
    kij: float = 0.0,
    n_pts: int = 240,
    f_agent_by_structure: dict[str, dict[int, float]] | None = None,
    ts1_wyckoff_partner: dict[str, float] | None = None,
    ts1_wyckoff_agent: dict[str, float] | None = None,
) -> BinaryRealFluidScan:
    """Scan binary mixture along the equilibrium PR-EOS + VLE locus ``C_F(T, P)``."""
    p_pa = pressure_bar * 1e5
    g1 = EOS_GUESTS[partner_name]
    g2 = EOS_GUESTS[agent_name]
    kmat = np.array([[0.0, kij], [kij, 0.0]], dtype=np.float64)
    curve = eos.compute_binary_fluid_curve(
        temperature, p_pa, (g1, g2), use_eos=True, kij=kmat, n_pts=n_pts
    )
    pinch = curve.vle_pinch
    vle_range = (pinch.y2_vapor, pinch.y2_liquid) if pinch is not None else None

    f1_s = {k: v + delta_f_partner_kj for k, v in f_partner.items()}
    f2_s = {k: v + delta_f_agent_kj for k, v in f_agent.items()}
    f2_struct = (
        {s: {k: v + delta_f_agent_kj for k, v in fm.items()} for s, fm in f_agent_by_structure.items()}
        if f_agent_by_structure is not None
        else None
    )
    w1_s = (
        {k: v + delta_f_partner_kj for k, v in ts1_wyckoff_partner.items()}
        if ts1_wyckoff_partner is not None
        else None
    )
    w2_s = (
        {k: v + delta_f_agent_kj for k, v in ts1_wyckoff_agent.items()}
        if ts1_wyckoff_agent is not None
        else None
    )

    mu_e_p = mu_empty_at_pressure(p_pa)
    mu_w_ref = mu_water_ref_at_pressure(temperature, p_pa)

    # Walk along the monotone equilibrium hull (skipping unstable VLE loop automatically!)
    order = np.argsort(curve.y2)
    seq: list[str] = []
    transitions: list[tuple[float, str, str]] = []

    for idx in order:
        y2 = float(curve.y2[idx])
        f1_pa = float(curve.f1[idx])
        f2_pa = float(curve.f2[idx])

        def _dmu_for(f2_map: dict[int, float], structs: tuple[str, ...]) -> dict[str, float]:
            if f2_pa <= 0.0:
                mu1 = float(chempot.ideal_gas_chemical_potential(temperature, f1_pa))
                return {
                    s: float(v)
                    for s, v in vdWP.calculate_chemical_potential_by_occupation(
                        temperature, f1_s, mu1, structs
                    ).items()
                }
            if f1_pa <= 0.0:
                mu2 = float(chempot.ideal_gas_chemical_potential(temperature, f2_pa))
                return {
                    s: float(v)
                    for s, v in vdWP.calculate_chemical_potential_by_occupation(
                        temperature, f2_map, mu2, structs
                    ).items()
                }
            mu1 = float(chempot.ideal_gas_chemical_potential(temperature, f1_pa))
            mu2 = float(chempot.ideal_gas_chemical_potential(temperature, f2_pa))
            return {
                s: float(v)
                for s, v in vdWP.calculate_chemical_potential_by_occupation(
                    temperature, (f1_s, f2_map), (mu1, mu2), structs
                ).items()
            }

        if f2_struct is None:
            dmu = _dmu_for(f2_s, STRUCTURES_MT2022)
        else:
            dmu = {s: _dmu_for(f2_struct[s], (s,))[s] for s in STRUCTURES_MT2022}

        if w1_s is not None and w2_s is not None:
            if f2_pa <= 0.0:
                mu1 = float(chempot.ideal_gas_chemical_potential(temperature, f1_pa))
                dmu["TS1"] = dmu_ts1_wyckoff(temperature, (w1_s,), (mu1,))
            elif f1_pa <= 0.0:
                mu2 = float(chempot.ideal_gas_chemical_potential(temperature, f2_pa))
                dmu["TS1"] = dmu_ts1_wyckoff(temperature, (w2_s,), (mu2,))
            else:
                mu1 = float(chempot.ideal_gas_chemical_potential(temperature, f1_pa))
                mu2 = float(chempot.ideal_gas_chemical_potential(temperature, f2_pa))
                dmu["TS1"] = dmu_ts1_wyckoff(temperature, (w1_s, w2_s), (mu1, mu2))

        st, _ = best_hydrate_structure(dmu, mu_e=mu_e_p, mu_water_ref=mu_w_ref)
        label = "Water" if st is None else st
        if not seq or seq[-1] != label:
            if seq:
                transitions.append((y2, seq[-1], label))
            seq.append(label)

    hyd_trans = [t for t in transitions if t[1] != "Water" and t[2] != "Water"]
    return BinaryRealFluidScan(
        partner_name=partner_name,
        agent_name=agent_name,
        temperature=temperature,
        pressure_bar=pressure_bar,
        has_vle=curve.has_vle,
        vle_y2_range=vle_range,
        phase_sequence=tuple(seq),
        n_hydrate_transitions=len(hyd_trans),
        ts1_visited="TS1" in seq,
        transitions=tuple(transitions),
    )
