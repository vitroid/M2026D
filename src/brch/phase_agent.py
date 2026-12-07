"""MT2022 structure-selectivity and Phase Change Agent analyzer for real guest molecules."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from vdwp import chempot, crystals, physconst as pc, reference, vdWP
from vdwp.models import SI_PP72

STRUCTURES_MT2022: tuple[str, ...] = ("CS1", "CS2", "TS1", "HS1")


def water_reference_chemical_potential(temperature: float = 273.15, pressure_pa: float = 101325.0) -> float:
    """Reference chemical potential of stable ice/liquid water [kJ/mol] on the TIP4P/Ice mu_e scale.

    Uses ``mu_w^ref = mu_e["CS1"] - Delta_mu_w^{beta-water}(T, P)`` so that a hydrate
    structure ``S`` is thermodynamically stable against water/ice whenever
    ``mu_e[S] + Delta_mu_c[S] < mu_w^ref``.
    """
    dmu_beta_w = reference.delta_mu_beta_water(temperature, pressure_pa, SI_PP72, water_phase="auto")
    return float(crystals.mu_e["CS1"] - dmu_beta_w)


def best_hydrate_structure(
    delta_mu: dict[str, float],
    mu_e: dict[str, float] | None = None,
    structures: tuple[str, ...] = STRUCTURES_MT2022,
    mu_water_ref: float | None = None,
) -> tuple[str | None, float]:
    """Return ``(most_stable_structure, mu_w_min)`` (or ``None`` if unstable vs water/ice)."""
    mue = crystals.mu_e if mu_e is None else mu_e
    best_s: str | None = None
    best_mu = float("inf")
    for s in structures:
        val = float(mue[s] + delta_mu[s])
        if val < best_mu:
            best_mu = val
            best_s = s
    if mu_water_ref is not None and best_mu >= mu_water_ref:
        return None, best_mu
    return best_s, best_mu


def mt2022_plane_coords(delta_mu: dict[str, float]) -> tuple[float, float]:
    """Return MT2022 Figure 1/3 coordinates ``(X, Y) = (dmu_CS1 - dmu_HS1, dmu_CS2 - dmu_HS1)``."""
    hs1 = float(delta_mu["HS1"])
    return float(delta_mu["CS1"]) - hs1, float(delta_mu["CS2"]) - hs1


@dataclass(frozen=True)
class PureSelectivityResult:
    """Single-component hydrate structure selectivity summary for a real molecule."""

    guest_name: str
    temperature: float
    f_cages: dict[int, float]
    p_sat_pa: float | None
    p_diss_pa: float | None  # Minimum dissociation pressure (vs liquid water/ice) [Pa]
    phase_at_diss: str | None  # First hydrate phase formed on pressurizing
    phase_at_sat: str | None  # Stable hydrate phase at P = P_sat (or None if P_diss > P_sat)
    phases_below_sat: tuple[str, ...]  # Ordered unique hydrate phases visited for P <= P_sat
    phases_unbounded: tuple[str, ...]  # Ordered unique hydrate phases visited up to 1000 bar
    ts1_margin_at_sat_kj: float  # mu_w(TS1) - min(mu_w(CS1), mu_w(CS2)) at P_sat (<0 means TS1 wins!)
    xy_at_sat: tuple[float, float]  # MT2022 (X, Y) coordinates at P_sat (or 10 bar if gas)


def evaluate_pure_selectivity(
    guest_name: str,
    f_cages: dict[int, float],
    temperature: float = 273.15,
    p_sat_pa: float | None = None,
    p_max_unbounded_pa: float = 1e8,  # 1000 bar
) -> PureSelectivityResult:
    """Evaluate pure-component structure selectivity and TS-I stability margin."""
    mu_w_ref = water_reference_chemical_potential(temperature, 101325.0)
    pressures = np.geomspace(1.0, p_max_unbounded_pa, 800)  # 1 Pa .. 1000 bar

    p_diss: float | None = None
    phase_at_diss: str | None = None
    seq_below_sat: list[str] = []
    seq_unbounded: list[str] = []

    p_cap = p_sat_pa if p_sat_pa is not None else p_max_unbounded_pa

    for p in pressures:
        mu_g = float(chempot.ideal_gas_chemical_potential(temperature, float(p)))
        dmu = vdWP.calculate_chemical_potential_by_occupation(
            temperature, f_cages, mu_g, STRUCTURES_MT2022
        )
        st, _ = best_hydrate_structure(dmu, mu_water_ref=mu_w_ref)
        if st is not None:
            if p_diss is None:
                p_diss = float(p)
                phase_at_diss = st
            if not seq_unbounded or seq_unbounded[-1] != st:
                seq_unbounded.append(st)
            if p <= p_cap and (not seq_below_sat or seq_below_sat[-1] != st):
                seq_below_sat.append(st)

    # Evaluate exact diagnostic at P_eval = P_sat (or 10 bar for supercritical/high-Pvap gases)
    p_eval = p_sat_pa if p_sat_pa is not None else 1.0e6
    mu_eval = float(chempot.ideal_gas_chemical_potential(temperature, p_eval))
    dmu_eval = vdWP.calculate_chemical_potential_by_occupation(
        temperature, f_cages, mu_eval, STRUCTURES_MT2022
    )
    phase_at_sat, _ = best_hydrate_structure(dmu_eval, mu_water_ref=mu_w_ref)
    mu_ts1 = crystals.mu_e["TS1"] + float(dmu_eval["TS1"])
    mu_best_cubic = min(
        crystals.mu_e["CS1"] + float(dmu_eval["CS1"]),
        crystals.mu_e["CS2"] + float(dmu_eval["CS2"]),
    )
    ts1_margin = float(mu_ts1 - mu_best_cubic)
    xy = mt2022_plane_coords(dmu_eval)

    return PureSelectivityResult(
        guest_name=guest_name,
        temperature=temperature,
        f_cages=dict(f_cages),
        p_sat_pa=p_sat_pa,
        p_diss_pa=p_diss,
        phase_at_diss=phase_at_diss,
        phase_at_sat=phase_at_sat,
        phases_below_sat=tuple(seq_below_sat),
        phases_unbounded=tuple(seq_unbounded),
        ts1_margin_at_sat_kj=ts1_margin,
        xy_at_sat=xy,
    )


@dataclass(frozen=True)
class BinaryTransitionResult:
    """Mixed-hydrate structural phase transition sequence across composition."""

    partner_name: str
    agent_name: str
    temperature: float
    pressure_pa: float
    agent_p_sat_pa: float | None
    phase_sequence: tuple[str, ...]  # Ordered consecutive unique phases (including None if water)
    hydrate_phases_visited: tuple[str, ...]  # Distinct hydrate phases visited
    n_transitions: int  # Number of hydrate-to-hydrate structural transitions
    ts1_visited: bool
    min_y_for_first_transition: float | None
    min_y_for_ts1: float | None
    transition_points: tuple[tuple[float, str, str], ...]  # (y_agent, from_phase, to_phase)


def evaluate_binary_transitions(
    partner_name: str,
    f_partner: dict[int, float],
    agent_name: str,
    f_agent: dict[int, float],
    temperature: float = 273.15,
    pressure_pa: float = 50.0 * pc.ATM_TO_PA,
    agent_p_sat_pa: float | None = None,
    n_grid: int = 400,
    include_water_check: bool = True,
) -> BinaryTransitionResult:
    """Scan binary mixture composition ``y_agent`` from 0 to 1 (log + linear grid).

    If ``agent_p_sat_pa`` is given, the agent's gas-phase partial pressure is capped at
    ``p_agent = min(y_agent * pressure_pa, agent_p_sat_pa)`` (liquid-phase separation limit
    in ideal-gas / Raoult approximation, where y_max_vapor = min(1, P_sat / P)).
    """
    mu_w_ref = water_reference_chemical_potential(temperature, pressure_pa) if include_water_check else None

    # Dense log-to-linear grid from 0 to 1 (catches trace 1e-5 promoter transitions too!)
    y_max = 1.0 if agent_p_sat_pa is None else min(1.0, agent_p_sat_pa / pressure_pa)
    y_log = np.geomspace(1e-6, max(y_max, 2e-6), n_grid // 2)
    y_lin = np.linspace(0.0, y_max, n_grid // 2)
    y_grid = np.unique(np.concatenate([[0.0], y_log[y_log <= y_max], y_lin]))

    raw_phases: list[str | None] = []
    for y in y_grid:
        p1 = float((1.0 - y) * pressure_pa)
        p2 = float(y * pressure_pa)
        if agent_p_sat_pa is not None:
            p2 = min(p2, agent_p_sat_pa)

        if p2 <= 0.0:
            mu1 = float(chempot.ideal_gas_chemical_potential(temperature, p1))
            dmu = vdWP.calculate_chemical_potential_by_occupation(
                temperature, f_partner, mu1, STRUCTURES_MT2022
            )
        elif p1 <= 0.0:
            mu2 = float(chempot.ideal_gas_chemical_potential(temperature, p2))
            dmu = vdWP.calculate_chemical_potential_by_occupation(
                temperature, f_agent, mu2, STRUCTURES_MT2022
            )
        else:
            mu1 = float(chempot.ideal_gas_chemical_potential(temperature, p1))
            mu2 = float(chempot.ideal_gas_chemical_potential(temperature, p2))
            dmu = vdWP.calculate_chemical_potential_by_occupation(
                temperature, (f_partner, f_agent), (mu1, mu2), STRUCTURES_MT2022
            )

        st, _ = best_hydrate_structure(dmu, mu_water_ref=mu_w_ref)
        raw_phases.append(st)

    # Compress consecutive phases and record transitions
    seq: list[str] = []
    transitions: list[tuple[float, str, str]] = []
    prev: str | None = None
    for y, st in zip(y_grid, raw_phases):
        label = "Water" if st is None else st
        if not seq or seq[-1] != label:
            if seq:
                transitions.append((float(y), seq[-1], label))
            seq.append(label)
        prev = st

    hyd_transitions = [t for t in transitions if t[1] != "Water" and t[2] != "Water"]
    hyd_visited = tuple(dict.fromkeys(s for s in seq if s != "Water"))
    min_y_first = hyd_transitions[0][0] if hyd_transitions else None
    min_y_ts1 = next((float(y) for y, st in zip(y_grid, raw_phases) if st == "TS1"), None)

    return BinaryTransitionResult(
        partner_name=partner_name,
        agent_name=agent_name,
        temperature=temperature,
        pressure_pa=pressure_pa,
        agent_p_sat_pa=agent_p_sat_pa,
        phase_sequence=tuple(seq),
        hydrate_phases_visited=hyd_visited,
        n_transitions=len(hyd_transitions),
        ts1_visited="TS1" in hyd_visited,
        min_y_for_first_transition=min_y_first,
        min_y_for_ts1=min_y_ts1,
        transition_points=tuple(transitions),
    )
