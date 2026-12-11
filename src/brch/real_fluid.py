"""Real-fluid Peng--Robinson EOS + binary VLE + pressure-dependent empty-hydrate solver."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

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


def pr_eos_psat(temperature: float, guest: GuestParams) -> float | None:
    """Pure-component Peng--Robinson saturation vapor pressure [Pa], or ``None`` if ``T >= Tc``."""
    if temperature >= guest.Tc:
        return None
    kappa = 0.37464 + 1.54226 * guest.omega - 0.26992 * guest.omega**2
    alpha = (1.0 + kappa * (1.0 - float(np.sqrt(temperature / guest.Tc)))) ** 2
    a = 0.45724 * (pc.R_J * guest.Tc) ** 2 / guest.Pc * alpha
    b = 0.07780 * pc.R_J * guest.Tc / guest.Pc
    sqrt2 = float(np.sqrt(2.0))

    def _ln_phi_diff(p_pa: float) -> float | None:
        A = a * p_pa / (pc.R_J * temperature) ** 2
        B = b * p_pa / (pc.R_J * temperature)
        roots = np.roots(
            [1.0, -(1.0 - B), A - 3.0 * B**2 - 2.0 * B, -(A * B - B**2 - B**3)]
        )
        real_roots = sorted(
            [float(r.real) for r in roots if abs(r.imag) < 1e-9 and r.real > B]
        )
        if len(real_roots) < 2:
            return None
        z_l, z_v = real_roots[0], real_roots[-1]

        def _ln_phi(z: float) -> float:
            return (
                (z - 1.0)
                - float(np.log(z - B))
                - (A / (2.0 * sqrt2 * B))
                * float(np.log((z + (1.0 + sqrt2) * B) / (z + (1.0 - sqrt2) * B)))
            )

        return _ln_phi(z_l) - _ln_phi(z_v)

    # Initial Wilson guess followed by safeguarded successive substitution + Brent refinement
    p = float(guest.Pc * 10.0 ** ((7.0 / 3.0) * (1.0 + guest.omega) * (1.0 - guest.Tc / temperature)))
    p = min(max(p, 1.0), 0.999 * guest.Pc)
    for _ in range(120):
        diff = _ln_phi_diff(p)
        if diff is None:
            break
        if abs(diff) < 1e-11:
            return p
        p_next = p * float(np.exp(np.clip(diff, -2.0, 2.0)))
        if p_next <= 0.0 or p_next >= guest.Pc:
            break
        p = p_next

    # Bracket fallback in log(P)
    ps = np.geomspace(max(1.0, 1e-6 * guest.Pc), 0.9999 * guest.Pc, 400)
    prev_p: float | None = None
    prev_d: float | None = None
    for pcand in ps:
        d = _ln_phi_diff(float(pcand))
        if d is None:
            continue
        if prev_d is not None and prev_p is not None and prev_d * d <= 0.0:
            return float(brentq(lambda x: _ln_phi_diff(x) or 0.0, prev_p, float(pcand), xtol=1e-6))
        prev_p, prev_d = float(pcand), d
    return None


def _lower_convex_hull_indices(xs: np.ndarray, ys: np.ndarray) -> list[int]:
    """Andrew's monotone chain for the lower convex hull of x-sorted points."""
    hull: list[int] = []
    for i in range(len(xs)):
        while len(hull) >= 2:
            i1, i2 = hull[-2], hull[-1]
            cross = (xs[i2] - xs[i1]) * (ys[i] - ys[i1]) - (ys[i2] - ys[i1]) * (
                xs[i] - xs[i1]
            )
            if cross <= 0.0:
                hull.pop()
            else:
                break
        hull.append(i)
    return hull


def compute_binary_fluid_curve_accurate(
    temperature: float,
    pressure_pa: float,
    guests: tuple[GuestParams, GuestParams],
    *,
    use_eos: bool = True,
    kij: np.ndarray | None = None,
    n_pts: int = 240,
    refine: bool = True,
) -> tuple[eos.FluidCurve, tuple[float, float] | None]:
    """Compute the equilibrium binary fluid curve with accurate narrow-VLE detection.

    Unlike ``vdwp.eos.FluidCurve.vle_pinch``, which discards VLE intervals narrower than
    ``dy = 0.02`` and requires ``len(hull) < len(grid) - 2``, this solver detects any
    genuine non-convexity in the molar Gibbs energy ``y_1 ln f_1 + y_2 ln f_2`` down to
    narrow near-saturation or near-azeotropic lenses, and optionally refines both hull
    endpoints locally.
    """
    if len(guests) != 2:
        raise ValueError(f"Expected 2 guests, got {len(guests)}.")

    def _eval_grid(y2_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
        f1 = np.zeros_like(y2_grid)
        f2 = np.zeros_like(y2_grid)
        g_m = np.zeros_like(y2_grid)
        for i, y2 in enumerate(y2_grid):
            y1 = 1.0 - y2
            if use_eos:
                f_vec, _, _ = eos.pr_eos_mixture(temperature, pressure_pa, [y1, y2], guests, kij=kij)
            else:
                f_vec = np.array([y1 * pressure_pa, y2 * pressure_pa], dtype=np.float64)
            f1[i], f2[i] = f_vec[0], f_vec[1]
            g_val = 0.0
            if y1 > 0.0:
                g_val += y1 * float(np.log(f1[i]))
            if y2 > 0.0:
                g_val += y2 * float(np.log(f2[i]))
            g_m[i] = g_val
        hull_idx = _lower_convex_hull_indices(y2_grid, g_m)
        return f1, f2, g_m, hull_idx

    def _find_vle_gap(
        y2_grid: np.ndarray, g_m: np.ndarray, hull_idx: list[int]
    ) -> tuple[int, int] | None:
        best_gap: tuple[int, int] | None = None
        best_width = 0.0
        for j in range(len(hull_idx) - 1):
            i_l, i_r = hull_idx[j], hull_idx[j + 1]
            if i_r - i_l <= 1:
                continue
            width = float(y2_grid[i_r] - y2_grid[i_l])
            if width < 1e-4:
                continue
            # Check genuine non-convexity above numerical noise
            y_l, y_r = float(y2_grid[i_l]), float(y2_grid[i_r])
            g_l, g_r = float(g_m[i_l]), float(g_m[i_r])
            xs_in = y2_grid[i_l + 1 : i_r]
            gs_in = g_m[i_l + 1 : i_r]
            g_chord = g_l + (g_r - g_l) * (xs_in - y_l) / (y_r - y_l)
            max_excess = float(np.max(gs_in - g_chord))
            if max_excess > 1e-7 and width > best_width:
                best_width = width
                best_gap = (i_l, i_r)
        return best_gap

    y2_grid = np.unique(
        np.concatenate([
            np.array([0.0]),
            np.geomspace(1e-5, 0.05, 35),
            np.linspace(0.0, 1.0, n_pts),
            1.0 - np.geomspace(1e-5, 0.05, 35),
            np.array([1.0]),
        ])
    )
    f1, f2, g_m, hull_idx = _eval_grid(y2_grid)
    gap = _find_vle_gap(y2_grid, g_m, hull_idx)

    # Local one-pass refinement around detected VLE endpoints (or near pure saturation)
    if refine and use_eos and gap is not None:
        i_l, i_r = gap
        lo_a = float(y2_grid[max(0, i_l - 2)])
        lo_b = float(y2_grid[min(len(y2_grid) - 1, i_l + 2)])
        hi_a = float(y2_grid[max(0, i_r - 2)])
        hi_b = float(y2_grid[min(len(y2_grid) - 1, i_r + 2)])
        extra = np.concatenate([
            np.linspace(lo_a, lo_b, 25),
            np.linspace(hi_a, hi_b, 25),
        ])
        y2_grid = np.unique(np.concatenate([y2_grid, extra]))
        f1, f2, g_m, hull_idx = _eval_grid(y2_grid)
        gap = _find_vle_gap(y2_grid, g_m, hull_idx)

    vle_range: tuple[float, float] | None = None
    if gap is not None:
        i_l, i_r = gap
        vle_range = (float(y2_grid[i_l]), float(y2_grid[i_r]))

    y2_s = y2_grid[hull_idx]
    f1_s = f1[hull_idx]
    f2_s = f2[hull_idx]
    theta = np.arctan2(f2_s, f1_s)
    radius = np.hypot(f1_s, f2_s)
    order = np.argsort(theta)

    curve = eos.FluidCurve(
        y2=np.asarray(y2_s[order], dtype=np.float64),
        f1=np.asarray(f1_s[order], dtype=np.float64),
        f2=np.asarray(f2_s[order], dtype=np.float64),
        theta=np.asarray(theta[order], dtype=np.float64),
        radius=np.asarray(radius[order], dtype=np.float64),
        has_vle=(vle_range is not None),
    )
    return curve, vle_range


def compute_binary_vle_dome(
    temperature: float,
    guests: tuple[GuestParams, GuestParams],
    *,
    p_min_bar: float = 10.0,
    p_max_bar: float = 1500.0,
    kij: np.ndarray | None = None,
    n_p: int = 80,
) -> tuple[list[float], list[float], list[float]]:
    """Compute a smooth, saturation-endpoint-accurate VLE dome ``(p_bar, y2_lo, y2_hi)``."""
    ps1_pa = pr_eos_psat(temperature, guests[0])
    ps2_pa = pr_eos_psat(temperature, guests[1])
    ps1_bar = ps1_pa / 1e5 if ps1_pa is not None else None
    ps2_bar = ps2_pa / 1e5 if ps2_pa is not None else None

    sat_vals = [p for p in (ps1_bar, ps2_bar) if p is not None]
    if not sat_vals:
        return [], [], []

    p_lo = max(p_min_bar, min(sat_vals) * 0.98)
    # Allow slightly above max(Psat) in case of positive azeotrope or critical loop
    p_hi = min(p_max_bar, max(sat_vals) * 1.15)
    if p_lo >= p_hi:
        return [], [], []

    # Dense pressure grid clustered near both pure saturation pressures
    p_list = list(np.linspace(p_lo, p_hi, n_p))
    for ps in sat_vals:
        if p_min_bar <= ps <= p_max_bar:
            eps = max(0.02, 0.002 * ps)
            p_list.extend([ps - eps, ps - 0.25 * eps, ps + 0.25 * eps])
    p_grid = np.unique(np.clip(np.array(p_list, dtype=np.float64), p_min_bar, p_max_bar))

    vle_ps: list[float] = []
    vle_lo: list[float] = []
    vle_hi: list[float] = []
    for p_bar in p_grid:
        _, vle = compute_binary_fluid_curve_accurate(
            temperature, float(p_bar) * 1e5, guests, use_eos=True, kij=kij, n_pts=300, refine=True
        )
        if vle is not None:
            vle_ps.append(float(p_bar))
            vle_lo.append(float(vle[0]))
            vle_hi.append(float(vle[1]))

    # Anchor exact pure-component saturation endpoints (y2 = 0 for guest 1, y2 = 1 for guest 2)
    if vle_ps:
        if ps1_bar is not None and p_min_bar <= ps1_bar <= p_max_bar:
            if ps1_bar > vle_ps[-1] - 0.5 and vle_lo[-1] < 0.15:
                vle_ps.append(ps1_bar)
                vle_lo.append(0.0)
                vle_hi.append(0.0)
            elif ps1_bar < vle_ps[0] + 0.5 and vle_lo[0] < 0.15:
                vle_ps.insert(0, ps1_bar)
                vle_lo.insert(0, 0.0)
                vle_hi.insert(0, 0.0)
        if ps2_bar is not None and p_min_bar <= ps2_bar <= p_max_bar:
            if ps2_bar < vle_ps[0] + 0.5 and vle_hi[0] > 0.85:
                vle_ps.insert(0, ps2_bar)
                vle_lo.insert(0, 1.0)
                vle_hi.insert(0, 1.0)
            elif ps2_bar > vle_ps[-1] - 0.5 and vle_hi[-1] > 0.85:
                vle_ps.append(ps2_bar)
                vle_lo.append(1.0)
                vle_hi.append(1.0)

        order = np.argsort(vle_ps)
        vle_ps = [vle_ps[i] for i in order]
        vle_lo = [vle_lo[i] for i in order]
        vle_hi = [vle_hi[i] for i in order]

    return vle_ps, vle_lo, vle_hi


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
    curve, vle_range = compute_binary_fluid_curve_accurate(
        temperature, p_pa, (g1, g2), use_eos=True, kij=kmat, n_pts=n_pts
    )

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
