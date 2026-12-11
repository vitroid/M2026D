"""Publication-grade fully Wyckoff-resolved real-fluid P-y phase diagrams & delta_f sensitivity.

Uses ALL 9 exact crystallographic cage types across CS-I, CS-II, and TS-I:
  - CS1 (46 H2O):  2 x CS1-12,  6 x CS1-14
  - CS2 (136 H2O): 16 x CS2-12, 8 x CS2-16
  - TS1 (172 H2O): 8 x TS1-12a, 2 x TS1-12b, 8 x TS1-14(8i), 8 x TS1-14(8j), 4 x TS1-15
  - HS1 (80 H2O):  6 x CS1-12,  4 x CS1-14,  4 x TS1-15  (checked as competing structure)

Includes exact Peng--Robinson EOS + binary VLE convex hull + V_m^S * Delta P,
with experimental 273.15 K pure-component dissociation pressure anchoring.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
from scipy.optimize import brentq

from vdwp import chempot, eos, physconst as pc

from brch.low_tc_library import build_low_tc_library
from brch.phase_agent import best_hydrate_structure
from brch.real_fluid import (
    EOS_GUESTS,
    compute_binary_fluid_curve_accurate,
    compute_binary_vle_dome,
    mu_empty_at_pressure,
    mu_water_ref_at_pressure,
)

ROOT = Path(__file__).resolve().parents[1]
LOW_TC_JSON = ROOT / "results" / "low_tc_screening.json"
BR2_JSON = ROOT / "results" / "br2_study.json"
WYCK14_JSON = ROOT / "results" / "ts1_wyckoff_14hedra.json"
SPEC12_JSON = ROOT / "results" / "structure_specific_12hedra.json"
TEMP_DEP_JSON = ROOT / "results" / "temperature_dependence.json"
OUT_PY_PNG = ROOT / "results" / "flagship_py_phase_diagrams.png"
OUT_PY_ANCHORED_PNG = ROOT / "results" / "flagship_py_fully_anchored.png"
OUT_SENS_PNG = ROOT / "results" / "flagship_delta_f_sensitivity.png"
OUT_JSON = ROOT / "results" / "flagship_full_wyckoff_summary.json"

# Literature experimental pure-component dissociation pressures at 273.15 K [bar]
EXP_PDISS_273K_BAR: dict[str, float] = {
    "CO2": 12.56,     # Sloan & Koh (2008): 1.256 MPa (sI)
    "C2H6": 5.20,     # Sloan & Koh (2008): 0.520 MPa (sI)
    "CH4": 25.60,     # Sloan & Koh (2008): 2.56 MPa (sI)
    "CH3CF3": 0.841,  # Hashimoto et al. (2010, J. Chem. Eng. Data): Q2=(283.33 K, 0.838 MPa) -> 0.0841 MPa at 273.15 K (sII)
    "CF3Cl": 3.50,    # Kubota et al. (1984): R-13 (sII)
    "cC3H6": 0.65,    # Majid, Garg & Davidson (1969): Cyclopropane (sII at dissociation)
}


def _dmu_struct(
    temperature: float,
    nw: float,
    cage_counts: tuple[tuple[str, float], ...],
    guests_f: tuple[dict[str, float], ...],
    guests_mu: tuple[float, ...],
) -> float:
    rt = pc.NkB * temperature
    beta = 1.0 / rt
    total = 0.0
    for key, cnt in cage_counts:
        exps = [beta * (mu - f[key]) for f, mu in zip(guests_f, guests_mu, strict=True)]
        m = max(0.0, *exps)
        val = m + math.log(math.exp(-m) + sum(math.exp(e - m) for e in exps))
        total += cnt * val
    return float(-rt * total / nw)


FULL_CAGES = {
    "CS1": (46.0, (("CS1_12", 2.0), ("CS1_14", 6.0))),
    "CS2": (136.0, (("CS2_12", 16.0), ("CS2_16", 8.0))),
    "TS1": (
        172.0,
        (("TS1_12a", 8.0), ("TS1_12b", 2.0), ("TS1_14i", 8.0), ("TS1_14j", 8.0), ("TS1_15", 4.0)),
    ),
    "HS1": (80.0, (("CS1_12", 6.0), ("CS1_14", 4.0), ("TS1_15", 4.0))),
}

PHASE_CODES = {"Water": 0, "CS1": 1, "CS2": 2, "TS1": 3, "HS1": 4}
PHASE_COLORS = ["#e8edf2", "#4e79a7", "#f28e2b", "#e15759", "#76b7b2"]


def build_full_f_table() -> dict[str, dict[str, float]]:
    low_tc = json.loads(LOW_TC_JSON.read_text())
    br2 = json.loads(BR2_JSON.read_text())
    wyck14 = json.loads(WYCK14_JSON.read_text())
    spec12 = json.loads(SPEC12_JSON.read_text())

    table: dict[str, dict[str, float]] = {}
    # Partners
    for p, fdict in br2["partners"]["f_cages"].items():
        if p not in spec12 or p not in wyck14:
            continue
        s12 = spec12[p]
        w14 = wyck14[p]
        table[p] = {
            "CS1_12": s12["f12_CS1"],
            "CS2_12": s12["f12_CS2"],
            "TS1_12a": s12["f12_TS1_8"],
            "TS1_12b": s12["f12_TS1_2"],
            "CS1_14": float(fdict["14"]),
            "TS1_14i": w14["f14_TS1_8i"],
            "TS1_14j": w14["f14_TS1_8j"],
            "TS1_15": float(fdict["15"]),
            "CS2_16": float(fdict["16"]),
        }

    # Low-Tc agents
    for r in low_tc["records"]:
        c = r["code"]
        f = r["f"]
        s12 = spec12.get(c)
        table[c] = {
            "CS1_12": s12["f12_CS1"] if s12 else float(f["12"]),
            "CS2_12": s12["f12_CS2"] if s12 else float(f["12"]),
            "TS1_12a": s12["f12_TS1_8"] if s12 else float(f["12"]),
            "TS1_12b": s12["f12_TS1_2"] if s12 else float(f["12"]),
            "CS1_14": float(f["14"]),
            "TS1_14i": float(f["14i"]),
            "TS1_14j": float(f["14j"]),
            "TS1_15": float(f["15"]),
            "CS2_16": float(f["16"]),
        }

    # Override with unified high-precision 9-cage ensemble at 273.15 K so Fig. 2/3,
    # Fig. 4/5 (temperature_dependence), and Fig. 6/7 (forcefield_and_deltaf_study)
    # share the exact same baseline free energies and experimental anchors.
    if TEMP_DEP_JSON.exists():
        temp_dep = json.loads(TEMP_DEP_JSON.read_text())
        for code, mdata in temp_dep.get("molecules", {}).items():
            f273 = mdata.get("f_by_T", {}).get("273.15")
            if f273:
                table[code] = {k: float(v) for k, v in f273.items()}
    return table


def solve_pdiss_anchor(
    guest: str,
    p_diss_exp_bar: float,
    f_table: dict[str, dict[str, float]],
    temperature: float = 273.15,
) -> tuple[float, str]:
    """Solve exact uniform ``delta_f`` [kJ/mol] matching pure ``P_diss`` on the 9-cage Wyckoff model."""
    p_pa = p_diss_exp_bar * 1e5
    fug, _, _ = eos.pr_eos_pure(temperature, p_pa, EOS_GUESTS[guest])
    mu = float(chempot.ideal_gas_chemical_potential(temperature, fug))
    mu_e = mu_empty_at_pressure(p_pa)
    mu_w = mu_water_ref_at_pressure(temperature, p_pa)
    f_base = f_table[guest]

    def gap(df: float) -> float:
        f = {k: v + df for k, v in f_base.items()}
        dmu = {s: _dmu_struct(temperature, nw, cc, (f,), (mu,)) for s, (nw, cc) in FULL_CAGES.items()}
        _, best_mu = best_hydrate_structure(dmu, mu_e=mu_e, mu_water_ref=None)
        return float(best_mu - mu_w)

    df_exact = float(brentq(gap, -15.0, 5.0, xtol=1e-8))
    f = {k: v + df_exact for k, v in f_base.items()}
    dmu = {s: _dmu_struct(temperature, nw, cc, (f,), (mu,)) for s, (nw, cc) in FULL_CAGES.items()}
    st, _ = best_hydrate_structure(dmu, mu_e=mu_e, mu_water_ref=None)
    assert st is not None
    return df_exact, st


def eval_binary_isobar_full(
    partner: str,
    agent: str,
    f_table: dict[str, dict[str, float]],
    *,
    temperature: float = 273.15,
    pressure_bar: float = 100.0,
    df_agent: float = -6.0,
    df_partner: float = -2.0,
    n_pts: int = 200,
):
    p_pa = pressure_bar * 1e5
    g1, g2 = EOS_GUESTS[partner], EOS_GUESTS[agent]
    curve, vle_range = compute_binary_fluid_curve_accurate(
        temperature, p_pa, (g1, g2), use_eos=True, n_pts=n_pts
    )

    f1 = {k: v + df_partner for k, v in f_table[partner].items()}
    f2 = {k: v + df_agent for k, v in f_table[agent].items()}
    mu_e_p = mu_empty_at_pressure(p_pa)
    mu_w_ref = mu_water_ref_at_pressure(temperature, p_pa)

    def _phase_at_fug(f1_pa: float, f2_pa: float) -> str:
        if f2_pa <= 0.0:
            mu1 = float(chempot.ideal_gas_chemical_potential(temperature, f1_pa))
            dmu = {s: _dmu_struct(temperature, nw, cc, (f1,), (mu1,)) for s, (nw, cc) in FULL_CAGES.items()}
        elif f1_pa <= 0.0:
            mu2 = float(chempot.ideal_gas_chemical_potential(temperature, f2_pa))
            dmu = {s: _dmu_struct(temperature, nw, cc, (f2,), (mu2,)) for s, (nw, cc) in FULL_CAGES.items()}
        else:
            mu1 = float(chempot.ideal_gas_chemical_potential(temperature, f1_pa))
            mu2 = float(chempot.ideal_gas_chemical_potential(temperature, f2_pa))
            dmu = {s: _dmu_struct(temperature, nw, cc, (f1, f2), (mu1, mu2)) for s, (nw, cc) in FULL_CAGES.items()}
        st, _ = best_hydrate_structure(dmu, mu_e=mu_e_p, mu_water_ref=mu_w_ref)
        return "Water" if st is None else st

    order = np.argsort(curve.y2)
    y_arr = curve.y2[order]
    labels = [_phase_at_fug(float(curve.f1[idx]), float(curve.f2[idx])) for idx in order]

    vle_phase: str | None = None
    if vle_range is not None:
        f1_mid, f2_mid = curve.fugacity_at_y2(0.5 * (vle_range[0] + vle_range[1]))
        vle_phase = _phase_at_fug(f1_mid, f2_mid)

    return y_arr, labels, vle_range, vle_phase


def _render_2x2_py_figure(
    flagships: list[tuple[str, str, float, float, str]],
    f_table: dict[str, dict[str, float]],
    temperature: float,
    subtitle: str,
    out_png: Path,
    p_min: float = 10.0,
    p_max: float = 1500.0,
    n_p: int = 96,
) -> None:
    p_grid = np.geomspace(p_min, p_max, n_p)
    y_grid = np.linspace(0.0, 1.0, 221)
    cmap = ListedColormap(PHASE_COLORS)

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 9.8), dpi=180, sharex=True, sharey=True)
    for ax, (agent, partner, dfa, dfp, title) in zip(axes.ravel(), flagships):
        grid = np.zeros((len(p_grid), len(y_grid)), dtype=int)
        for ip, P_bar in enumerate(p_grid):
            ys, labs, vle, vle_phase = eval_binary_isobar_full(
                partner, agent, f_table, temperature=temperature, pressure_bar=float(P_bar),
                df_agent=dfa, df_partner=dfp, n_pts=200,
            )
            codes = np.array([PHASE_CODES[lb] for lb in labs])
            idx_map = np.clip(np.searchsorted(ys, y_grid), 0, len(ys) - 1)
            row = codes[idx_map]
            if vle is not None and vle_phase is not None:
                in_vle = (y_grid >= vle[0]) & (y_grid <= vle[1])
                row[in_vle] = PHASE_CODES[vle_phase]
            grid[ip, :] = row

        vle_ps, vle_lo, vle_hi = compute_binary_vle_dome(
            temperature, (EOS_GUESTS[partner], EOS_GUESTS[agent]), p_min_bar=p_min, p_max_bar=p_max
        )

        ax.pcolormesh(y_grid, p_grid, grid, cmap=cmap, vmin=0, vmax=4, shading="nearest")
        if len(vle_ps) >= 2:
            ax.fill_betweenx(
                vle_ps, vle_lo, vle_hi,
                facecolor="none", edgecolor="white", hatch="///", linewidth=1.1, alpha=0.85,
                label="Fluid VLE (2-phase)",
            )
            ax.plot(vle_lo, vle_ps, color="black", lw=1.1, ls="--")
            ax.plot(vle_hi, vle_ps, color="black", lw=1.1, ls="--")

        ax.set_yscale("log")
        ax.set_ylim(p_min, p_max)
        ax.set_xlim(0.0, 1.0)
        ax.set_title(
            f"{title}\n"
            rf"($\delta f_{{\mathrm{{agent}}}} = {dfa:+.2f}$, $\delta f_{{\mathrm{{partner}}}} = {dfp:+.2f}$ kJ/mol)",
            fontsize=10.8, fontweight="bold",
        )
        ax.grid(True, which="major", alpha=0.25, color="black", ls=":")

    for ax in axes[1, :]:
        ax.set_xlabel(r"Fluid mole fraction of Phase Change Agent $y_{\mathrm{agent}}$", fontsize=10.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("Pressure $P$ [bar]  (10 bar = 1 MPa)", fontsize=10.5)

    legend_handles = [
        Patch(facecolor=PHASE_COLORS[1], edgecolor="black", label="CS-I (sI)"),
        Patch(facecolor=PHASE_COLORS[2], edgecolor="black", label="CS-II (sII)"),
        Patch(facecolor=PHASE_COLORS[3], edgecolor="black", label="TS-I (tetragonal)"),
        Patch(facecolor=PHASE_COLORS[0], edgecolor="black", label="Water / Ice (no hydrate)"),
        Patch(facecolor="gray", edgecolor="black", hatch="///", alpha=0.4, label="Fluid VLE dome"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", ncol=5, fontsize=9.5, frameon=True, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle(
        rf"Real-Fluid (PR-EOS + VLE + Full 9-Cage Wyckoff) $P$–$y$ Phase Diagrams at $T = {temperature:.2f}\,\mathrm{{K}}$"
        "\n" + subtitle,
        fontsize=12.0, y=0.955,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.905])
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"Saved -> {out_png}")


def main() -> None:
    for e in build_low_tc_library():
        EOS_GUESTS[e.code] = e.to_eos_guest()

    f_table = build_full_f_table()
    T = 273.15

    # 0. Solve exact experimental P_diss(273.15 K) anchors on the full 9-cage Wyckoff model
    print("=== Exact Experimental P_diss(273.15 K) Anchors (Full 9-Cage Wyckoff + PR-EOS) ===")
    anchors: dict[str, dict[str, float | str]] = {}
    for g, p_exp in EXP_PDISS_273K_BAR.items():
        df_ex, st_ex = solve_pdiss_anchor(g, p_exp, f_table, temperature=T)
        anchors[g] = {"exp_p_diss_bar": p_exp, "delta_f_kj": df_ex, "phase_at_diss": st_ex}
        print(f"  {g:8s}: P_diss^exp = {p_exp:6.2f} bar -> delta_f = {df_ex:+7.3f} kJ/mol ({st_ex})")

    df_co2 = float(anchors["CO2"]["delta_f_kj"])
    df_c2h6 = float(anchors["C2H6"]["delta_f_kj"])

    # 1a. Partner-anchored + uniform agent shift (-6.0 kJ/mol)
    flagships_partner_anchored = [
        ("CH3CF3", "CO2", -6.0, df_co2, "CH3CF3 (R-143a) + CO2"),
        ("CH3CF3", "C2H6", -6.0, df_c2h6, "CH3CF3 (R-143a) + C2H6"),
        ("CF3Cl", "C2H6", -6.0, df_c2h6, "CF3Cl (R-13) + C2H6"),
        ("cC3H6", "CO2", -6.0, df_co2, "c-C3H6 (Cyclopropane) + CO2"),
    ]
    # 1b. Fully experimentally anchored (both partner AND agent)
    flagships_fully_anchored = [
        ("CH3CF3", "CO2", float(anchors["CH3CF3"]["delta_f_kj"]), df_co2, "CH3CF3 (R-143a) + CO2"),
        ("CH3CF3", "C2H6", float(anchors["CH3CF3"]["delta_f_kj"]), df_c2h6, "CH3CF3 (R-143a) + C2H6"),
        ("CF3Cl", "C2H6", float(anchors["CF3Cl"]["delta_f_kj"]), df_c2h6, "CF3Cl (R-13) + C2H6"),
        ("cC3H6", "CO2", float(anchors["cC3H6"]["delta_f_kj"]), df_co2, "c-C3H6 (Cyclopropane) + CO2"),
    ]

    def _summarize_set(label: str, fset: list[tuple[str, str, float, float, str]]) -> dict[str, dict]:
        print(f"\n=== {label} ===")
        out_rec: dict[str, dict] = {}
        for agent, partner, dfa, dfp, title in fset:
            print(f"\n  [{title}] (df_agent={dfa:+.3f}, df_partner={dfp:+.3f} kJ/mol)")
            sys_rec = {}
            for P_bar in (15.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0):
                ys, labs, vle, _ = eval_binary_isobar_full(
                    partner, agent, f_table, temperature=T, pressure_bar=P_bar, df_agent=dfa, df_partner=dfp
                )
                seq, trans = [], []
                for y, lb in zip(ys, labs):
                    if not seq or seq[-1] != lb:
                        if seq:
                            trans.append((float(y), seq[-1], lb))
                        seq.append(lb)
                vle_s = f"VLE[{vle[0]:.2f}..{vle[1]:.2f}]" if vle else "1-phase"
                t_s = ", ".join(f"y={y:.3f}:{a}->{b}" for y, a, b in trans)
                print(f"    P={P_bar:6.0f} bar ({vle_s:14s}): {' -> '.join(seq):24s} | {t_s}")
                sys_rec[f"{int(P_bar)}bar"] = {"vle": vle, "seq": seq, "transitions": trans}
            out_rec[f"{agent}_{partner}"] = {
                "df_agent": dfa,
                "df_partner": dfp,
                "isobars": sys_rec,
            }
        return out_rec

    summary_partner = _summarize_set(
        "Partner-Anchored (CO2=12.56 bar, C2H6=5.20 bar) + Uniform Agent (-6.0 kJ/mol)",
        flagships_partner_anchored,
    )
    summary_full = _summarize_set(
        "Fully Experimentally Anchored (Both Agent & Partner Matched to Pure P_diss at 273.15 K)",
        flagships_fully_anchored,
    )

    # 2. Render both 2x2 publication-grade P-y phase diagrams
    _render_2x2_py_figure(
        flagships_partner_anchored,
        f_table,
        T,
        subtitle=(
            rf"Partners anchored to exp. $P_{{\mathrm{{diss}}}}$ ($\mathrm{{CO_2}}$: 12.56 bar, "
            rf"$\mathrm{{C_2H_6}}$: 5.20 bar); uniform $\delta f_{{\mathrm{{agent}}}} = -6.0\ \mathrm{{kJ/mol}}$"
        ),
        out_png=OUT_PY_PNG,
    )
    _render_2x2_py_figure(
        flagships_fully_anchored,
        f_table,
        T,
        subtitle=r"No mixture-fitted parameters: every pure guest anchored to experimental $P_{\mathrm{diss}}(273.15\,\mathrm{K})$ or $Q_2$",
        out_png=OUT_PY_ANCHORED_PNG,
    )

    # 3. Sensitivity of TS-I width & minimum 1-phase onset pressure vs delta_f_agent in [-4, -10]
    shifts = np.linspace(-4.0, -10.0, 13)
    p_scan = np.geomspace(15.0, 1000.0, 64)
    sens_data: dict[str, dict] = {}
    fig2, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.4, 5.0), dpi=180)

    markers = ["o", "s", "^", "D"]
    colors = ["#e15759", "#f28e2b", "#4e79a7", "#59a14f"]

    for (agent, partner, _, dfp, title), mk, col in zip(flagships_partner_anchored, markers, colors):
        min_p_1ph = []
        width_100 = []
        width_200 = []
        width_500 = []
        for s in shifts:
            p_found = np.nan
            for P_bar in p_scan:
                ys, labs, vle, _ = eval_binary_isobar_full(
                    partner, agent, f_table, temperature=T, pressure_bar=float(P_bar),
                    df_agent=float(s), df_partner=dfp, n_pts=180,
                )
                ts1_ys = [float(y) for y, lb in zip(ys, labs) if lb == "TS1"]
                w = (max(ts1_ys) - min(ts1_ys)) if len(ts1_ys) >= 2 else 0.0
                if w > 0.005 and vle is None:
                    p_found = float(P_bar)
                    break

            def _width_at(p_target: float) -> float:
                ys, labs, _, _ = eval_binary_isobar_full(
                    partner, agent, f_table, temperature=T, pressure_bar=p_target,
                    df_agent=float(s), df_partner=dfp, n_pts=180,
                )
                ts1_ys = [float(y) for y, lb in zip(ys, labs) if lb == "TS1"]
                return (max(ts1_ys) - min(ts1_ys)) if len(ts1_ys) >= 2 else 0.0

            min_p_1ph.append(p_found)
            width_100.append(_width_at(100.0))
            width_200.append(_width_at(200.0))
            width_500.append(_width_at(500.0))

        sens_data[f"{agent}_{partner}"] = {
            "df_partner": dfp,
            "exp_anchor_df_agent": float(anchors[agent]["delta_f_kj"]),
            "shifts": [float(x) for x in shifts],
            "min_p_1ph_bar": [None if np.isnan(x) else float(x) for x in min_p_1ph],
            "ts1_width_100bar": width_100,
            "ts1_width_200bar": width_200,
            "ts1_width_500bar": width_500,
        }
        ax_a.plot(-shifts, min_p_1ph, marker=mk, color=col, lw=2.0, label=title)
        if agent == "cC3H6":
            ax_b.plot(-shifts, [100.0 * w for w in width_100], marker=mk, color=col, lw=2.0, label=f"{title} (100 bar)")
            ax_b.plot(-shifts, [100.0 * w for w in width_500], marker=mk, color=col, lw=1.2, ls="--", alpha=0.6, label=f"{title} (500 bar)")
        else:
            ax_b.plot(-shifts, [100.0 * w for w in width_500], marker=mk, color=col, lw=2.0, label=f"{title} (500 bar)")

        ax_a.axvline(-float(anchors[agent]["delta_f_kj"]), color=col, ls=":", alpha=0.55, lw=1.3)
        ax_b.axvline(-float(anchors[agent]["delta_f_kj"]), color=col, ls=":", alpha=0.45, lw=1.1)

    ax_a.set_yscale("log")
    ax_a.set_ylim(15.0, 1200.0)
    ax_a.set_xlabel(r"Binding calibration shift $-\delta f_{\mathrm{agent}}$ [kJ/mol]", fontsize=10.5)
    ax_a.set_ylabel("Lowest 1-phase TS-I pressure [bar]", fontsize=10.5)
    ax_a.set_title("A. Minimum 1-Phase TS-I Pressure (dotted: exp. $P_{\\mathrm{diss}}$ anchor)", fontsize=10.8)
    ax_a.grid(True, alpha=0.3)
    ax_a.legend(fontsize=8.5, loc="upper right")

    ax_b.set_xlabel(r"Binding calibration shift $-\delta f_{\mathrm{agent}}$ [kJ/mol]", fontsize=10.5)
    ax_b.set_ylabel("TS-I composition window width [mol%]", fontsize=10.5)
    ax_b.set_title("B. 1-Phase TS-I Composition Window Width (anchored partners)", fontsize=10.8)
    ax_b.grid(True, alpha=0.3)
    ax_b.legend(fontsize=8.2, loc="upper left")

    fig2.tight_layout()
    fig2.savefig(OUT_SENS_PNG, dpi=180)
    plt.close(fig2)
    print(f"Saved -> {OUT_SENS_PNG}")

    OUT_JSON.write_text(
        json.dumps(
            {
                "T_K": T,
                "exp_pdiss_anchors_273K": anchors,
                "partner_anchored_isobars": summary_partner,
                "fully_anchored_isobars": summary_full,
                "sensitivity": sens_data,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
