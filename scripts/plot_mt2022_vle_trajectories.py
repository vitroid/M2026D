"""Plot ideal-gas vs real-fluid (PR-EOS + VLE) trajectories on the MT2022 generalized phase plane.

Demonstrates directly on the Matsumoto & Tanaka (2022) structure-selectivity plane
  X = Delta_mu_guest(CS-I) - Delta_mu_guest(HS-I)
  Y = Delta_mu_guest(CS-II) - Delta_mu_guest(HS-I)
how gas liquefaction (VLE + liquid Poynting ceiling) arrests the pressure trajectory of
high-Tc halocarbons (CH2Cl2, CH3I) inside CS-II, whereas low-Tc fluorocarbons
(CH3CF3, CF3Cl) advance cleanly into the TS-I region (further expanded by Wyckoff 8j).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from vdwp import chempot, crystals, eos, physconst as pc

from brch.low_tc_library import build_low_tc_library
from brch.real_fluid import EOS_GUESTS, mu_empty_at_pressure

ROOT = Path(__file__).resolve().parents[1]
TEMP_DEP_JSON = ROOT / "results" / "temperature_dependence.json"
HALO_JSON = ROOT / "results" / "halocarbon_screening.json"
WYCK14_JSON = ROOT / "results" / "ts1_wyckoff_14hedra.json"
OUT_PNG = ROOT / "results" / "mt2022_vle_trajectories.png"

T_REF = 273.15

CAGES = {
    "CS1": (46.0, (("CS1_12", 2.0), ("CS1_14", 6.0))),
    "CS2": (136.0, (("CS2_12", 16.0), ("CS2_16", 8.0))),
    "TS1_iso": (172.0, (("CS1_12", 10.0), ("CS1_14", 16.0), ("TS1_15", 4.0))),
    "TS1_wyk": (172.0, (("TS1_12a", 8.0), ("TS1_12b", 2.0), ("TS1_14i", 8.0), ("TS1_14j", 8.0), ("TS1_15", 4.0))),
    "HS1": (80.0, (("CS1_12", 6.0), ("CS1_14", 4.0), ("TS1_15", 4.0))),
}


def _dmu_all(fs: list[dict[str, float]], mus: list[float], temperature: float = T_REF) -> dict[str, float]:
    rt = pc.NkB * temperature
    beta = 1.0 / rt
    out: dict[str, float] = {}
    for s, (nw, cc) in CAGES.items():
        tot = 0.0
        for k, cnt in cc:
            exps = [beta * (m - f[k]) for f, m in zip(fs, mus)]
            mx = max(0.0, *exps)
            tot += cnt * (mx + math.log(math.exp(-mx) + sum(math.exp(e - mx) for e in exps)))
        out[s] = -rt * tot / nw
    return out


def _draw_mt2022_background(
    ax: plt.Axes,
    x_lim: tuple[float, float],
    y_lim: tuple[float, float],
    mue: dict[str, float],
    dwyk_ref: float | None = None,
) -> None:
    """Draw exact MT2022 background domains (isotropic) and optional Wyckoff-expanded TS-I contour."""
    xs = np.linspace(x_lim[0], x_lim[1], 320)
    ys = np.linspace(y_lim[0], y_lim[1], 320)
    XX, YY = np.meshgrid(xs, ys)

    # Relative to HS-I (0)
    g_cs1 = mue["CS1"] + XX
    g_cs2 = mue["CS2"] + YY
    g_hs1 = mue["HS1"] + np.zeros_like(XX)
    g_ts1_iso = mue["TS1"] + (23.0 / 43.0) * XX

    stack = np.stack([g_cs1, g_cs2, g_ts1_iso, g_hs1], axis=0)
    winner = np.argmin(stack, axis=0)

    # Subtle pastel fills matching MT2022 convention
    colors = np.array([
        [0.85, 0.91, 0.96, 0.65],  # CS-I (blue tint)
        [0.99, 0.92, 0.84, 0.65],  # CS-II (orange tint)
        [0.98, 0.85, 0.85, 0.72],  # TS-I (red tint)
        [0.96, 0.94, 0.82, 0.60],  # HS-I (yellow tint)
    ])
    ax.imshow(
        colors[winner],
        origin="lower",
        extent=[x_lim[0], x_lim[1], y_lim[0], y_lim[1]],
        aspect="auto",
        zorder=0,
    )
    # Exact isotropic phase boundaries (black solid)
    for i in range(4):
        for j in range(i + 1, 4):
            # Contour where i and j tie AND beat the other two
            diff = stack[i] - stack[j]
            other = np.minimum.reduce([stack[k] for k in range(4) if k not in (i, j)])
            mask = np.minimum(stack[i], stack[j]) > other + 1e-4
            masked = np.where(mask, np.nan, diff)
            ax.contour(XX, YY, masked, levels=[0.0], colors=["black"], linewidths=1.2, zorder=1)

    # Optional Wyckoff-expanded TS-I boundary for CH3CF3 (dmu_wyk < 0)
    if dwyk_ref is not None:
        g_ts1_wyk = g_ts1_iso + dwyk_ref
        ts1_margin = g_ts1_wyk - np.minimum.reduce([g_cs1, g_cs2, g_hs1])
        ax.contourf(
            XX, YY, ts1_margin, levels=[-10.0, 0.0],
            colors=["#e15759"], alpha=0.14, zorder=1,
        )
        ax.contour(
            XX, YY, ts1_margin, levels=[0.0],
            colors=["#c0392b"], linestyles="--", linewidths=1.35, zorder=2,
        )


def main() -> None:
    for e in build_low_tc_library():
        EOS_GUESTS[e.code] = e.to_eos_guest()

    td = json.loads(TEMP_DEP_JSON.read_text(encoding="utf-8"))
    hc = {r["code"]: r for r in json.loads(HALO_JSON.read_text(encoding="utf-8"))["records"]}
    w14 = json.loads(WYCK14_JSON.read_text(encoding="utf-8"))

    def get_f9(code: str) -> dict[str, float]:
        if code in td["molecules"]:
            return {k: float(v) for k, v in td["molecules"][code]["f_by_T"]["273.15"].items()}
        r = hc[code]["f_cages"]
        w = w14[code]
        return {
            "CS1_12": float(r["12"]),
            "CS2_12": float(r["12"]),
            "TS1_12a": float(r["12"]),
            "TS1_12b": float(r["12"]),
            "CS1_14": float(r["14"]),
            "TS1_14i": float(w["f14_TS1_8i"]),
            "TS1_14j": float(w["f14_TS1_8j"]),
            "TS1_15": float(r["15"]),
            "CS2_16": float(r["16"]),
        }

    # Anchored / representative shifts
    shifts = {
        "CO2": float(td["anchors_273K"]["CO2"]["delta_f_kj"]),
        "CH3CF3": float(td["anchors_273K"]["CH3CF3"]["delta_f_kj"]),
        "CF3Cl": float(td["anchors_273K"]["CF3Cl"]["delta_f_kj"]),
        "CH2Cl2": -6.0,
        "CH3I": -6.0,
    }
    f9 = {m: {k: v + shifts[m] for k, v in get_f9(m).items()} for m in shifts}

    # Reference empty-lattice chemical potentials at P0 = 5 MPa = 50 bar
    mue_p0 = mu_empty_at_pressure(50.0 * 1e5)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.6), dpi=180)

    # =========================================================================
    # Panel A: Pure-guest pressurization trajectories (P = 1 -> 1000 bar)
    # =========================================================================
    xlim_a = (-0.18, 0.62)
    ylim_a = (-0.30, 0.66)
    _draw_mt2022_background(ax1, xlim_a, ylim_a, mue_p0, dwyk_ref=-0.093)

    p_grid = np.geomspace(1.0, 1000.0, 120)
    p_marks = [1.0, 10.0, 100.0, 1000.0]

    pure_specs = [
        ("CH2Cl2", r"$\mathrm{CH_2Cl_2}$ ($T_c=510\,\mathrm{K}$)", "#6c757d", "s"),
        ("CH3I",   r"$\mathrm{CH_3I}$ ($T_c=528\,\mathrm{K}$)",   "#8c564b", "D"),
        ("CH3CF3", r"$\mathrm{CH_3CF_3}$ ($T_c=346\,\mathrm{K}$)", "#d62728", "o"),
        ("CF3Cl",  r"$\mathrm{CF_3Cl}$ ($T_c=302\,\mathrm{K}$)",   "#1f77b4", "^"),
    ]

    for code, lbl, col, mk in pure_specs:
        # Ideal gas trajectory (dashed, lighter)
        ig_x, ig_y = [], []
        pr_x, pr_y = [], []
        for P in p_grid:
            p_pa = float(P * 1e5)
            mu_ig = float(chempot.ideal_gas_chemical_potential(T_REF, p_pa))
            dm_ig = _dmu_all([f9[code]], [mu_ig])
            ig_x.append(dm_ig["CS1"] - dm_ig["HS1"])
            ig_y.append(dm_ig["CS2"] - dm_ig["HS1"])

            fug, _, _ = eos.pr_eos_pure(T_REF, p_pa, EOS_GUESTS[code])
            mu_pr = float(chempot.ideal_gas_chemical_potential(T_REF, fug))
            dm_pr = _dmu_all([f9[code]], [mu_pr])
            pr_x.append(dm_pr["CS1"] - dm_pr["HS1"])
            pr_y.append(dm_pr["CS2"] - dm_pr["HS1"])

        ax1.plot(ig_x, ig_y, color=col, ls="--", lw=1.4, alpha=0.65, zorder=3)
        ax1.plot(pr_x, pr_y, color=col, ls="-", lw=2.5, alpha=0.95, label=lbl, zorder=4)

        # Mark 1 bar (open) and 1000 bar (filled) on both IG and PR
        ax1.scatter([pr_x[0]], [pr_y[0]], facecolors="white", edgecolors=col, marker=mk, s=48, lw=1.4, zorder=6)
        ax1.scatter([pr_x[-1]], [pr_y[-1]], facecolors=col, edgecolors="black", marker=mk, s=62, lw=0.8, zorder=7)
        ax1.scatter([ig_x[-1]], [ig_y[-1]], facecolors=col, edgecolors="black", marker=mk, s=36, lw=0.6, alpha=0.65, zorder=5)

    # Annotate key endpoints / arrest behavior
    ax1.annotate(
        "High-$T_c$ arrested\nin CS-II by liquefaction\n(PR: 1→1000 bar)",
        xy=(0.48, -0.15), xytext=(0.18, -0.25),
        fontsize=8.0, color="#333333", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#444444", lw=1.0),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#888888", alpha=0.9),
        zorder=8,
    )
    ax1.annotate(
        "Ideal gas\n(1000 bar)", xy=(0.048, 0.524), xytext=(-0.165, 0.44),
        fontsize=7.6, color="#555555",
        arrowprops=dict(arrowstyle="->", color="#666666", lw=0.8, ls="--"),
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.75),
        zorder=8,
    )
    ax1.annotate(
        r"$\mathrm{CH_3CF_3}$ (PR, 1000 bar)", xy=(0.029, 0.395), xytext=(-0.168, 0.27),
        fontsize=7.6, color="#b02a2c", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#b02a2c", lw=0.9),
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.8),
        zorder=8,
    )
    ax1.annotate(
        r"$\mathrm{CF_3Cl}$ (PR, 1000 bar)", xy=(0.141, 0.263), xytext=(0.24, 0.44),
        fontsize=7.6, color="#1f77b4", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=0.9),
        zorder=8,
    )

    # Region labels (Panel A)
    ax1.text(-0.14, 0.08, "CS-I", fontsize=11, fontweight="bold", color="#2c5985", zorder=2)
    ax1.text(0.185, 0.57, "TS-I\n(iso)", fontsize=9.5, fontweight="bold", color="#9d0208", ha="center", zorder=2)
    ax1.text(0.47, 0.56, "HS-I", fontsize=10.5, fontweight="bold", color="#8c6d1f", zorder=2)
    ax1.text(0.47, 0.14, "CS-II", fontsize=11, fontweight="bold", color="#b85d00", zorder=2)
    ax1.text(0.05, 0.18, "Wyckoff\nTS-I", fontsize=8.0, color="#c0392b", ha="center", style="italic", zorder=2)

    ax1.set_xlim(xlim_a)
    ax1.set_ylim(ylim_a)
    ax1.set_xlabel(r"$X = \Delta\mu_{\mathrm{guest}}^{\mathrm{CS\text{-}I}} - \Delta\mu_{\mathrm{guest}}^{\mathrm{HS\text{-}I}}$ [kJ/mol H$_2$O]", fontsize=9.8)
    ax1.set_ylabel(r"$Y = \Delta\mu_{\mathrm{guest}}^{\mathrm{CS\text{-}II}} - \Delta\mu_{\mathrm{guest}}^{\mathrm{HS\text{-}I}}$ [kJ/mol H$_2$O]", fontsize=9.8)
    ax1.set_title("A. Pure Pressurization (1→1000 bar): Solid = PR-EOS, Dashed = Ideal Gas", fontsize=10.0, fontweight="bold")
    ax1.grid(True, alpha=0.25, ls=":")
    ax1.legend(fontsize=7.8, loc="lower left", framealpha=0.93)

    # =========================================================================
    # Panel B: Binary CO2 + Agent composition trajectories at P = 50 bar (= P0)
    # =========================================================================
    xlim_b = (-0.36, 0.60)
    ylim_b = (-0.28, 0.56)
    _draw_mt2022_background(ax2, xlim_b, ylim_b, mue_p0, dwyk_ref=-0.093)

    p_bin_pa = 50.0 * 1e5
    bin_specs = [
        ("CH2Cl2", r"$\mathrm{CH_2Cl_2 + CO_2}$ (high $T_c$)", "#6c757d", "s"),
        ("CH3I",   r"$\mathrm{CH_3I + CO_2}$ (high $T_c$)",   "#8c564b", "D"),
        ("CH3CF3", r"$\mathrm{CH_3CF_3 + CO_2}$ (low $T_c$)", "#d62728", "o"),
    ]

    for code, lbl, col, mk in bin_specs:
        for use_eos in (False, True):
            curve = eos.compute_binary_fluid_curve(
                T_REF, p_bin_pa, (EOS_GUESTS["CO2"], EOS_GUESTS[code]), use_eos=use_eos, n_pts=140
            )
            order = np.argsort(curve.y2)
            xs_c, ys_c = [], []
            for idx in order:
                f1_pa, f2_pa = float(curve.f1[idx]), float(curve.f2[idx])
                if f2_pa <= 0.0:
                    dm = _dmu_all([f9["CO2"]], [float(chempot.ideal_gas_chemical_potential(T_REF, f1_pa))])
                elif f1_pa <= 0.0:
                    dm = _dmu_all([f9[code]], [float(chempot.ideal_gas_chemical_potential(T_REF, f2_pa))])
                else:
                    dm = _dmu_all(
                        [f9["CO2"], f9[code]],
                        [
                            float(chempot.ideal_gas_chemical_potential(T_REF, f1_pa)),
                            float(chempot.ideal_gas_chemical_potential(T_REF, f2_pa)),
                        ],
                    )
                xs_c.append(dm["CS1"] - dm["HS1"])
                ys_c.append(dm["CS2"] - dm["HS1"])

            if not use_eos:
                ax2.plot(xs_c, ys_c, color=col, ls="--", lw=1.4, alpha=0.65, zorder=3)
            else:
                ax2.plot(xs_c, ys_c, color=col, ls="-", lw=2.5, alpha=0.95, label=lbl, zorder=4)
                ax2.scatter([xs_c[0]], [ys_c[0]], facecolors="white", edgecolors="black", marker="o", s=45, lw=1.2, zorder=6)
                ax2.scatter([xs_c[-1]], [ys_c[-1]], facecolors=col, edgecolors="black", marker=mk, s=62, lw=0.8, zorder=7)

    # Annotations (Panel B)
    ax2.annotate(
        r"Pure $\mathrm{CO_2}$ ($y=0$)", xy=(-0.285, 0.415), xytext=(-0.34, 0.485),
        fontsize=8.0, fontweight="bold", color="#2c5985",
        arrowprops=dict(arrowstyle="->", color="#2c5985", lw=0.9),
        zorder=8,
    )
    ax2.annotate(
        "High-$T_c$ (PR) dives\nbelow TS-I → CS-II only",
        xy=(0.24, 0.02), xytext=(0.06, -0.22),
        fontsize=8.0, color="#333333", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#444444", lw=1.0),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#888888", alpha=0.9),
        zorder=8,
    )
    ax2.annotate(
        "Ideal gas crosses TS-I", xy=(0.18, 0.25), xytext=(0.19, 0.37),
        fontsize=7.8, color="#555555",
        arrowprops=dict(arrowstyle="->", color="#666666", lw=0.8, ls="--"),
        zorder=8,
    )
    ax2.annotate(
        r"$\mathrm{CH_3CF_3}$ (PR) crosses" + "\nWyckoff TS-I band",
        xy=(0.03, 0.145), xytext=(-0.34, 0.01),
        fontsize=8.0, color="#b02a2c", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#b02a2c", lw=1.0),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#d62728", alpha=0.94),
        zorder=8,
    )

    ax2.text(-0.33, 0.25, "CS-I", fontsize=11, fontweight="bold", color="#2c5985", zorder=2)
    ax2.text(0.225, 0.49, "TS-I\n(iso)", fontsize=9.5, fontweight="bold", color="#9d0208", ha="center", zorder=2)
    ax2.text(0.45, 0.48, "HS-I", fontsize=10.5, fontweight="bold", color="#8c6d1f", zorder=2)
    ax2.text(0.44, 0.12, "CS-II", fontsize=11, fontweight="bold", color="#b85d00", zorder=2)

    ax2.set_xlim(xlim_b)
    ax2.set_ylim(ylim_b)
    ax2.set_xlabel(r"$X = \Delta\mu_{\mathrm{guest}}^{\mathrm{CS\text{-}I}} - \Delta\mu_{\mathrm{guest}}^{\mathrm{HS\text{-}I}}$ [kJ/mol H$_2$O]", fontsize=9.8)
    ax2.set_ylabel(r"$Y = \Delta\mu_{\mathrm{guest}}^{\mathrm{CS\text{-}II}} - \Delta\mu_{\mathrm{guest}}^{\mathrm{HS\text{-}I}}$ [kJ/mol H$_2$O]", fontsize=9.8)
    ax2.set_title(r"B. Binary $\mathrm{CO_2}$ Mixtures at $P = 50\,\mathrm{bar}$ ($y: 0 \to 1$): PR-EOS vs Ideal Gas", fontsize=10.0, fontweight="bold")
    ax2.grid(True, alpha=0.25, ls=":")
    ax2.legend(fontsize=8.0, loc="lower left", framealpha=0.93)

    fig.suptitle(
        "Real-Fluid Liquefaction Arrest on the Generalized MT2022 Structure-Selectivity Plane (273.15 K)\n"
        r"Black solid: isotropic MT2022 boundaries; red dashed tint: Wyckoff 8j-expanded TS-I domain ($\delta\mu_{\mathrm{wyk}} = -0.093\,\mathrm{kJ/mol\ H_2O}$)",
        fontsize=10.8, y=0.975,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.905])
    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"Saved -> {OUT_PNG}")


if __name__ == "__main__":
    main()
