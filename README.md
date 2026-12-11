# M2026D: Design Rules for Real Low-Reactivity Guest Molecules Forming Tetragonal Structure I (TS-I) Clathrate Hydrates

This repository contains the analysis code, curated datasets, plotting scripts, and LaTeX manuscript sources accompanying the ChemRxiv preprint:

> **Masakazu Matsumoto**, *Design Rules for Real Low-Reactivity Guest Molecules Forming Tetragonal Structure I (TS-I) Clathrate Hydrates*, ChemRxiv (2026).

## Overview

We systematically screened 46 real, low-reactivity guest molecules using full-atomistic 6D cage configurational free-energy integration (`vdwp` v0.3.0, tagged `M2026D`), explicit resolution of all nine crystallographically inequivalent cages (including Wyckoff `8i`/`8j` splitting in TS-I), and Peng--Robinson equation-of-state (PR-EOS) binary vapor--liquid equilibrium (VLE) convex-hull thermodynamics.

Key findings:
1. **Three independent design criteria** govern single-phase multistep structural transitions (`CS-I <-> TS-I <-> CS-II`): (i) balanced 14-/15-/16-hedron steric selectivity, (ii) selective stabilization inside the $+0.062\,\text{\AA}$-expanded Wyckoff `8j` 14-hedron of TS-I, and (iii) low critical temperature ($T_c \lesssim 375\text{--}400\,\mathrm{K}$) to avoid liquefaction-induced trajectory arrest on the generalized MT2022 structure-selectivity plane.
2. **Flagship mixtures**: $\mathrm{CH_3CF_3}$ (HFC-143a) + $\mathrm{CO_2}$ or $\mathrm{C_2H_6}$, and $\mathrm{CF_3Cl}$ (CFC-13) + $\mathrm{C_2H_6}$, exhibit broad ($10\text{--}62\,\mathrm{mol\%}$) single-phase TS-I domains across $260\text{--}280\,\mathrm{K}$ and $1.7\text{--}50\,\mathrm{MPa}$ with no mixture-fitted parameters (each pure guest anchored to a single experimental $P_{\mathrm{diss}}$ or $Q_2$).
3. **High-pressure validation**: Anchoring solely to $Q_2$, the framework brackets the $65\,\mathrm{MPa}$ high-pressure transition of pure HFC-134a reported by Katsuta et al. (2013) between rigid-lattice OPLS-AA ($99\,\mathrm{MPa}$; GAFF: $228\,\mathrm{MPa}$) and $+1.0\%$ guest-expanded ($27\,\mathrm{MPa}$) bounds.

## Repository Structure

```text
M2026D/
├── paper/
│   ├── M2026D.tex / M2026D.pdf        # English manuscript (ChemRxiv submission)
│   ├── M2026D-ja.tex / M2026D-ja.pdf  # Japanese manuscript
│   └── refs.bib                       # BibTeX references
├── src/brch/                          # Molecular libraries, field cache, and real-fluid utilities
├── scripts/                           # Reproducible computation and figure-generation scripts
└── results/                           # Precomputed JSON datasets and publication figures (PNG)
```

## Setup

This project uses [`uv`](https://docs.astral.sh/uv/) and depends on [`vdwp`](https://github.com/vitroid/vdwp) at revision tag `M2026D` (`v0.3.0`, commit `a949e0a`):

```bash
uv sync
make check-env
```

> **Note**: 3D TIP4P/Ice cage potential-field caches are stored locally under `~/.cache/brch/fields/` on first run. All scripts that accept `--replot-only` regenerate publication figures directly from the archived JSON files in `results/` within seconds.

## Mapping Between Manuscript Figures/Tables and Scripts

| Manuscript Element | Script | Output Dataset / Figure |
|---|---|---|
| Appendix A (Table 6, 31-molecule validation) | `scripts/screen_halocarbons.py` | `results/halocarbon_screening.json` |
| Table 1 & Fig. 1 (Low-$T_c$ 25-molecule map) | `scripts/screen_low_tc.py` (`--replot-only`) | `results/low_tc_screening.json`, `results/low_tc_phase_agent_map.png` |
| Table 2 & Fig. 2 (MT2022 VLE trajectories) | `scripts/plot_mt2022_vle_trajectories.py` | `results/mt2022_vle_trajectories.png` |
| Table 3 & Appendix B (Table 7, 8-class dataset) | `scripts/build_design_rule_classification.py` | `results/design_rule_8class_data.json` |
| Section 3.3 ($\mathrm{Br_2}$ Buckingham + $\sigma$-hole) | `scripts/run_br2_buckingham.py` | `results/br2_buckingham_study.json` |
| Table 4, Fig. 3 & Fig. 4 ($273.15\,\mathrm{K}$ $P$--$y$ & sensitivity) | `scripts/plot_flagship_py_diagrams.py` | `results/flagship_full_wyckoff_summary.json`, `results/flagship_py_fully_anchored.png`, `results/flagship_delta_f_sensitivity.png` |
| Table 5, Fig. 5 & Fig. 6 ($255\text{--}285\,\mathrm{K}$ temperature scan) | `scripts/run_temperature_dependence.py` (`--replot-only`) | `results/temperature_dependence.json`, `results/temperature_dependence_py_grid.png`, `results/temperature_dependence_summary.png` |
| Fig. 7 & Fig. 8 (30-model FF cross-check & $\delta f$ origin) | `scripts/run_forcefield_and_deltaf_study.py` (`--replot-only`) | `results/forcefield_and_deltaf_study.json`, `results/forcefield_wyckoff_validation.png`, `results/deltaf_physical_origin.png` |
| Fig. 9 (Pure HFC-134a validation vs Katsuta 2013) | `scripts/verify_katsuta_hfc134a.py` | `results/katsuta_hfc134a_validation.json`, `results/katsuta_hfc134a_pt_validation.png` |
| Statistical uncertainty, $\mu_e$/$f_{14j}$/$k_{ij}$ sensitivity & TS-I geometry | `scripts/run_sensitivity_checks.py` | `results/sensitivity_checks.json` |

## Building the Manuscripts

```bash
make paper      # Compile English ChemRxiv manuscript (paper/M2026D.pdf)
make paper-ja   # Compile Japanese manuscript (paper/M2026D-ja.pdf)
```

## License

MIT License. See [LICENSE](LICENSE).
