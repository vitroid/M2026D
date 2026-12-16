# AGENTS.md — AI-Agent Entry Point for M2026D

This repository is structured as an **Agent-Native Research Artifact** for:

> **Masakazu Matsumoto**, *Design Rules for Real Low-Reactivity Guest Molecules Forming Tetragonal Structure I (TS-I) Clathrate Hydrates* (2026).  
> Preprint: https://chemrxiv.org/doi/full/10.26434/chemrxiv.15013871

## 1. Source-of-Truth Hierarchy

Treat files in the following authority order when inspecting, auditing, or extending this work:

1. **Executable logic, archived datasets & automated assertions**: `src/brch/`, `scripts/`, `results/*.json`, `tests/test_claims.py`, and pinned companion library [`vdwp`](https://github.com/vitroid/vdwp) at annotated tag `M2026D` (commit `a949e0a5371cc88492113823cdc55a70552641ff`).
2. **Machine-readable scientific specification**: `claims.yaml` (assumptions `A1`–`A5`, model provenance, quantitative claims `C1`–`C8`, explicit non-claims `NC1`–`NC5`).
3. **Exploration & review record**: `EXPLORATION.md` (dead ends, VLE solver pitfalls, parameter thresholds, peer-review and literature-check audit log).
4. **Human-readable manuscript renderings**: `paper/M2026D.tex` / `paper/M2026D.pdf` (English ChemRxiv manuscript) and `paper/M2026D-ja.tex` / `paper/M2026D-ja.pdf` (synchronized Japanese manuscript).

If any discrepancy is detected between a manuscript and the code/`claims.yaml`, **treat it as a bug** and open a `peer-review` Issue or PR.

## 2. Environment & Verification Commands

This project uses [`uv`](https://docs.astral.sh/uv/) (with `Makefile` setting `UV_PROJECT_ENVIRONMENT := $(HOME)/.local/share/venvs/M2026D`) and depends on `vdwp` tagged `M2026D` (`v0.3.0`). Note that `tests/test_claims.py` uses Python's standard library only and verifies all archived quantitative claims and code-vs-LaTeX synchronization in `< 5 s` without requiring GPU/network access or recomputing 3D potential-field caches.

```bash
# 1. Verify all scientific claims, archived numerical invariants, and EN/JA manuscript sync (< 5 s)
python3 -m unittest discover -s tests -v

# 2. Check full scientific Python environment (genice2, vdwp M2026D)
make sync
make check-env

# 3. Reproduce sensitivity & TS-I geometry checks and replot publication figures from archived JSONs
uv run python scripts/run_sensitivity_checks.py
make replot

# 4. Rebuild English and Japanese PDF manuscripts
make paper
make paper-ja
```

## 3. Core Assumptions & Explicit Non-Claims

Read `claims.yaml` (`assumptions` and `non_claims`) before extrapolating or citing:

- **Core assumptions**: Single-occupancy 9-cage Wyckoff-resolved vdWP on rigid TIP4P/Ice lattices ($M = 4$ proton-disordered environments per cage); constant empty-lattice $V_m^S$; PR-EOS ($k_{ij} = 0$ baseline) with exact lower convex-hull binary VLE; rigid nonpolarizable pairwise guest potentials.
- **Parameter / data provenance**: Empty-lattice constants (`tip4pice_empty_lattices`), guest force fields (OPLS-AA, GAFF, TraPPE-UA, EPM2), and NIST critical parameters are taken from `literature`. Pure-component uniform shifts $\delta f_k$ (`pure_component_pdiss_q2_anchors`) are `fitted` to a single experimental $P_{\mathrm{diss}}(273.15\,\mathrm{K})$ or $Q_2$ per pure species, with **no mixture-fitted parameters**.
- **Explicit non-claims (do NOT over-extrapolate)**:
  - No experimental diffraction confirmation of TS-I in fluorinated guests yet (`NC1`; Katsuta et al. 2013 used *in situ* Raman and *ex situ* 153 K / 1 atm PXRD).
  - Rigid nonpolarizable pair potentials do not explain halogen-bonded $\mathrm{Br_2}$ TS-I (`NC2`).
  - The 3 design rules are empirical screening criteria for wide-window candidates, not strict necessary-and-sufficient conditions (`NC3`).
  - `+1.0%` lattice expansion models guest-induced swelling relative to the empty framework, not hydrostatic compression (`NC4`).
  - Binary $P$–$y$ mole fractions $y$ are equilibrium fluid compositions, not closed-cell feed compositions (`NC5`).

## 4. Open Extension Hooks (For Forking Agents & Researchers)

1. **Flexible-lattice MD & free-energy refinement**: Relax rigid-lattice and constant-$V_m^S$ assumptions for $\mathrm{CH_3CF_3 + CO_2}$ and pure $\mathrm{CH_2FCF_3}$ above $65\,\mathrm{MPa}$ using NPT molecular dynamics or umbrella sampling to quantify true guest-induced TS-I `8i`/`8j` distortion and differential compressibility.
2. **Closed-system three-structure grand-potential phase diagrams**: Extend the non-stoichiometric 3D grand-potential framework for CS-I/CS-II coexistence (`matsumoto2026`, `matsumoto2026b`) to three-way CS-I/TS-I/CS-II competition to map overall feed compositions in closed high-pressure cells.
3. **Many-body halogen bonding in $\mathrm{Br_2}$ hydrate**: Replace the rigid nonpolarizable Buckingham + static $\sigma$-hole potential with polarizable or ab initio ML potentials to isolate the exact stabilization mechanism of $\mathrm{Br_2}$ TS-I.
4. **Open peer review**: Submit structured verification reports, counterexamples, or critiques using `.github/ISSUE_TEMPLATE/peer-review.yml`.
