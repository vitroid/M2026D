"""Automated verification suite for M2026D scientific claims and manuscript sync.

Run from the repository root (Python 3 standard library only, < 5 s):
    python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import pathlib
import re
import unittest

try:
    import yaml
except ImportError:
    yaml = None

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
MANUSCRIPT_FILES = [
    REPO_ROOT / "paper" / "M2026D.tex",
    REPO_ROOT / "paper" / "M2026D-ja.tex",
]


def _load_json(filename: str) -> dict:
    return json.loads((RESULTS_DIR / filename).read_text(encoding="utf-8"))


class TestM2026DClaims(unittest.TestCase):
    """Verify machine-readable specifications, code-vs-LaTeX sync, and quantitative claims C1--C8."""

    def test_00_metadata_and_manuscript_sync(self) -> None:
        """Ensure UTF-8 metadata files parse cleanly and key parameters match EN and JA manuscripts."""
        required_text_files = (
            "AGENTS.md",
            "claims.yaml",
            "EXPLORATION.md",
            "CITATION.cff",
            "LICENSE",
            "README.md",
            ".github/ISSUE_TEMPLATE/peer-review.yml",
            ".github/ISSUE_TEMPLATE/config.yml",
        )
        for rel in required_text_files:
            fpath = REPO_ROOT / rel
            self.assertTrue(fpath.exists(), f"Missing required artifact file: {rel}")
            raw = fpath.read_text(encoding="utf-8")
            self.assertTrue(raw.strip(), f"{rel} is empty")
            self.assertIsNone(
                re.search(r"\{\{[A-Z0-9_]+\}\}", raw),
                f"Unfilled template placeholder found in {rel}",
            )

        for fname in ("claims.yaml", "CITATION.cff"):
            raw = (REPO_ROOT / fname).read_text(encoding="utf-8")
            if yaml is not None:
                parsed = yaml.safe_load(raw)
                self.assertIsInstance(parsed, dict, f"{fname} did not parse as a YAML mapping")

        # Verify code-vs-LaTeX synchronization in both English and Japanese manuscripts
        synced_tokens = [
            r"-59\.8415",       # mu_e CS-I
            r"-59\.9226",       # mu_e CS-II
            r"-59\.7754",       # mu_e TS-I
            r"22\.723",         # Vm CS-I
            r"23\.040",         # Vm CS-II
            r"22\.789",         # Vm TS-I
            r"12\.56",          # CO2 P_diss anchor
            r"-3\.892",         # CO2 delta_f
            r"283\.33",         # CH3CF3 Q2 T
            r"0\.838",          # CH3CF3 Q2 P
            r"-8\.908",         # CH3CF3 delta_f
            r"34\.8",           # CH3CF3+CO2 273K VLE ceiling
            r"35\.4",           # CH3CF3+CO2 273K onset
            r"24\.0",           # CH3CF3+C2H6 273K VLE ceiling
            r"24\.2",           # CH3CF3+C2H6 273K onset
            r"49\.5",           # CF3Cl+C2H6 273K onset
            r"17\.3",           # CF3Cl+C2H6 260K onset
            r"207",             # CF3Cl+C2H6 280K onset
            r"283\.19",         # CH2FCF3 Q2 T
            r"0\.416",          # CH2FCF3 Q2 P
            r"1\.204",          # Katsuta ex situ PXRD lattice parameter a [nm]
            r"ex situ",         # Explicit ex situ vs in situ PXRD distinction
            r"228",             # GAFF CS-II -> TS-I transition [MPa]
            r"0\.5225",         # GenIce TS-I c/a
            r"0\.5239",         # Udachin 1997 TS-I c/a
        ]
        for tex_path in MANUSCRIPT_FILES:
            self.assertTrue(tex_path.exists(), f"Missing manuscript: {tex_path}")
            tex = tex_path.read_text(encoding="utf-8")
            for pattern in synced_tokens:
                self.assertRegex(tex, pattern, f"Expected synced parameter '{pattern}' missing in {tex_path.name}")
            # Anti-overclaiming guardrails
            self.assertNotRegex(
                tex.lower(),
                r"zero free( fitting)? parameters|zero-parameter",
                f"Disallowed overclaiming phrase found in {tex_path.name}",
            )

        # Verify Katsuta (2013) bibliographic metadata in refs.bib
        bib = (REPO_ROOT / "paper" / "refs.bib").read_text(encoding="utf-8")
        self.assertRegex(bib, r"1378--1381")
        self.assertRegex(bib, r"10\.1021/je400143m")
        self.assertRegex(bib, r"10\.1021/je100528u")

    def test_C1_primary_screening_validation(self) -> None:
        """C1: 22/22 single-structure cubic hydrates and 3/3 borderline molecules match experiment."""
        halo = _load_json("halocarbon_screening.json")
        recs = halo["records"]
        self.assertEqual(len(recs), 31)

        single_matches = 0
        single_total = 0
        poly_matches = 0
        poly_total = 0
        for r in recs:
            exp = r["exp_pure_structure"]
            pred = r["phase_at_diss"]
            if exp in ("CS1", "CS2"):
                single_total += 1
                if pred == exp:
                    single_matches += 1
            elif exp in ("CS1/CS2", "CS2/CS1"):
                poly_total += 1
                if pred in ("CS1", "CS2"):
                    poly_matches += 1

        self.assertEqual(single_total, 22)
        self.assertEqual(single_matches, 22)
        self.assertEqual(poly_total, 3)
        self.assertEqual(poly_matches, 3)

    def test_C2_wyckoff_splitting_and_propane_control(self) -> None:
        """C2: Wyckoff 8j expands fluorinated W_wyk (6.0--9.8 kJ/mol) and eliminates propane TS-I."""
        low_tc = _load_json("low_tc_screening.json")
        by_code = {r["code"]: r for r in low_tc["records"]}
        self.assertEqual(len(by_code), 25)

        expected_wyk = {
            "CH3CF3": 7.93,
            "CF3Cl": 9.80,
            "CHF2CHF2": 9.72,
            "CH2FCF3": 6.01,
            "CF3Br": 9.83,
        }
        for code, exp_w in expected_wyk.items():
            self.assertAlmostEqual(by_code[code]["wyk_ts1_width_kj"], exp_w, delta=0.02, msg=code)
            self.assertLess(by_code[code]["d_8j"], -2.0, msg=f"{code} should have strong negative d_8j")

        # Propane negative control: isotropic false positive eliminated by Wyckoff splitting
        self.assertAlmostEqual(by_code["C3H8"]["iso_ts1_width_kj"], 1.45, delta=0.02)
        self.assertAlmostEqual(by_code["C3H8"]["wyk_ts1_width_kj"], 0.00, delta=1e-6)

        # GenIce TS-I unit-cell geometry vs Udachin et al. (1997)
        sens = _load_json("sensitivity_checks.json")
        geom = sens["ts1_geometry_vs_udachin1997"]
        ca_genice = geom["genice_tip4pice_TS1_unitcell"]["c_over_a"]
        ca_udachin = geom["udachin_1997_Br2_TS1"]["c_over_a"]
        self.assertAlmostEqual(ca_genice, 0.5225, delta=0.001)
        self.assertLess(abs(ca_genice - ca_udachin) / ca_udachin, 0.005)

    def test_C3_eight_class_and_vle_arrest(self) -> None:
        """C3: All 8 Boolean classes populated across 37 molecules; high-Tc guests yield 0/96 binary TS-I."""
        ds = _load_json("design_rule_8class_data.json")
        rows = ds["rows"]
        self.assertEqual(len(rows), 37)
        for row in rows:
            self.assertIsNotNone(row["W_wyk_kj"], f"Missing W_wyk_kj for {row['code']}")
            self.assertGreaterEqual(row["W_wyk_kj"], 0.0)

        by_class = ds["by_class"]
        self.assertEqual(len(by_class), 8)
        for cls_id in range(1, 9):
            self.assertGreater(len(by_class[str(cls_id)]), 0, f"Class {cls_id} is empty")
        self.assertTrue({"CH3CF3", "CF3Cl", "CHF2CHF2", "CH2FCF3", "CF3Br"}.issubset(set(by_class["1"])))

        # 96-condition real-fluid VLE comparison (Table 2)
        rf = _load_json("real_fluid_wyckoff_analysis.json")
        hits = rf["binary_hits"]
        def _count_1ph(code: str) -> int:
            return sum(
                1 for k, v in hits.items()
                if k.startswith(code + "_") and ("TS1" in v.get("phase_sequence", [])) and (not v.get("has_vle"))
            )

        self.assertEqual(_count_1ph("CH2FCF3"), 6)
        self.assertEqual(_count_1ph("CH3CF3"), 31)
        self.assertEqual(_count_1ph("CF3Cl"), 35)
        for high_tc in ("CH2Cl2", "CH3I", "Br2"):
            self.assertEqual(_count_1ph(high_tc), 0, f"High-Tc {high_tc} should have 0 single-phase binary TS-I hits")

    def test_C4_br2_negative_pair_potential_result(self) -> None:
        """C4: All 9 rigid-lattice pair-potential models for Br2 yield W_wyk = 0.00 kJ/mol."""
        br2 = _load_json("br2_buckingham_study.json")
        models = br2["models"]
        self.assertGreaterEqual(len(models), 5)
        for name, m in models.items():
            self.assertAlmostEqual(m["w_wyk_kj"], 0.0, delta=1e-6, msg=f"Unexpected TS-I for Br2 model {name}")

    def test_C5_flagship_binary_phase_diagrams(self) -> None:
        """C5: Pure-anchored flagship mixtures exhibit broad single-phase TS-I across 260--280 K."""
        td = _load_json("temperature_dependence.json")
        fa = td["binary_by_T"]["fully_anchored"]

        # CH3CF3 + CO2 at 273.15 K
        c_co2_273 = fa["CH3CF3_CO2"]["by_T"]["273.15"]
        self.assertAlmostEqual(c_co2_273["vle_max_p_bar"], 34.8, delta=0.2)
        self.assertAlmostEqual(c_co2_273["min_1ph_ts1_p_bar"], 35.4, delta=0.5)
        self.assertAlmostEqual(100.0 * c_co2_273["isobars"]["200bar"]["ts1_width"], 62.0, delta=1.0)
        self.assertEqual(c_co2_273["isobars"]["200bar"]["seq"], ["CS1", "TS1", "CS2"])

        # CH3CF3 + C2H6 at 273.15 K
        c_eth_273 = fa["CH3CF3_C2H6"]["by_T"]["273.15"]
        self.assertAlmostEqual(c_eth_273["vle_max_p_bar"], 24.0, delta=0.2)
        self.assertAlmostEqual(c_eth_273["min_1ph_ts1_p_bar"], 24.2, delta=0.5)
        self.assertAlmostEqual(100.0 * c_eth_273["isobars"]["200bar"]["ts1_width"], 40.4, delta=1.0)

        # CF3Cl + C2H6 across 260, 273.15, 280 K
        cf_260 = fa["CF3Cl_C2H6"]["by_T"]["260.00"]
        cf_273 = fa["CF3Cl_C2H6"]["by_T"]["273.15"]
        cf_280 = fa["CF3Cl_C2H6"]["by_T"]["280.00"]
        self.assertAlmostEqual(cf_260["min_1ph_ts1_p_bar"], 17.3, delta=0.5)
        self.assertAlmostEqual(cf_273["min_1ph_ts1_p_bar"], 49.5, delta=1.0)
        self.assertAlmostEqual(cf_280["min_1ph_ts1_p_bar"], 207.3, delta=2.0)

        # Liquid-water regime (280 K) persistence for CH3CF3 mixtures
        self.assertGreater(100.0 * fa["CH3CF3_CO2"]["by_T"]["280.00"]["isobars"]["200bar"]["ts1_width"], 25.0)
        self.assertGreater(100.0 * fa["CH3CF3_C2H6"]["by_T"]["280.00"]["isobars"]["200bar"]["ts1_width"], 25.0)

    def test_C6_uncertainty_and_sensitivity_robustness(self) -> None:
        """C6: Qualitative TS-I stability survives M=4 SE, mu_e, f_14j, and k_ij perturbations."""
        sens = _load_json("sensitivity_checks.json")

        # M=4 MC propagation
        mc_w = sens["m4_uncertainty"]["W_wyk"]
        for g in ("CH3CF3", "CF3Cl", "CH2FCF3"):
            self.assertAlmostEqual(mc_w[g]["frac_positive_W"], 1.0, delta=1e-3)
        self.assertLess(mc_w["cC3H6"]["frac_positive_W"], 0.7)

        mc_bin = sens["m4_uncertainty"]["binary_100_200bar"]
        self.assertAlmostEqual(mc_bin["CH3CF3_CO2"]["200bar_frac_pos"], 1.0, delta=1e-3)
        self.assertAlmostEqual(mc_bin["CH3CF3_C2H6"]["200bar_frac_pos"], 1.0, delta=1e-3)

        # Unfavorable +0.02 kJ/mol H2O empty-lattice shift
        mu_p = sens["mu_e_ts1_sensitivity"]["+0.02"]
        self.assertAlmostEqual(mu_p["W_wyk_kj"]["CH3CF3"], 6.74, delta=0.05)
        self.assertEqual(mu_p["W_wyk_kj"]["cC3H6"], 0.0)
        self.assertGreater(mu_p["binary"]["CH3CF3_CO2"]["widths_pct"]["200bar_pct"], 20.0)
        self.assertGreater(mu_p["binary"]["CH3CF3_C2H6"]["widths_pct"]["200bar_pct"], 20.0)

        # Unfavorable +0.5 kJ/mol single-cage f_14j perturbation
        f14_p = sens["f14j_sensitivity"]["+0.5"]
        self.assertAlmostEqual(f14_p["W_wyk_kj"]["CH3CF3"], 6.44, delta=0.05)
        self.assertEqual(f14_p["W_wyk_kj"]["cC3H6"], 0.0)
        self.assertGreater(f14_p["binary"]["CH3CF3_CO2"]["widths_pct"]["200bar_pct"], 25.0)

        # PR-EOS k_ij in [-0.05, +0.10]
        kij = sens["kij_sensitivity"]
        for kstr in ("-0.05", "+0.00", "+0.05", "+0.10"):
            self.assertAlmostEqual(kij[kstr]["CH3CF3_CO2"]["vle_max_bar"], 34.8, delta=0.2)
            self.assertGreater(kij[kstr]["CH3CF3_CO2"]["widths_pct"]["100bar_pct"], 10.0)
            self.assertGreater(kij[kstr]["CH3CF3_C2H6"]["widths_pct"]["100bar_pct"], 20.0)
        # Positive k_ij widens CH3CF3+CO2 100 bar TS-I window
        self.assertGreater(
            kij["+0.10"]["CH3CF3_CO2"]["widths_pct"]["100bar_pct"],
            kij["+0.00"]["CH3CF3_CO2"]["widths_pct"]["100bar_pct"],
        )

    def test_C7_forcefield_and_deltaf_convergence(self) -> None:
        """C7: Force-field invariance across 30 models and propane W_wyk = 0 across all variants."""
        ff = _load_json("forcefield_and_deltaf_study.json")
        recs = ff["records"]
        self.assertEqual(len(recs), 30)

        ch3cf3 = [r for r in recs if r["guest"] == "CH3CF3"]
        cf3cl = [r for r in recs if r["guest"] == "CF3Cl"]
        c3h8 = [r for r in recs if r["guest"] == "C3H8"]
        self.assertEqual(len(ch3cf3), 8)
        self.assertEqual(len(cf3cl), 8)
        self.assertEqual(len(c3h8), 4)

        self.assertAlmostEqual(min(r["W_wyk_kj"] for r in ch3cf3), 4.37, delta=0.05)
        self.assertAlmostEqual(min(r["W_wyk_kj"] for r in cf3cl), 3.55, delta=0.05)
        self.assertAlmostEqual(max(r["W_wyk_kj"] for r in c3h8), 0.00, delta=1e-6)

        lj_only = [r for r in ch3cf3 if "LJ-only" in r["variant"]][0]
        self.assertAlmostEqual(lj_only["W_wyk_kj"], 5.05, delta=0.05)

    def test_C8_katsuta_hfc134a_validation(self) -> None:
        """C8: Q2-anchored pure HFC-134a high-pressure transitions and vacant TS-I small cages."""
        kat = _load_json("katsuta_hfc134a_validation.json")
        self.assertAlmostEqual(kat["benchmarks"]["Q2_Hashimoto2010"]["T_K"], 283.19, delta=1e-3)
        self.assertAlmostEqual(kat["benchmarks"]["Q2_Hashimoto2010"]["P_MPa"], 0.416, delta=1e-3)
        self.assertAlmostEqual(kat["benchmarks"]["Transition_Katsuta2013"]["P_MPa"], 65.0, delta=0.1)

        an = kat["analyses"]
        opls = an["OPLS-AA (baseline)"]
        gaff = an["GAFF (Wang 2004, mu=2.06D)"]
        exp1 = an["OPLS-AA (Cage +1.0%)"]

        self.assertAlmostEqual(opls["dh_cc_kj_mol"], 143.5, delta=0.2)
        self.assertAlmostEqual(opls["transitions_along_diss"][0]["P_MPa"], 99.0, delta=1.0)
        self.assertEqual(opls["transitions_along_diss"][0]["to"], "TS1")
        self.assertAlmostEqual(opls["transitions_along_diss"][1]["P_MPa"], 183.0, delta=1.0)
        self.assertEqual(opls["transitions_along_diss"][1]["to"], "CS1")
        self.assertAlmostEqual(exp1["transitions_along_diss"][0]["P_MPa"], 27.0, delta=1.0)
        self.assertAlmostEqual(gaff["transitions_along_diss"][0]["P_MPa"], 228.0, delta=1.0)
        self.assertEqual(gaff["transitions_along_diss"][0]["to"], "TS1")

        # Small cages remain vacant in TS-I at 100 MPa, 280 K
        occ = opls["occupancies_100MPa_280K"]["TS1_cages"]
        self.assertAlmostEqual(occ["TS1_12a"], 0.0, delta=1e-3)
        self.assertGreater(occ["TS1_14i"], 0.99)
        self.assertGreater(occ["TS1_14j"], 0.99)
        self.assertGreater(occ["TS1_15"], 0.99)


if __name__ == "__main__":
    unittest.main()
