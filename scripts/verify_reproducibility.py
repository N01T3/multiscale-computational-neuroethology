"""
Automated Reproducibility & Integrity Verifier (<10 s, CPU-only).

Verifies:
  1. All SHA-256 checksums listed in ../SHA256SUMS.txt
  2. Syntax compilation of every Python script in ./scripts/
  3. Zero private local path leaks or sensitive identifiers
  4. End-to-end execution of the domain-agnostic external contract CLI (run_external_contract.py)
  5. Exact numerical consistency of frozen JSON outputs against core manuscript claims
"""

import hashlib
import json
import py_compile
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT / "scripts"
DATA_DIR = ROOT / "data"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def main():
    print("=== AUTOMATED REPRODUCIBILITY & INTEGRITY CHECK ===")

    # 1. Verify SHA256SUMS.txt
    sums_path = ROOT / "SHA256SUMS.txt"
    assert sums_path.exists(), "Missing SHA256SUMS.txt"
    checked = 0
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, rel = line.split("  ", 1)
        target = ROOT / rel
        assert target.exists(), f"Missing file in manifest: {rel}"
        actual = sha256_file(target)
        assert actual == expected, f"SHA-256 mismatch for {rel}: expected {expected}, got {actual}"
        checked += 1
    print(f"[PASS] SHA-256 manifest verified ({checked} files).")

    # 2. Syntax-check all Python scripts + scan for private path leaks
    py_files = sorted(SCRIPTS_DIR.glob("*.py"))
    leak_re = re.compile(r"C:\\Users\\Noite|\.gemini|antigravity|36\.540|Cerqueira", re.I)
    for pf in py_files:
        py_compile.compile(str(pf), doraise=True)
        if pf.name != "verify_reproducibility.py":
            txt = pf.read_text(encoding="utf-8")
            assert not leak_re.search(txt), f"Private/sensitive string leaked in {pf.name}"
    print(f"[PASS] All {len(py_files)} Python scripts compile cleanly with zero private-path leaks.")

    # 3. Verify frozen JSON core invariants
    gm = json.loads((DATA_DIR / "gpu_multiscale_results.json").read_text(encoding="utf-8"))
    cl = json.loads((DATA_DIR / "closedloop_anderson_results.json").read_text(encoding="utf-8"))
    mv = json.loads((DATA_DIR / "mechanistic_validation_results.json").read_text(encoding="utf-8"))
    eh = json.loads((DATA_DIR / "empirical_human_foraging_results.json").read_text(encoding="utf-8"))
    t2 = json.loads((DATA_DIR / "tier2_rigorous_results.json").read_text(encoding="utf-8"))
    t3 = json.loads((DATA_DIR / "tier3_elite_results.json").read_text(encoding="utf-8"))

    assert abs(gm["level1_gpu_adex_stdp"]["d1_d2_balance"]["post_mean"] - 0.787) < 0.005
    assert abs(gm["level2_gpu_meso_10k"]["ablation_6arm"]["abl_pure_csv"]["approach_pct"] - 72.04) < 0.02
    assert abs(cl["r5_1_brian2_coupled_network"]["global_neuron_rate_r"] - 0.9999) < 0.0002
    assert abs(cl["r5_3_anderson_ceiling_proof"]["anderson_analytical_sup_pct"] - 84.98) < 0.02
    assert mv["exp2_level3_ains_dacc_double_dissociation"]["double_dissociation_2x2"]["dz"] < -5.0
    assert mv["exp3_human_trial_power_analysis"]["min_n_required"]["dz_0.40"]["n_80_holm_k4"] == 73
    assert eh["meta"]["total_real_humans"] == 68
    assert eh["meta"]["total_real_trials"] == 5611
    assert eh["meta"]["leakfree_fold_standardization"] is True
    assert eh["cohorts"]["leheron_2020"]["oof_survival_r2"]["M1_AIF_deltaG"] > 0.95
    assert eh["cohorts"]["leheron_2020"]["delta_cv_nll_m1dg_vs_mtime"] < -200.0
    assert eh["pooled_anderson_n68"]["m3_vs_m1_exact_sign_p"] < 1e-5
    # Tier 2 invariants (de-confounded rivals, Hill kinetics, hardened N=68 CV)
    assert t2["t2_1_deconfounded_rivals"]["M2b_Scalar_WithRho"]["c_conv"]["rs_vs_la_gap_min"] > 7.5
    assert t2["t2_1_deconfounded_rivals"]["M4a_NoDepl_FatigueOn"]["c_neuro"]["late_hazard_pct"] > 0.25
    assert abs(t2["t2_4_d1d2_hill_occupancy"]["basal_occ_d2"] - 0.6667) < 0.005
    assert t2["t2_5_hardened_human_benchmark"]["cohorts"]["contrerashuerta_2024"]["models_5fold_cv"]["M1_AIF_dG_fitk"]["cv_nll"] < 10900.0
    # Tier 3 invariants (MVT/GUD, novelty Pareto, LC-NE/ACh, Kolling vs Shenhav, reaction norms)
    assert t3["t3_1_mvt_gud"]["travel_sweep"][2]["conditions"]["Obj_Only"]["regime"] == "near_optimal_mvt"
    assert t3["t3_3_neuromodulators_pupillometry"]["NE_reduction_full_pct"] > 90.0
    assert t3["t3_4_human_kolling_shenhav_reaction_norms"]["cohorts"]["leheron_2020"]["kolling_vs_shenhav"]["vif"] < 2.0
    assert t3["t3_4_human_kolling_shenhav_reaction_norms"]["cohorts"]["contrerashuerta_2024"]["dynamic_reaction_norms"]["mae_reduction_pct"] > 50.0
    print("[PASS] Core numerical invariants verified across all 6 frozen JSON datasets (v1.2.0, incl. Tier 2 & Tier 3).")

    # 4. Run domain-agnostic external-project contract CLI on CPU
    with tempfile.TemporaryDirectory() as td:
        out_rep = Path(td) / "report.json"
        cmd = [
            sys.executable,
            str(SCRIPTS_DIR / "run_external_contract.py"),
            "--config",
            str(SCRIPTS_DIR / "example_contract.json"),
            "--out",
            str(out_rep),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        rep = json.loads(out_rep.read_text(encoding="utf-8"))
        assert rep["stage6_gates"]["verdict"] == "GO_FOR_HUMAN_VALIDATION"
        assert rep["stage6_gates"]["sham_null"] is True
        assert rep["stage6_gates"]["objective_telemetry_majority"] is True
    print("[PASS] External-project 4-variable contract CLI executed end-to-end (GO_FOR_HUMAN_VALIDATION).")
    print("=== ALL REPRODUCIBILITY CHECKS PASSED ===")


if __name__ == "__main__":
    main()
