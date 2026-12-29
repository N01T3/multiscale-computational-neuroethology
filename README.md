# Multi-Scale Computational Neuroethology Framework: Open Replication & External Contract Package

This repository contains the self-contained simulation, mechanistic validation, figure-rendering, and domain-agnostic counterfactual evaluation code accompanying the preprint:

> **A Multi-Scale Computational Neuroethology Framework for Counterfactual Evaluation of Ecological Contingencies: From Dopaminergic Synaptic Plasticity to Active Inference Patch-Leaving under Phenotypic Heterogeneity**
> Matheus Pavan Penaquine Ferracioli and Davi Augusto Portela Silva (co-first authors; cited as Pavan & Portela)

## 1. Environment Setup

Install Python 3.12+ and pinned dependencies (CUDA 12.8 optional; CPU fallback is supported automatically):

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

> **Note on Anatomical Atlases:** On first figure-rendering run, `nilearn` automatically downloads public anatomical templates (`Schaefer-2018`, `Pauli-2017/CIT168`, `fsaverage6`, `ICBM152 1 mm`). Internet access is required once to populate the local `nilearn_data` cache.

## 2. Automated Integrity & Reproducibility Check (<10 s, CPU)

Verify all SHA-256 checksums, Python syntax compilation, zero private-path leaks, frozen numerical invariants across all four JSON datasets (including the N=68 empirical human benchmark), and the external-project screening CLI in a single command:

```bash
python scripts/verify_reproducibility.py
```

## 3. Applying the Methodology to Your Own Project (Domain-Agnostic CLI)

Edit `scripts/example_contract.json` with your project's four normalized variables `(u_unfair, p_eq, c_stab, q_ux)` for `baseline` vs. `candidate` and execute:

```bash
python scripts/run_external_contract.py --config scripts/example_contract.json --out ./contract_report.json
```

The CPU CLI runs a first-pass structural screen using the default Level 2B 60-minute Active Inference `B(pi)` + `OpAL` survival model (`RMST` and `IRR`), an independent-seed negative `Sham` control, an objective-only ablation holding `q_ux` at baseline, and the Anderson (1955) phenotypic coverage boundary, outputting a `GO / NO-GO` triage report. Full cross-scale auditing (Levels 1-3 and sensitivity sweeps) uses the GPU scripts in Section 4.

## 4. Reproducing Figures 1-7, Empirical Human Benchmark, and Full GPU Simulations

### Linux / macOS (`bash`)
```bash
# Re-render all English preprint Figures 1-7 from frozen data/:
python scripts/render_biorxiv_figures_en.py
python scripts/gpu_mechanistic_validation_suite.py --replot-only
python scripts/empirical_human_foraging_benchmark.py --replot-only

# Or re-run all GPU simulations + upstream human foraging benchmark from scratch:
export GENESIS_PAPER_OUT_DIR="./outputs"
python -u scripts/gpu_multiscale_neuro_engine.py
python -u scripts/gpu_retention_survival_module.py
python -u scripts/gpu_closedloop_anderson_validation.py
python -u scripts/gpu_mechanistic_validation_suite.py
python -u scripts/empirical_human_foraging_benchmark.py
```

### Windows (`PowerShell`)
```powershell
$env:GENESIS_PAPER_OUT_DIR = ".\outputs"
python -u scripts\gpu_multiscale_neuro_engine.py
python -u scripts\gpu_retention_survival_module.py
python -u scripts\gpu_closedloop_anderson_validation.py
python -u scripts\gpu_mechanistic_validation_suite.py
python -u scripts\empirical_human_foraging_benchmark.py
```

## 5. Citation & Licensing

- **License:** MIT (`LICENSE`).
- **Citation metadata:** machine-readable in `CITATION.cff` and `.zenodo.json`.
- **Operational Support:** Supported with operational and computational infrastructure resources by D Leone Solutions (independent research; no employment relationship).
