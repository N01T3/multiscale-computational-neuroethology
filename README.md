<div align="center">

# Multi-Scale Computational Neuroethology Framework

**Counterfactual evaluation of ecological contingencies — from dopaminergic synaptic plasticity to closed-loop Active Inference patch-leaving under phenotypic heterogeneity**

[![Version](https://img.shields.io/badge/Release-v1.2.0-0F2942.svg)](https://github.com/N01T3/multiscale-computational-neuroethology/releases)
[![Zenodo](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.25738408-0B6E69.svg)](https://doi.org/10.5281/zenodo.25738408)
[![License: MIT](https://img.shields.io/badge/License-MIT-0B6E69.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-0F2942.svg)](requirements.txt)
[![PyTorch 2.11](https://img.shields.io/badge/PyTorch-2.11.0-EE4C2C.svg)](requirements.txt)
[![Brian 2](https://img.shields.io/badge/Brian%202-2.10.1-3B82F6.svg)](requirements.txt)
[![Nilearn](https://img.shields.io/badge/Nilearn-0.14.1-0B6E69.svg)](requirements.txt)
[![Reproducibility](https://img.shields.io/badge/Integrity-SHA--256%20Verified-16A34A.svg)](SHA256SUMS.txt)

Matheus Pavan Penaquine Ferracioli<sup>1,*</sup> &nbsp;·&nbsp; Davi Augusto Portela Silva<sup>1</sup>

<sub><sup>1</sup> Co-first authors (equal contribution) &nbsp;·&nbsp; <sup>*</sup> Correspondence: <a href="mailto:matheus-pavan@live.com">matheus-pavan@live.com</a></sub>

</div>

---

## Overview

This repository provides the self-contained simulation engine, mechanistic validation suite, retrospective human foraging benchmark, figure-rendering pipeline, and domain-agnostic external-project CLI accompanying the preprint:

> **A Multi-Scale Computational Neuroethology Framework for Counterfactual Evaluation of Ecological Contingencies: From Dopaminergic Synaptic Plasticity to Active Inference Patch-Leaving under Phenotypic Heterogeneity**
> *Pavan & Portela (2026)* — Preprint submitted separately to bioRxiv.

This deposit archives **source code, CLI tooling, and frozen numerical artifacts only** (no manuscript PDF or LaTeX sources).

---

## Architecture

No single model resolves spiking synaptic plasticity, strategic patch-leaving, and whole-brain hemodynamics simultaneously. The framework runs **four parallel forward models** under paired **Common Random Numbers (CRN)**, flanked by numerical verification against `Brian 2`, negative `Sham` controls, objective-only ablation, and a formal proof of fixed-parameter coverage ceilings via **Anderson's Theorem (1955)**:

```mermaid
flowchart LR
    A["Reference Arena /<br/>External 4-Var Contract<br/>(u_unfair, p_eq, c_stab, q_ux)"] --> B["Shared CRN<br/>Event Stream"]
    B --> L1["Level 1 · Microcircuit<br/>AdEx 10k neurons · 320k synapses<br/>3-factor DA STDP (CUDA)"]
    B --> L2["Level 2 · Mesoscopic<br/>Closed-loop Active Inference B(π)<br/>+ OpAL + 60-min survival"]
    B --> L3["Level 3 · Macroscopic<br/>116-ROI connectome<br/>3T Balloon–Windkessel BOLD"]
    A --> L4["Level 4 · Population<br/>Paired N=10,000 surrogate<br/>SDT / PENS acceptance"]
    L1 -.-> V1["Brian 2 Cross-Validation<br/>(single cell & coupled network)"]
    L2 -.-> V2["Human Benchmark (N=68)<br/>& Anderson (1955) Ceiling"]
    L3 -.-> V3["2×2 Double Dissociation<br/>aINS vs. dACC"]
```

| Scale | Model & Scope | Key Implementation |
| :--- | :--- | :--- |
| **Level 1** | Conductance-based AdEx striatal–midbrain microcircuit (`10,000` neurons, `320,000` synapses, strict Dale's law 80/20 E–I, three-factor dopaminergic STDP), cross-validated against `Brian 2` (`r = 0.9999`) | `scripts/gpu_multiscale_neuro_engine.py` |
| **Level 2A / 2B** | Opponent Actor Learning (*OpAL*), expectile RL, and 60-min closed-loop multi-policy Active Inference `B(π)` patch-leaving (`N = 10,000` paired agents) with Cox/Kaplan–Meier survival & 6-arm ablation | `scripts/gpu_retention_survival_module.py`<br>`scripts/gpu_closedloop_anderson_validation.py` |
| **Level 3** | 116-ROI human connectome (`Schaefer-2018` + `Pauli-2018`) with 3T nonlinear *Balloon–Windkessel* hemodynamics (`N = 1,000`) and 2×2 `aINS` / `dACC` functional double dissociation | `scripts/gpu_multiscale_neuro_engine.py`<br>`scripts/gpu_mechanistic_validation_suite.py` |
| **External CLI** | Domain-agnostic 4-variable `(u_unfair, p_eq, c_stab, q_ux)` counterfactual triage screen with `Sham` control, `q_ux` ablation, Anderson ceiling, and `GO / NO-GO` verdict | `scripts/run_external_contract.py` |
| **Empirical Benchmark** | Leak-free 5-fold subject-grouped CV on two public human patch-foraging cohorts (`N = 68` participants, `5,611` decisions; upstream CSVs fetched on demand) | `scripts/empirical_human_foraging_benchmark.py` |
| **Tier 2 · De-confounding & Pharmacology** | De-confounded rivals (`M2b_Scalar_WithRho`, `M4a/M4b/M4c`), decoupled high-sensory `ρ_i`, asymmetric D1/D2 Hill occupancy, and hardened `N = 68` CV benchmark (MVT, Weibull, quadratic GLM, fold-fitted `κ`) | `scripts/run_tier2_rigorous_suite.py` |
| **Tier 3 · Evolutionary Optimality & Human Tests** | Charnov MVT `T*_MVT`/GUD regimes, FIFO cache stability–novelty Pareto, LC–NE/ACh/5-HT pupillometry proxies, Kolling vs. Shenhav collinearity (`VIF = 1.23–1.27`), and online block-to-block adaptation (`-54.2%` to `-67.8%` MAE) | `scripts/run_tier3_elite_suite.py` |
| **Verification** | Automated CPU integrity audit (SHA-256 manifest, syntax, zero local-path leaks, all 6 frozen JSON datasets, CLI smoke test) | `scripts/verify_reproducibility.py` |

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Runtime** | Python `3.12+` · CUDA `12.8` (optional; automatic CPU fallback for verification & CLI) |
| **Neural & Biophysical Simulation** | `torch==2.11.0` (batched GPU AdEx, sparse CSR, CRN) · `brian2==2.10.1` (cross-validation reference) |
| **Neuroimaging & Atlases** | `nilearn==0.14.1` · `nibabel>=5.2.0` (`Schaefer-2018`, `Pauli-2017/CIT168`, `fsaverage6`, `ICBM152 1 mm`) |
| **Numerics & Statistics** | `numpy>=1.26.4` · `scipy>=1.13.0` (paired tests, bootstrap CIs, survival & power analyses) |
| **Visualization** | `matplotlib>=3.9.0` (publication-grade high-DPI figure pipelines) |
| **Integrity & Citation** | `SHA256SUMS.txt` · `CITATION.cff` (CFF 1.2.0) · `.zenodo.json` (InvenioRDM / Zenodo) · MIT License |

> **Reference Hardware:** GPU benchmarks were run on an **NVIDIA GeForce RTX 4050** (`6,140 MiB` VRAM, `CUDA 12.8`) under master seed `SEED_MASTER = 20261227` (`~29 min` total GPU runtime across all modules, plus `~15 s` CPU for the empirical human benchmark).

---

## Repository Structure

```text
.
├── data/                                      # Frozen derived verification artifacts
│   ├── closedloop_anderson_arrays.npz
│   ├── closedloop_anderson_results.json
│   ├── empirical_human_foraging_results.json
│   ├── gpu_multiscale_arrays.npz
│   ├── gpu_multiscale_results.json
│   ├── mechanistic_validation_results.json
│   ├── scientific_metrics_10k.csv
│   ├── scientific_report_10k.txt
│   ├── tier2_rigorous_results.json
│   └── tier3_elite_results.json
├── scripts/
│   ├── verify_reproducibility.py              # Automated CPU integrity & invariant checker
│   ├── run_external_contract.py               # Domain-agnostic 4-variable triage CLI
│   ├── example_contract.json                  # Sample baseline vs. candidate config
│   ├── gpu_multiscale_neuro_engine.py         # Brian 2 validation + Levels 1, 2A, 3
│   ├── gpu_retention_survival_module.py       # Survival analysis, 6-arm ablation, 5×5 sweep
│   ├── gpu_closedloop_anderson_validation.py  # Coupled-network check, B(π) loop, Anderson proof
│   ├── gpu_mechanistic_validation_suite.py    # Rival models, aINS/dACC dissociation, power
│   ├── run_tier2_rigorous_suite.py            # v1.2.0 de-confounding, Hill kinetics, hardened CV
│   ├── run_tier3_elite_suite.py               # v1.2.0 MVT/GUD, Pareto, NE/ACh/5-HT, Kolling/Shenhav
│   ├── empirical_human_foraging_benchmark.py  # Public human cohorts (N=68, 5,611 trials)
│   ├── render_biorxiv_figures_en.py           # Preprint Figures 1–7 renderer (EN)
│   └── render_highres_figures.py              # High-resolution figure renderer (PT)
├── CITATION.cff                               # Machine-readable citation metadata
├── LICENSE                                    # MIT License
├── requirements.txt                           # Pinned Python dependencies
├── SHA256SUMS.txt                             # File integrity checksum manifest
└── .zenodo.json                               # Automated Zenodo archival metadata
```

---

## Quick Start

### 1. Environment Setup

```bash
git clone https://github.com/N01T3/multiscale-computational-neuroethology.git
cd multiscale-computational-neuroethology

python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> **Note:** On the first figure-rendering run, `nilearn` automatically downloads public anatomical templates into the local `nilearn_data` cache (internet access required once).

### 2. Verify Integrity (< 10 s, CPU)

```bash
python scripts/verify_reproducibility.py
```

Checks all SHA-256 checksums in `SHA256SUMS.txt`, syntax compilation of every script, zero private-path leaks, numerical invariants across all four frozen JSON datasets, and end-to-end execution of the external-project CLI.

### 3. Screen Your Own Project (No Arena Required)

Edit `scripts/example_contract.json` with your system's normalized metrics `(u_unfair, p_eq, c_stab, q_ux)` for `baseline` vs. `candidate`, then run:

```bash
python scripts/run_external_contract.py \
  --config scripts/example_contract.json \
  --out ./contract_report.json
```

Outputs a structured JSON triage report covering the closed-loop 60-min Active Inference `B(π)` + *OpAL* survival contrast (`RMST`, `IRR`), an independent-seed negative `Sham` control, an objective-only ablation holding `q_ux` at baseline, the Anderson (1955) phenotypic coverage bound, and a `GO_FOR_HUMAN_VALIDATION` / `NO-GO` verdict.

### 4. Re-run Tier 2 & Tier 3 CPU Suites (v1.2.0)

```bash
python -u scripts/run_tier2_rigorous_suite.py
python -u scripts/run_tier3_elite_suite.py
```

Both suites run deterministically on CPU under `SEED_MASTER = 20261227` (fetching public upstream human foraging CSVs on demand into `~/.cache/neuroethology_foraging`, or `GENESIS_FORAGING_CACHE`).

---

## Full Reproduction

### Re-render Figures from Frozen `data/`

```bash
python scripts/render_biorxiv_figures_en.py
python scripts/gpu_mechanistic_validation_suite.py --replot-only
python scripts/empirical_human_foraging_benchmark.py --replot-only
```

### Re-run All Simulations from Scratch

**Linux / macOS (`bash`):**
```bash
export GENESIS_PAPER_OUT_DIR="./outputs"
python -u scripts/gpu_multiscale_neuro_engine.py
python -u scripts/gpu_retention_survival_module.py
python -u scripts/gpu_closedloop_anderson_validation.py
python -u scripts/gpu_mechanistic_validation_suite.py
python -u scripts/empirical_human_foraging_benchmark.py
```

**Windows (`PowerShell`):**
```powershell
$env:GENESIS_PAPER_OUT_DIR = ".\outputs"
python -u scripts\gpu_multiscale_neuro_engine.py
python -u scripts\gpu_retention_survival_module.py
python -u scripts\gpu_closedloop_anderson_validation.py
python -u scripts\gpu_mechanistic_validation_suite.py
python -u scripts\empirical_human_foraging_benchmark.py
```

---

## Versioning & Citation

Releases follow semantic versioning (`v1.0.0`, `v1.0.1`, ...), with each GitHub release automatically archived on **Zenodo** (immutable **Version DOI** + rolling **Concept DOI**). Machine-readable citation details are provided in [`CITATION.cff`](CITATION.cff) and [`.zenodo.json`](.zenodo.json).

- **Authors:** Matheus Pavan Penaquine Ferracioli ([ORCID 0009-0006-4123-3419](https://orcid.org/0009-0006-4123-3419)) and Davi Augusto Portela Silva ([ORCID 0009-0004-8787-1227](https://orcid.org/0009-0004-8787-1227)) — co-first authors.
- **License:** [MIT License](LICENSE).
- **Funding & Operational Support:** D Leone Solutions (no role in study design, execution, analysis, or interpretation).
