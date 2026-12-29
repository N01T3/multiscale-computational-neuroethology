"""
Retrospective Empirical Benchmark on Open Human Patch-Foraging Cohorts
======================================================================
Tests two core behavioral/theoretical predictions of Pavan & Portela's
multi-scale computational neuroethology framework against real human
trial-by-trial patch-leaving data (N = 68 participants, 5,611 trials):

  1. Le Heron et al. (2020), J. Neurosci. 40(27):5273-5282 (N = 39, 2,022 trials)
  2. Contreras-Huerta et al. (2024), Sci. Rep. 14:26845 (N = 29, 3,589 self trials)
  Curated openly by Scholey, Apps, & Humphries (2026), Commun. Psychol.

Audit-hardened design (strictly leak-free 5-fold subject-grouped CV):
  - Compares 5 discrete-time (1 s) survival hazard models:
      M0_const_null   (1p): constant hazard
      M4_stationary   (3p): patch yield + background richness (no depletion)
      M_time_linear   (4p): non-AIF time-varying rival (patch + env + t/T_max)
      M1_AIF_deltaG   (2p): reduced 2-state pragmatic-KL Active Inference Delta G(t)
      M1_AIF_full     (3p): Active Inference Delta G(t) + linear t/T_max
    Note: under fixed observation precision a_diag = 0.88, epistemic ambiguity H_A
    cancels identically in Delta G(t), isolating pragmatic depleting-patch risk.
  - Fold-uniform out-of-sample survival curves S_f(t) averaged across the 5 folds.
  - Leak-free Anderson (1955) 5-fold CV: per-cell standardization (mean, SD) is
    estimated strictly on training subjects inside each fold and applied to held-out
    test subjects. Exact excess kurtosis & skewness are computed via scipy.stats.

Raw CSV files are fetched on demand from upstream GitHub URLs (never redistributed
inside this MIT software package); only derived aggregate metrics are frozen in
`data/empirical_human_foraging_results.json`.

Usage:
  python scripts/empirical_human_foraging_benchmark.py
  python scripts/empirical_human_foraging_benchmark.py --replot-only
"""

import argparse
import csv
import io
import json
import math
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
JSON_OUT = DATA_DIR / "empirical_human_foraging_results.json"

UPSTREAM_URLS = {
    "leheron_2020": (
        "https://raw.githubusercontent.com/Humphries-Lab/Foraging-variability/"
        "main/data/experiment_data/leheron/leheron_trialbytrial.csv"
    ),
    "contrerashuerta_2024": (
        "https://raw.githubusercontent.com/Humphries-Lab/Foraging-variability/"
        "main/data/experiment_data/contrerashuerta/contrerashuerta_trialbytrial.csv"
    ),
}

SEED_CV = 20261227


def fetch_csv_rows(url: str, cache_path: Path | None = None):
    if cache_path is not None and cache_path.exists():
        txt = cache_path.read_text(encoding="utf-8-sig")
    else:
        req = urllib.request.Request(url, headers={"User-Agent": "PavanPortelaRepro/1.0"})
        with urllib.request.urlopen(req, timeout=25) as resp:
            txt = resp.read().decode("utf-8-sig")
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(txt, encoding="utf-8")
    return list(csv.DictReader(io.StringIO(txt)))


def compute_delta_G(t_arr: np.ndarray, p_arr: np.ndarray, e_arr: np.ndarray, kappa: float = 0.065) -> np.ndarray:
    """Reduced 2-state pragmatic-KL Active Inference B(pi) contrast Delta G(t).

    Models exponential patch depletion r_stay(t) = clip((0.35 + 0.45*p)*exp(-kappa*(t-1)), 0.02, 0.98)
    against background outside option r_out (0.34 in rich env, 0.22 in poor env),
    preference prior softmax([2.2, 0.0]), and fixed precision a_diag = 0.88.
    Because a_diag is constant across both policies, epistemic ambiguity H_A cancels
    identically in Delta G = G(engage, t) - G(withdraw), isolating pragmatic risk.
    """
    r_stay = np.clip((0.35 + 0.45 * p_arr) * np.exp(-kappa * (t_arr - 1.0)), 0.02, 0.98)
    r_out = np.where(e_arr > 0.5, 0.22, 0.34)
    p_pref = np.array([math.exp(2.2), 1.0], dtype=float)
    p_pref /= p_pref.sum()
    a_diag = 0.88

    def kl_risk(r):
        q_o1 = a_diag * r + (1.0 - a_diag) * (1.0 - r)
        q_o0 = 1.0 - q_o1
        return (
            q_o1 * np.log(np.clip(q_o1, 1e-12, 1.0) / p_pref[0])
            + q_o0 * np.log(np.clip(q_o0, 1e-12, 1.0) / p_pref[1])
        )

    return kl_risk(r_stay) - kl_risk(r_out)


def fit_logit(X_tr: np.ndarray, y_tr: np.ndarray) -> np.ndarray:
    def nll(w):
        z = np.clip(X_tr @ w, -30.0, 30.0)
        return float(np.sum(np.logaddexp(0.0, z) - y_tr * z) + 1e-4 * np.sum(w[1:] ** 2))

    def grad(w):
        z = np.clip(X_tr @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        g = X_tr.T @ (p - y_tr)
        g[1:] += 2e-4 * w[1:]
        return g

    res = optimize.minimize(nll, np.zeros(X_tr.shape[1]), jac=grad, method="BFGS")
    return res.x


def eval_nll(X_te: np.ndarray, y_te: np.ndarray, w: np.ndarray) -> float:
    z = np.clip(X_te @ w, -30.0, 30.0)
    return float(np.sum(np.logaddexp(0.0, z) - y_te * z))


def analyze_cohort(cohort_key: str, label: str, rows: list[dict], self_only: bool = False) -> dict:
    if self_only:
        rows = [r for r in rows if r.get("ben", "").strip() == "1"]

    data = []
    for r in rows:
        lt_s = r["leaveT"].strip()
        if lt_s in ("", "NaN", "NA"):
            continue
        data.append((int(float(r["sub"])), int(float(r["patch"])), int(float(r["env"])), float(lt_s)))

    subs = sorted(set(x[0] for x in data))
    patches = sorted(set(x[1] for x in data))
    envs = sorted(set(x[2] for x in data))
    p_min, p_max = min(patches), max(patches)
    max_t = int(math.ceil(max(x[3] for x in data)))

    # Discrete-time survival expansion (1 s bins)
    X_sub, X_t, X_p, X_e, Y = [], [], [], [], []
    for sub, p, e, lt in data:
        k = max(1, int(math.ceil(lt)))
        p_norm = (p - p_min) / max(1, (p_max - p_min))
        e_poor = 1.0 if e == 2 else 0.0
        for t in range(1, k + 1):
            X_sub.append(sub)
            X_t.append(t)
            X_p.append(p_norm)
            X_e.append(e_poor)
            Y.append(1.0 if t == k else 0.0)

    X_sub = np.array(X_sub)
    X_t = np.array(X_t, dtype=float)
    X_p = np.array(X_p, dtype=float)
    X_e = np.array(X_e, dtype=float)
    Y = np.array(Y, dtype=float)
    ones = np.ones((len(Y), 1))
    dG = compute_delta_G(X_t, X_p, X_e)
    t_norm = X_t / max_t

    model_mats = {
        "M0_const_null": ones,
        "M4_stationary": np.column_stack([ones, X_p, X_e]),
        "M_time_linear": np.column_stack([ones, X_p, X_e, t_norm]),
        "M1_AIF_deltaG": np.column_stack([ones, dG]),
        "M1_AIF_full": np.column_stack([ones, dG, t_norm]),
    }

    # 5-fold subject-grouped cross-validation (strictly leak-free)
    rng = np.random.default_rng(SEED_CV)
    folds = np.array_split(rng.permutation(subs), 5)

    model_results = {}
    fold_weights = {k: [] for k in model_mats}
    for mname, Xm in model_mats.items():
        cv_nll = 0.0
        for fsubs in folds:
            te = np.isin(X_sub, fsubs)
            tr = ~te
            w = fit_logit(Xm[tr], Y[tr])
            fold_weights[mname].append(w)
            cv_nll += eval_nll(Xm[te], Y[te], w)
        w_full = fit_logit(Xm, Y)
        full_nll = eval_nll(Xm, Y, w_full)
        bic = 2.0 * full_nll + Xm.shape[1] * math.log(len(Y))
        model_results[mname] = {
            "n_params": int(Xm.shape[1]),
            "cv_nll": round(cv_nll, 2),
            "full_nll": round(full_nll, 2),
            "bic": round(bic, 2),
            "weights": [round(float(v), 4) for v in w_full],
        }

    # Fold-uniform out-of-sample survival curves S_f(t) = prod(1 - h_f(t)) averaged over folds
    curves = {}
    emp_all, m4_all, mtime_all, m1dg_all, m1full_all = [], [], [], [], []
    for e in envs:
        for p in patches:
            lts_cell = np.array([x[3] for x in data if x[1] == p and x[2] == e])
            t_cap = int(np.percentile(lts_cell, 95))
            ts = np.arange(1, t_cap + 1, dtype=float)
            s_emp = np.array([np.mean(lts_cell > t) for t in ts])
            p_norm = (p - p_min) / max(1, (p_max - p_min))
            e_poor = 1.0 if e == 2 else 0.0
            dg_ts = compute_delta_G(ts, np.full_like(ts, p_norm), np.full_like(ts, e_poor))
            tn_ts = ts / max_t
            o_ts = np.ones_like(ts)

            X_cell = {
                "M4_stationary": np.column_stack([o_ts, np.full_like(ts, p_norm), np.full_like(ts, e_poor)]),
                "M_time_linear": np.column_stack([o_ts, np.full_like(ts, p_norm), np.full_like(ts, e_poor), tn_ts]),
                "M1_AIF_deltaG": np.column_stack([o_ts, dg_ts]),
                "M1_AIF_full": np.column_stack([o_ts, dg_ts, tn_ts]),
            }

            def fold_avg_surv(mkey):
                s_folds = []
                for w in fold_weights[mkey]:
                    h = 1.0 / (1.0 + np.exp(-np.clip(X_cell[mkey] @ w, -30.0, 30.0)))
                    s_folds.append(np.cumprod(1.0 - h))
                return np.mean(s_folds, axis=0)

            s_m4 = fold_avg_surv("M4_stationary")
            s_mt = fold_avg_surv("M_time_linear")
            s_dg = fold_avg_surv("M1_AIF_deltaG")
            s_fu = fold_avg_surv("M1_AIF_full")

            emp_all.extend(s_emp.tolist())
            m4_all.extend(s_m4.tolist())
            mtime_all.extend(s_mt.tolist())
            m1dg_all.extend(s_dg.tolist())
            m1full_all.extend(s_fu.tolist())
            curves[f"env{e}_patch{p}"] = {
                "n_trials": int(len(lts_cell)),
                "mean_leaveT_s": round(float(lts_cell.mean()), 2),
                "median_leaveT_s": round(float(np.median(lts_cell)), 2),
                "t_s": [int(t) for t in ts],
                "s_emp": [round(float(v), 4) for v in s_emp],
                "s_m4_oof": [round(float(v), 4) for v in s_m4],
                "s_mtime_oof": [round(float(v), 4) for v in s_mt],
                "s_m1_dg_oof": [round(float(v), 4) for v in s_dg],
                "s_m1_full_oof": [round(float(v), 4) for v in s_fu],
            }

    emp_all = np.array(emp_all)

    def r2(pred):
        pred = np.array(pred)
        return float(1.0 - np.sum((emp_all - pred) ** 2) / np.sum((emp_all - emp_all.mean()) ** 2))

    # Full-cohort descriptive distribution check for Anderson's Theorem (1955)
    full_cell_stats = {}
    for e in envs:
        for p in patches:
            vals = np.array([x[3] for x in data if x[1] == p and x[2] == e])
            full_cell_stats[(e, p)] = (float(vals.mean()), float(vals.std(ddof=1)))

    thetas_full, deltas_full = [], []
    for s in subs:
        zvals = [(x[3] - full_cell_stats[(x[2], x[1])][0]) / full_cell_stats[(x[2], x[1])][1] for x in data if x[0] == s]
        thetas_full.append(float(np.mean(zvals)))
        deltas_full.append(float(np.std(zvals, ddof=1)))
    thetas_full = np.array(thetas_full)
    deltas_full = np.array(deltas_full)

    shapiro_w, shapiro_p = stats.shapiro(thetas_full)
    excess_kurtosis = float(stats.kurtosis(thetas_full, fisher=True))
    skewness = float(stats.skew(thetas_full))
    sigma_theta = float(np.std(thetas_full, ddof=1))
    anderson_analytical = float(np.mean([math.erf(d / (math.sqrt(2.0) * sigma_theta)) for d in deltas_full]) * 100.0)

    grid = np.linspace(-2.5, 2.5, 501)
    cov_grid = [float(np.mean(np.abs(th - thetas_full) <= deltas_full) * 100.0) for th in grid]
    best_idx = int(np.argmax(cov_grid))
    emp_max_fixed = cov_grid[best_idx]
    best_theta = float(grid[best_idx])

    # Strictly leak-free 5-fold subject-grouped CV: cell_stats fit ONLY on tr_subs inside each fold!
    m_hits = {1: np.zeros(len(subs), dtype=int), 2: np.zeros(len(subs), dtype=int), 3: np.zeros(len(subs), dtype=int)}
    sub_to_idx = {s: idx for idx, s in enumerate(subs)}
    for fsubs in folds:
        te_set = set(int(s) for s in fsubs)
        tr_rows = [x for x in data if x[0] not in te_set]
        tr_cell_stats = {}
        for e in envs:
            for p in patches:
                vals = np.array([x[3] for x in tr_rows if x[1] == p and x[2] == e])
                tr_cell_stats[(e, p)] = (float(vals.mean()), float(vals.std(ddof=1)))

        tr_thetas = []
        for s in subs:
            if s not in te_set:
                zvals = [(x[3] - tr_cell_stats[(x[2], x[1])][0]) / tr_cell_stats[(x[2], x[1])][1] for x in data if x[0] == s]
                tr_thetas.append(float(np.mean(zvals)))
        tr_thetas = np.array(tr_thetas)
        mu_tr = float(np.mean(tr_thetas))
        sd_tr = float(np.std(tr_thetas, ddof=1))

        centers_map = {
            1: np.array([mu_tr]),
            2: np.array([mu_tr - 0.95 * sd_tr, mu_tr + 0.95 * sd_tr]),
            3: np.array([mu_tr - 1.35 * sd_tr, mu_tr, mu_tr + 1.35 * sd_tr]),
        }
        for s in te_set:
            zvals = [(x[3] - tr_cell_stats[(x[2], x[1])][0]) / tr_cell_stats[(x[2], x[1])][1] for x in data if x[0] == s]
            th_s = float(np.mean(zvals))
            dl_s = float(np.std(zvals, ddof=1))
            idx = sub_to_idx[s]
            for m, centers in centers_map.items():
                m_hits[m][idx] = int(np.min(np.abs(th_s - centers)) <= dl_s)

    # Exact binomial sign test for nested M=3 vs M=1 (c_10 = 0 holds identically because c1 is a subset of c3)
    b_01 = int(np.sum((m_hits[1] == 0) & (m_hits[3] == 1)))
    c_10 = int(np.sum((m_hits[1] == 1) & (m_hits[3] == 0)))
    mcnemar_p = float(stats.binomtest(min(b_01, c_10), n=max(1, b_01 + c_10), p=0.5).pvalue) if (b_01 + c_10) > 0 else 1.0

    # Non-nested M=2 vs M=1 paired counts
    m2_b01 = int(np.sum((m_hits[1] == 0) & (m_hits[2] == 1)))
    m2_c10 = int(np.sum((m_hits[1] == 1) & (m_hits[2] == 0)))
    m2_p = float(stats.binomtest(min(m2_b01, m2_c10), n=max(1, m2_b01 + m2_c10), p=0.5).pvalue) if (m2_b01 + m2_c10) > 0 else 1.0

    return {
        "cohort": cohort_key,
        "label": label,
        "n_subjects": len(subs),
        "n_trials": len(data),
        "n_person_seconds": int(len(Y)),
        "mean_leaveT_s": round(float(np.mean([x[3] for x in data])), 2),
        "sd_leaveT_s": round(float(np.std([x[3] for x in data], ddof=1)), 2),
        "models_5fold_cv": model_results,
        "delta_cv_nll_m1dg_vs_m4": round(model_results["M1_AIF_deltaG"]["cv_nll"] - model_results["M4_stationary"]["cv_nll"], 2),
        "delta_cv_nll_m1full_vs_m4": round(model_results["M1_AIF_full"]["cv_nll"] - model_results["M4_stationary"]["cv_nll"], 2),
        "delta_cv_nll_m1dg_vs_mtime": round(model_results["M1_AIF_deltaG"]["cv_nll"] - model_results["M_time_linear"]["cv_nll"], 2),
        "delta_cv_nll_m1full_vs_mtime": round(model_results["M1_AIF_full"]["cv_nll"] - model_results["M_time_linear"]["cv_nll"], 2),
        "delta_bic_m1dg_vs_m4": round(model_results["M1_AIF_deltaG"]["bic"] - model_results["M4_stationary"]["bic"], 2),
        "delta_bic_m1full_vs_m4": round(model_results["M1_AIF_full"]["bic"] - model_results["M4_stationary"]["bic"], 2),
        "delta_bic_m1dg_vs_mtime": round(model_results["M1_AIF_deltaG"]["bic"] - model_results["M_time_linear"]["bic"], 2),
        "delta_bic_m1full_vs_mtime": round(model_results["M1_AIF_full"]["bic"] - model_results["M_time_linear"]["bic"], 2),
        "oof_survival_r2": {
            "M4_stationary": round(r2(m4_all), 4),
            "M_time_linear": round(r2(mtime_all), 4),
            "M1_AIF_deltaG": round(r2(m1dg_all), 4),
            "M1_AIF_full": round(r2(m1full_all), 4),
        },
        "anderson_empirical_humans": {
            "sigma_theta": round(sigma_theta, 3),
            "mean_delta_i": round(float(deltas_full.mean()), 3),
            "delta_over_sigma": round(float(deltas_full.mean() / sigma_theta), 3),
            "shapiro_w": round(float(shapiro_w), 4),
            "shapiro_p": round(float(shapiro_p), 4),
            "skewness": round(skewness, 3),
            "excess_kurtosis": round(excess_kurtosis, 3),
            "analytical_gaussian_ceiling_pct": round(anderson_analytical, 2),
            "empirical_max_fixed_pct": round(emp_max_fixed, 2),
            "empirical_best_theta": round(best_theta, 3),
            "cv5_leakfree_m1_fixed_pct": round(float(np.mean(m_hits[1]) * 100.0), 2),
            "cv5_leakfree_m2_adaptive_pct": round(float(np.mean(m_hits[2]) * 100.0), 2),
            "cv5_leakfree_m3_adaptive_pct": round(float(np.mean(m_hits[3]) * 100.0), 2),
            "cv5_m1_hits": int(np.sum(m_hits[1])),
            "cv5_m2_hits": int(np.sum(m_hits[2])),
            "cv5_m3_hits": int(np.sum(m_hits[3])),
            "m3_vs_m1_nested_b01": b_01,
            "m3_vs_m1_nested_c10": c_10,
            "m3_vs_m1_exact_sign_p": mcnemar_p,
            "m2_vs_m1_nonnested_b01": m2_b01,
            "m2_vs_m1_nonnested_c10": m2_c10,
            "m2_vs_m1_mcnemar_p": m2_p,
        },
        "survival_curves": curves,
    }


def render_figure(results: dict, out_path: Path, lang: str = "en"):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.6,
        "axes.titlesize": 9.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.6,
        "legend.fontsize": 7.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.75), dpi=300)
    fig.patch.set_facecolor("white")

    navy = "#0F2942"
    teal = "#0B6E69"
    amber = "#D97706"
    crimson = "#991B1B"
    slate = "#64748B"
    indigo = "#4F46E5"

    lh = results["cohorts"]["leheron_2020"]
    ch = results["cohorts"]["contrerashuerta_2024"]
    pooled = results["pooled_anderson_n68"]

    # Panel A: Empirical Kaplan-Meier vs Fold-Uniform OOF Active Inference (M1-DeltaG) vs Stationary (M4)
    ax = axes[0]
    c_low = lh["survival_curves"]["env1_patch1"]
    c_hi = lh["survival_curves"]["env2_patch3"]
    ax.plot(c_low["t_s"], c_low["s_emp"], color=crimson, lw=2.3,
            label=("Empirical (Rich/Low)" if lang == "en" else "Empírico (Rico/Baixo)"))
    ax.plot(c_low["t_s"], c_low["s_m1_dg_oof"], color=crimson, lw=1.6, ls="--",
            label=("M1-ΔG (2p) OOF" if lang == "en" else "M1-ΔG (2p) OOF"))
    ax.plot(c_low["t_s"], c_low["s_m4_oof"], color=crimson, lw=1.2, ls=":", alpha=0.75,
            label=("M4 Stat. (3p) OOF" if lang == "en" else "M4 Estac. (3p) OOF"))

    ax.plot(c_hi["t_s"], c_hi["s_emp"], color=teal, lw=2.3,
            label=("Empirical (Poor/High)" if lang == "en" else "Empírico (Pobre/Alto)"))
    ax.plot(c_hi["t_s"], c_hi["s_m1_dg_oof"], color=teal, lw=1.6, ls="--",
            label=("M1-ΔG (2p) OOF" if lang == "en" else "M1-ΔG (2p) OOF"))
    ax.plot(c_hi["t_s"], c_hi["s_m4_oof"], color=teal, lw=1.2, ls=":", alpha=0.75,
            label=("M4 Stat. (3p) OOF" if lang == "en" else "M4 Estac. (3p) OOF"))

    ax.set_title(
        "A. Human Patch Survival: Le Heron et al. (N=39)" if lang == "en"
        else "A. Sobrevivência Humana: Le Heron et al. (N=39)",
        color=navy, pad=8,
    )
    ax.set_xlabel("Patch Residence Time (s)" if lang == "en" else "Tempo na Mancha (s)")
    ax.set_ylabel("Survival Probability S(t)" if lang == "en" else "Probabilidade de Permanência S(t)")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(alpha=0.22, lw=0.6)
    ax.legend(loc="upper right", frameon=True, framealpha=0.93, ncol=1, fontsize=6.9)
    r2_txt = (
        f"OOF R² (6 cells):\nM1-ΔG (2p) = {lh['oof_survival_r2']['M1_AIF_deltaG']:.3f}\n"
        f"M-Time (4p) = {lh['oof_survival_r2']['M_time_linear']:.3f}\n"
        f"M4 Stat. (3p) = {lh['oof_survival_r2']['M4_stationary']:.3f}"
        if lang == "en" else
        f"R² OOF (6 células):\nM1-ΔG (2p) = {lh['oof_survival_r2']['M1_AIF_deltaG']:.3f}\n"
        f"M-Tempo (4p) = {lh['oof_survival_r2']['M_time_linear']:.3f}\n"
        f"M4 Estac. (3p) = {lh['oof_survival_r2']['M4_stationary']:.3f}"
    )
    ax.text(0.04, 0.05, r2_txt, transform=ax.transAxes, fontsize=7.0,
            bbox=dict(boxstyle="round,pad=0.32", fc="#F8FAFC", ec="#CBD5E1"))

    # Panel B: 5-Fold Subject-Grouped CV across 4 models (incl. non-AIF 4p M-Time baseline!)
    ax = axes[1]
    labels_b = (
        ["Le Heron 2020\n(N=39, 2,022 tr.)", "Contreras-Huerta 2024\n(N=29, 3,589 tr.)"]
        if lang == "en" else
        ["Le Heron 2020\n(N=39; 2.022 ens.)", "Contreras-Huerta 2024\n(N=29; 3.589 ens.)"]
    )
    x = np.arange(2)
    w = 0.19
    r2_m4 = [lh["oof_survival_r2"]["M4_stationary"], ch["oof_survival_r2"]["M4_stationary"]]
    r2_mt = [lh["oof_survival_r2"]["M_time_linear"], ch["oof_survival_r2"]["M_time_linear"]]
    r2_dg = [lh["oof_survival_r2"]["M1_AIF_deltaG"], ch["oof_survival_r2"]["M1_AIF_deltaG"]]
    r2_fu = [lh["oof_survival_r2"]["M1_AIF_full"], ch["oof_survival_r2"]["M1_AIF_full"]]

    b1 = ax.bar(x - 1.5 * w, r2_m4, width=w, color=slate, label=("M4 Stat. (3p)" if lang == "en" else "M4 Estac. (3p)"))
    b2 = ax.bar(x - 0.5 * w, r2_mt, width=w, color=indigo, label=("M-Time (4p)" if lang == "en" else "M-Tempo (4p)"))
    b3 = ax.bar(x + 0.5 * w, r2_dg, width=w, color=teal, label=("M1-ΔG (2p)" if lang == "en" else "M1-ΔG (2p)"))
    b4 = ax.bar(x + 1.5 * w, r2_fu, width=w, color=navy, label=("M1-Full (3p)" if lang == "en" else "M1-Comp. (3p)"))

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            val = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.010, f"{val:.2f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels_b)
    ax.set_ylim(0.55, 1.22)
    ax.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_ylabel("Out-of-Sample Survival R² (5-Fold CV)" if lang == "en" else "R² de Sobrevivência OOF (CV 5 Part.)")
    ax.set_title(
        "B. Subject-Grouped 5-Fold CV (N=68 Humans)" if lang == "en"
        else "B. Validação Cruzada por Sujeito (N=68 Humanos)",
        color=navy, pad=8,
    )
    ax.grid(axis="y", alpha=0.22, lw=0.6)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, ncol=2, fontsize=6.5)
    dnll_txt = (
        f"ΔCV-NLL vs M4 / M-Time:\nLH M1-ΔG: {lh['delta_cv_nll_m1dg_vs_m4']:.0f} / {lh['delta_cv_nll_m1dg_vs_mtime']:+.1f}\n"
        f"CH M1-Full: {ch['delta_cv_nll_m1full_vs_m4']:.0f} / {ch['delta_cv_nll_m1full_vs_mtime']:+.1f}"
        if lang == "en" else
        f"ΔNLL-CV vs M4 / M-Tempo:\nLH M1-ΔG: {lh['delta_cv_nll_m1dg_vs_m4']:.0f} / {lh['delta_cv_nll_m1dg_vs_mtime']:+.1f}\n"
        f"CH M1-Comp.: {ch['delta_cv_nll_m1full_vs_m4']:.0f} / {ch['delta_cv_nll_m1full_vs_mtime']:+.1f}"
    )
    ax.text(0.03, 0.97, dnll_txt, transform=ax.transAxes, va="top", fontsize=6.6,
            bbox=dict(boxstyle="round,pad=0.30", fc="#F0FDFA", ec=teal, lw=0.7))

    # Panel C: Leak-Free Empirical Anderson's Theorem Test on REAL Humans (M=1 vs M=2 vs M=3)
    ax = axes[2]
    cats = (
        ["Le Heron\n(N=39)", "Contreras-H.\n(N=29)", "Pooled Humans\n(N=68)"]
        if lang == "en" else
        ["Le Heron\n(N=39)", "Contreras-H.\n(N=29)", "Consolidado\n(N=68)"]
    )
    xc = np.arange(3)
    wc = 0.25
    m1_v = [lh["anderson_empirical_humans"]["cv5_leakfree_m1_fixed_pct"], ch["anderson_empirical_humans"]["cv5_leakfree_m1_fixed_pct"], pooled["cv5_leakfree_m1_fixed_pct"]]
    m2_v = [lh["anderson_empirical_humans"]["cv5_leakfree_m2_adaptive_pct"], ch["anderson_empirical_humans"]["cv5_leakfree_m2_adaptive_pct"], pooled["cv5_leakfree_m2_adaptive_pct"]]
    m3_v = [lh["anderson_empirical_humans"]["cv5_leakfree_m3_adaptive_pct"], ch["anderson_empirical_humans"]["cv5_leakfree_m3_adaptive_pct"], pooled["cv5_leakfree_m3_adaptive_pct"]]

    c1 = ax.bar(xc - wc, m1_v, width=wc, color=crimson, alpha=0.88, label=("Fixed M=1 (CV)" if lang == "en" else "Fixo M=1 (CV)"))
    c2 = ax.bar(xc, m2_v, width=wc, color=amber, alpha=0.90, label=("2 Profiles (CV)" if lang == "en" else "2 Perfis (CV)"))
    c3 = ax.bar(xc + wc, m3_v, width=wc, color=teal, alpha=0.95, label=("3 Profiles (CV)" if lang == "en" else "3 Perfis (CV)"))

    for bars in (c1, c2, c3):
        for bar in bars:
            val = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, val + 1.4, f"{val:.1f}%", ha="center", va="bottom", fontsize=6.9, fontweight="bold")

    ax.set_xticks(xc)
    ax.set_xticklabels(cats)
    ax.set_ylim(0, 126)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Leak-Free OOF Human Coverage (%)" if lang == "en" else "Cobertura Humana OOF sem Vazamento (%)")
    ax.set_title(
        "C. Empirical Anderson Ceiling on Real Humans" if lang == "en"
        else "C. Teto de Anderson Empírico em Humanos Reais",
        color=navy, pad=8,
    )
    ax.grid(axis="y", alpha=0.22, lw=0.6)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.9)
    p_str = f"{pooled['m3_vs_m1_exact_sign_p']:.2e}"
    note_c = (
        f"Pooled M=3 vs M=1 (nested):\n{pooled['cv5_leakfree_m1_fixed_pct']:.1f}% → {pooled['cv5_leakfree_m3_adaptive_pct']:.1f}%\nSign test p = {p_str}"
        if lang == "en" else
        f"Consolidado M=3 vs M=1:\n{pooled['cv5_leakfree_m1_fixed_pct']:.1f}% → {pooled['cv5_leakfree_m3_adaptive_pct']:.1f}%\nTeste de sinais p = {p_str}"
    )
    ax.text(0.03, 0.97, note_c, transform=ax.transAxes, va="top", fontsize=6.8,
            bbox=dict(boxstyle="round,pad=0.30", fc="#FEF2F2", ec=crimson, lw=0.7))

    fig.tight_layout(w_pad=2.1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replot-only", action="store_true")
    parser.add_argument("--en-fig", type=str, default=str(ROOT / "outputs" / "fig7_empirical_human_foraging_benchmark.png"))
    parser.add_argument("--pt-fig", type=str, default=None)
    args = parser.parse_args()

    if args.replot_only and JSON_OUT.exists():
        results = json.loads(JSON_OUT.read_text(encoding="utf-8"))
    else:
        cache_dir = ROOT / "outputs" / "external_cache"
        lh_rows = fetch_csv_rows(UPSTREAM_URLS["leheron_2020"], cache_dir / "leheron_trialbytrial.csv")
        ch_rows = fetch_csv_rows(UPSTREAM_URLS["contrerashuerta_2024"], cache_dir / "contrerashuerta_trialbytrial.csv")

        lh_res = analyze_cohort("leheron_2020", "Le Heron et al. (2020), J. Neurosci.", lh_rows, self_only=False)
        ch_res = analyze_cohort("contrerashuerta_2024", "Contreras-Huerta et al. (2024), Sci. Rep.", ch_rows, self_only=True)

        n_tot = lh_res["n_subjects"] + ch_res["n_subjects"]
        m1_tot = lh_res["anderson_empirical_humans"]["cv5_m1_hits"] + ch_res["anderson_empirical_humans"]["cv5_m1_hits"]
        m2_tot = lh_res["anderson_empirical_humans"]["cv5_m2_hits"] + ch_res["anderson_empirical_humans"]["cv5_m2_hits"]
        m3_tot = lh_res["anderson_empirical_humans"]["cv5_m3_hits"] + ch_res["anderson_empirical_humans"]["cv5_m3_hits"]
        b01_tot = lh_res["anderson_empirical_humans"]["m3_vs_m1_nested_b01"] + ch_res["anderson_empirical_humans"]["m3_vs_m1_nested_b01"]
        c10_tot = lh_res["anderson_empirical_humans"]["m3_vs_m1_nested_c10"] + ch_res["anderson_empirical_humans"]["m3_vs_m1_nested_c10"]
        p_pooled = float(stats.binomtest(min(b01_tot, c10_tot), n=max(1, b01_tot + c10_tot), p=0.5).pvalue)

        m2_b01 = lh_res["anderson_empirical_humans"]["m2_vs_m1_nonnested_b01"] + ch_res["anderson_empirical_humans"]["m2_vs_m1_nonnested_b01"]
        m2_c10 = lh_res["anderson_empirical_humans"]["m2_vs_m1_nonnested_c10"] + ch_res["anderson_empirical_humans"]["m2_vs_m1_nonnested_c10"]
        p_m2 = float(stats.binomtest(min(m2_b01, m2_c10), n=max(1, m2_b01 + m2_c10), p=0.5).pvalue)

        results = {
            "meta": {
                "seed_cv": SEED_CV,
                "upstream_source": "Humphries-Lab/Foraging-variability (Scholey, Apps, & Humphries, 2026, Commun. Psychol.)",
                "total_real_humans": n_tot,
                "total_real_trials": lh_res["n_trials"] + ch_res["n_trials"],
                "leakfree_fold_standardization": True,
                "epistemic_ambiguity_cancels_under_fixed_precision": True,
                "note": "Raw CSV files are fetched on demand from upstream public URLs and not redistributed inside this MIT package.",
            },
            "cohorts": {
                "leheron_2020": lh_res,
                "contrerashuerta_2024": ch_res,
            },
            "pooled_anderson_n68": {
                "n_subjects": n_tot,
                "cv5_m1_hits": m1_tot,
                "cv5_m2_hits": m2_tot,
                "cv5_m3_hits": m3_tot,
                "cv5_leakfree_m1_fixed_pct": round(100.0 * m1_tot / n_tot, 2),
                "cv5_leakfree_m2_adaptive_pct": round(100.0 * m2_tot / n_tot, 2),
                "cv5_leakfree_m3_adaptive_pct": round(100.0 * m3_tot / n_tot, 2),
                "m3_vs_m1_nested_b01": b01_tot,
                "m3_vs_m1_nested_c10": c10_tot,
                "m3_vs_m1_exact_sign_p": p_pooled,
                "m2_vs_m1_nonnested_b01": m2_b01,
                "m2_vs_m1_nonnested_c10": m2_c10,
                "m2_vs_m1_mcnemar_p": p_m2,
            },
        }
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        JSON_OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")

    if args.en_fig:
        render_figure(results, Path(args.en_fig), lang="en")
    if args.pt_fig:
        render_figure(results, Path(args.pt_fig), lang="pt")

    p = results["pooled_anderson_n68"]
    print(f"[OK] Leak-free human foraging benchmark complete (N={results['meta']['total_real_humans']}, {results['meta']['total_real_trials']} trials).")
    for k, c in results["cohorts"].items():
        a = c["anderson_empirical_humans"]
        print(
            f"  {k}: R2 M4={c['oof_survival_r2']['M4_stationary']:.4f} | "
            f"M_time(4p)={c['oof_survival_r2']['M_time_linear']:.4f} | "
            f"M1_dG(2p)={c['oof_survival_r2']['M1_AIF_deltaG']:.4f} | "
            f"M1_full(3p)={c['oof_survival_r2']['M1_AIF_full']:.4f} | "
            f"CV_NLL M4={c['models_5fold_cv']['M4_stationary']['cv_nll']} "
            f"M_time={c['models_5fold_cv']['M_time_linear']['cv_nll']} "
            f"M1_dG={c['models_5fold_cv']['M1_AIF_deltaG']['cv_nll']} "
            f"M1_full={c['models_5fold_cv']['M1_AIF_full']['cv_nll']} | "
            f"BIC M4={c['models_5fold_cv']['M4_stationary']['bic']} "
            f"M_time={c['models_5fold_cv']['M_time_linear']['bic']} "
            f"M1_dG={c['models_5fold_cv']['M1_AIF_deltaG']['bic']} "
            f"M1_full={c['models_5fold_cv']['M1_AIF_full']['bic']}"
        )
        print(
            f"    Anderson ({k}): skew={a['skewness']}, kurt={a['excess_kurtosis']}, d/s={a['delta_over_sigma']}, "
            f"CV leakfree M1={a['cv5_leakfree_m1_fixed_pct']}% M2={a['cv5_leakfree_m2_adaptive_pct']}% M3={a['cv5_leakfree_m3_adaptive_pct']}% "
            f"(M3 sign p={a['m3_vs_m1_exact_sign_p']:.4g}; M2 nonnested b01={a['m2_vs_m1_nonnested_b01']} c10={a['m2_vs_m1_nonnested_c10']} p={a['m2_vs_m1_mcnemar_p']:.4g})"
        )
    print(
        f"  POOLED (N={p['n_subjects']}): M1={p['cv5_leakfree_m1_fixed_pct']}% ({p['cv5_m1_hits']}/{p['n_subjects']}) -> "
        f"M2={p['cv5_leakfree_m2_adaptive_pct']}% ({p['cv5_m2_hits']}/{p['n_subjects']}, b01={p['m2_vs_m1_nonnested_b01']}, c10={p['m2_vs_m1_nonnested_c10']}, p={p['m2_vs_m1_mcnemar_p']:.4g}) -> "
        f"M3={p['cv5_leakfree_m3_adaptive_pct']}% ({p['cv5_m3_hits']}/{p['n_subjects']}, nested b01={p['m3_vs_m1_nested_b01']}, p={p['m3_vs_m1_exact_sign_p']:.3e})"
    )


if __name__ == "__main__":
    main()
