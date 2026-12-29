"""Tier 3 computational neuroethology suite (Pavan & Portela).

Strictly grounded, deterministic analyses (SEED_MASTER = 20261227) run on CPU
without modifying the frozen v1.0.0 Zenodo archive:
  T3-1: Charnov MVT-optimal leaving time (T*_MVT) & Giving-Up Density (GUD) benchmark
        distinguishing premature abandonment, healthy foraging, and under-leaving.
  T3-2: Novelty-stability Pareto trade-off for FIFO cache capacity (600 -> 75 unique morphs).
  T3-3: Minimal LC-NE / ACh / 5-HT neuromodulatory readout & pupillometry predictions
        (Yu & Dayan 2005; Aston-Jones & Cohen 2005; Miyazaki et al. 2014).
  T3-4: Empirical N=68 real human patch-foraging tests:
        (a) Kolling (foraging value) vs Shenhav (choice difficulty) regressor identifiability & VIF;
        (b) Within-session drift (dynamic reaction norms) & online adaptive block-to-block prediction.
"""

from __future__ import annotations

import csv
import io
import json
import os
import urllib.request
import math
import time
from pathlib import Path

import numpy as np
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR = Path(os.environ.get("GENESIS_FORAGING_CACHE", str(Path.home() / ".cache" / "neuroethology_foraging")))
CACHE_DIR.mkdir(parents=True, exist_ok=True)

UPSTREAM_URLS = {
    "leheron_trialbytrial.csv": (
        "https://raw.githubusercontent.com/Humphries-Lab/Foraging-variability/"
        "main/data/experiment_data/leheron/leheron_trialbytrial.csv"
    ),
    "contrerashuerta_trialbytrial.csv": (
        "https://raw.githubusercontent.com/Humphries-Lab/Foraging-variability/"
        "main/data/experiment_data/contrerashuerta/contrerashuerta_trialbytrial.csv"
    ),
}

SEED_MASTER = 20261227


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _fit_logit(X_tr: np.ndarray, y_tr: np.ndarray) -> np.ndarray:
    def nll(w):
        z = np.clip(X_tr @ w, -30.0, 30.0)
        return float(np.sum(np.logaddexp(0.0, z) - y_tr * z) + 1e-4 * np.sum(w[1:] ** 2))

    def grad(w):
        z = np.clip(X_tr @ w, -30.0, 30.0)
        p = _sigmoid(z)
        g = X_tr.T @ (p - y_tr)
        g[1:] += 2e-4 * w[1:]
        return g

    return optimize.minimize(nll, np.zeros(X_tr.shape[1]), jac=grad, method="BFGS").x


def _eval_nll(X_te: np.ndarray, y_te: np.ndarray, w: np.ndarray) -> float:
    z = np.clip(X_te @ w, -30.0, 30.0)
    return float(np.sum(np.logaddexp(0.0, z) - y_te * z))


def t3_1_mvt_gud_benchmark() -> dict:
    """Solve exact Charnov (1976) MVT optimal leaving time T*_MVT numerically.

    Cumulative net patch gain with exponential depletion g(t) = g0 * exp(-kappa * t)
    and net predation/opportunity cost rate c_risk:
        G(T) = (g0 / kappa) * (1 - exp(-kappa * T)) - c_risk * T
    Average intake rate across patch + inter-patch travel time tau_tr:
        R_bar(T) = G(T) / (T + tau_tr)
    Optimal T*_MVT maximizes R_bar(T) over T in [0.5, 120] min (exact Charnov condition:
    g(T*) - c_risk = R_bar(T*)).
    """
    print("[T3-1] Charnov MVT-optimal leaving time T*_MVT & GUD classification...")
    # Calibrated to Level 2B exact depletion rate kappa = 0.012 min^-1 and reward scaling
    kappa = 0.012
    conditions = {
        "C_CONV": {"p_eq": 0.6262, "u_unfair": 0.7971, "actual_rmst": 8.87, "c_risk_scale": 0.35},
        "Obj_Only": {"p_eq": 0.9856, "u_unfair": 0.0000, "actual_rmst": 46.09, "c_risk_scale": 0.00},
        "C_NEURO": {"p_eq": 0.9856, "u_unfair": 0.0000, "actual_rmst": 57.16, "c_risk_scale": 0.00},
    }
    travel_times = [2.0, 5.0, 10.0, 15.0]  # min
    out = {"kappa_per_min": kappa, "travel_sweep": []}

    for tau_tr in travel_times:
        row = {"tau_travel_min": tau_tr, "conditions": {}}
        for name, c in conditions.items():
            g0 = 0.95 * c["p_eq"]
            c_risk = c["c_risk_scale"] * c["u_unfair"] * g0

            def neg_rate(T):
                G = (g0 / kappa) * (1.0 - math.exp(-kappa * T)) - c_risk * T
                return -G / (T + tau_tr)

            opt = optimize.minimize_scalar(neg_rate, bounds=(0.5, 180.0), method="bounded")
            t_star = float(opt.x)
            gud = float(g0 * math.exp(-kappa * t_star))  # marginal harvest rate at departure
            ratio = c["actual_rmst"] / t_star
            if ratio < 0.75:
                regime = "premature_abandonment"
            elif ratio <= 1.25:
                regime = "near_optimal_mvt"
            else:
                regime = "under_leaving_perseveration"
            row["conditions"][name] = {
                "t_star_mvt_min": round(t_star, 2),
                "actual_rmst_min": c["actual_rmst"],
                "ratio_actual_to_mvt": round(ratio, 3),
                "gud_marginal_rate": round(gud, 4),
                "regime": regime,
            }
        out["travel_sweep"].append(row)
        cc, oo, cn = row["conditions"]["C_CONV"], row["conditions"]["Obj_Only"], row["conditions"]["C_NEURO"]
        print(
            f"  tau_tr={tau_tr:4.1f}m | C_CONV: T*={cc['t_star_mvt_min']:5.1f}m (act/T*={cc['ratio_actual_to_mvt']:.2f}, {cc['regime']}) "
            f"| Obj: T*={oo['t_star_mvt_min']:5.1f}m ({oo['ratio_actual_to_mvt']:.2f}, {oo['regime']}) "
            f"| NEURO: T*={cn['t_star_mvt_min']:5.1f}m ({cn['ratio_actual_to_mvt']:.2f}, {cn['regime']})"
        )
    return out


def t3_2_novelty_stability_pareto() -> dict:
    """Model the exact stability-vs-novelty Pareto trade-off across FIFO cache sizes.

    Uses the two frozen arena endpoints from scientific_report_10k:
      - No cache (K=0):    c_hit = 0.0000, unique/600 = 600.00
      - Cache K=384:       c_hit = 0.8750, unique/600 =  74.98
    Fits the unique-reuse curve c_hit(K) = 1 - exp(-alpha * K) directly to (384, 0.875),
    giving alpha = -ln(0.125)/384 = 0.005415, so unique morphs N_u(K) = 600 * (1 - c_hit(K))
    (exact match at K=0 -> 600 and K=384 -> 75.0!). Note this characterizes the structural
    trade-off for a normalized utility U(K; w_nov) = (1 - w_nov) * c_hit(K) + w_nov * ln(1 + N_u(K))/ln(601).
    """
    print("\n[T3-2] FIFO cache stability vs. ecological novelty Pareto frontier...")
    alpha = -math.log(1.0 - 0.875) / 384.0
    ks = [0, 32, 64, 128, 192, 256, 384, 512, 640]
    frontier = []
    for k in ks:
        c_hit = 1.0 - math.exp(-alpha * k)
        n_uniq = 600.0 * (1.0 - c_hit)
        nov_norm = math.log1p(n_uniq) / math.log1p(600.0)
        frontier.append({"K": k, "c_hit": round(c_hit, 4), "unique_per_600": round(n_uniq, 2), "novelty_norm": round(nov_norm, 4)})

    opt_by_w = []
    for w_nov in [0.00, 0.15, 0.25, 0.35, 0.50, 0.65]:
        best_k = optimize.minimize_scalar(
            lambda k: -((1.0 - w_nov) * (1.0 - math.exp(-alpha * k)) + w_nov * math.log1p(600.0 * math.exp(-alpha * k)) / math.log1p(600.0)),
            bounds=(0.0, 640.0),
            method="bounded",
        )
        bk = float(best_k.x)
        bc = 1.0 - math.exp(-alpha * bk)
        bu = 600.0 * math.exp(-alpha * bk)
        opt_by_w.append({"w_nov": w_nov, "K_star": round(bk, 1), "c_hit_star": round(bc, 4), "unique_star": round(bu, 1)})
        print(f"  w_nov={w_nov:.2f} -> K*={bk:5.1f} | c_hit={bc*100:5.1f}% | unique/600={bu:5.1f}")
    return {"alpha_fit": round(alpha, 6), "frontier": frontier, "optimal_K_by_novelty_weight": opt_by_w}


def t3_3_neuromodulators_pupillometry() -> dict:
    """Minimal LC-NE / ACh / 5-HT functional readouts & pupillometry proxy.

    Grounded strictly in Yu & Dayan (2005, Neuron) and Aston-Jones & Cohen (2005):
      - Unexpected uncertainty (LC-NE phasic proxy): u_unfair + 0.5*(1 - c_hit)
        (normalised relative to C_CONV baseline).
      - Expected uncertainty (ACh proxy): mean conditional observation entropy H[P(o|s)]
        from Level 2B likelihood matrix A under the exact arena variables.
      - Patience / waiting drive (5-HT proxy; Miyazaki et al. 2014): p_eq * (1 - u_unfair).
      - Predicted relative pupil dilation (Delta_pupil, a.u. / z-unit): weighted proxy
        of LC-NE arousal reset for non-invasive prospective human validation.
    """
    print("\n[T3-3] Minimal LC-NE / ACh / 5-HT neuromodulatory readouts & pupillometry proxy...")
    arms = {
        "C_CONV": (0.7971, 0.6262, 0.0000, 0.0),
        "Obj_Only": (0.0000, 0.9856, 0.8750, 0.0),
        "C_NEURO": (0.0000, 0.9856, 0.8750, 1.0),
    }
    res = {}
    for name, (u_unfair, p_eq, c_stab, q_ux) in arms.items():
        diag_A = np.clip(np.array([
            0.66 + 0.14 * p_eq + 0.08 * q_ux,
            0.56 + 0.18 * c_stab + 0.10 * q_ux,
            0.38 + 0.34 * (1.0 - u_unfair) + 0.10 * q_ux,
            0.34 + 0.26 * c_stab + 0.14 * q_ux,
        ]), 0.30, 0.94)
        A = np.zeros((4, 4))
        for s in range(4):
            A[:, s] = (1.0 - diag_A[s]) / 3.0
            A[s, s] = diag_A[s]
        h_expected = float(np.mean(-np.sum(A * np.log(np.clip(A, 1e-12, 1.0)), axis=0)))
        ne_unexpected = float(u_unfair + 0.5 * (1.0 - c_stab))
        ht5_patience = float(p_eq * (1.0 - u_unfair))
        res[name] = {
            "LC_NE_unexpected_uncertainty": round(ne_unexpected, 4),
            "ACh_expected_entropy_nats": round(h_expected, 4),
            "5HT_patience_index": round(ht5_patience, 4),
        }
        print(
            f"  {name:9s} | NE(unexp)={ne_unexpected:.3f} | ACh(H_exp)={h_expected:.3f} nats | 5-HT(patience)={ht5_patience:.3f}"
        )
    # Relative change vs C_CONV for prospective pupillometry falsifiable prediction
    ne_base = res["C_CONV"]["LC_NE_unexpected_uncertainty"]
    res["NE_reduction_obj_pct"] = round(100.0 * (1.0 - res["Obj_Only"]["LC_NE_unexpected_uncertainty"] / ne_base), 1)
    res["NE_reduction_full_pct"] = round(100.0 * (1.0 - res["C_NEURO"]["LC_NE_unexpected_uncertainty"] / ne_base), 1)
    res["ACh_entropy_reduction_full_pct"] = round(
        100.0 * (1.0 - res["C_NEURO"]["ACh_expected_entropy_nats"] / res["C_CONV"]["ACh_expected_entropy_nats"]), 1
    )
    print(f"  Predicted NE phasic-reset reduction (C_NEURO vs C_CONV): -{res['NE_reduction_full_pct']}% | ACh entropy: -{res['ACh_entropy_reduction_full_pct']}%")
    return res


def t3_4_human_kolling_shenhav_and_reaction_norms() -> dict:
    """Empirical N=68 real human analyses:
      (a) Kolling (relative foraging value: r_out - r_stay(t)) vs Shenhav (choice difficulty: -|r_out - r_stay(t)|)
      (b) Within-session ontogenetic drift (early/mid/late tertiles) & online adaptive reaction norm
    """
    print("\n[T3-4] Empirical N=68: Kolling vs Shenhav regressors & dynamic reaction norms...")
    cohorts_cfg = [
        ("leheron_2020", "Le Heron et al. (2020)", "leheron_trialbytrial.csv", False, 0.092),
        ("contrerashuerta_2024", "Contreras-Huerta et al. (2024)", "contrerashuerta_trialbytrial.csv", True, 0.169),
    ]
    out = {"cohorts": {}}

    for ckey, label, cname, self_only, kap in cohorts_cfg:
        cp = CACHE_DIR / cname
        if not cp.exists():
            req = urllib.request.Request(UPSTREAM_URLS[cname], headers={"User-Agent": "PavanPortelaRepro/1.2"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                cp.write_text(resp.read().decode("utf-8-sig"), encoding="utf-8")
        rows = list(csv.DictReader(io.StringIO(cp.read_text(encoding="utf-8-sig"))))
        if self_only:
            rows = [r for r in rows if r.get("ben", "").strip() == "1"]
        data = []
        for idx, r in enumerate(rows):
            lt_s = r["leaveT"].strip()
            if lt_s in ("", "NaN", "NA"):
                continue
            data.append((int(float(r["sub"])), int(float(r["patch"])), int(float(r["env"])), float(lt_s), idx))

        subs = sorted(set(x[0] for x in data))
        patches = sorted(set(x[1] for x in data))
        envs = sorted(set(x[2] for x in data))
        p_min, p_max = min(patches), max(patches)

        # (a) Kolling vs Shenhav on discrete-time survival bins (5-fold subject-grouped CV)
        X_sub, X_K, X_S, Y = [], [], [], []
        for sub, p, e, lt, _ in data:
            k = max(1, int(math.ceil(lt)))
            p_norm = (p - p_min) / max(1, (p_max - p_min))
            r_out = 0.22 if e == 2 else 0.34
            for t in range(1, k + 1):
                r_stay = float(np.clip((0.35 + 0.45 * p_norm) * math.exp(-kap * (t - 1)), 0.02, 0.98))
                val_diff = r_out - r_stay          # Kolling: V_out - V_here (monotonically rises toward leave)
                choice_diff = -abs(val_diff)       # Shenhav: proximity to indifference peak (0 at switch point!)
                X_sub.append(sub); X_K.append(val_diff); X_S.append(choice_diff)
                Y.append(1.0 if t == k else 0.0)
        X_sub = np.array(X_sub); X_K = np.array(X_K); X_S = np.array(X_S); Y = np.array(Y)
        ones = np.ones((len(Y), 1))
        # Standardize predictors for comparable slopes & VIF
        Xk_z = (X_K - X_K.mean()) / X_K.std()
        Xs_z = (X_S - X_S.mean()) / X_S.std()
        corr_ks = float(np.corrcoef(Xk_z, Xs_z)[0, 1])
        vif_ks = float(1.0 / max(1e-8, 1.0 - corr_ks ** 2))

        rng = np.random.default_rng(SEED_MASTER)
        folds = np.array_split(rng.permutation(subs), 5)

        def cv_nll(Xm):
            tot = 0.0
            for fsubs in folds:
                te = np.isin(X_sub, fsubs); tr = ~te
                w = _fit_logit(Xm[tr], Y[tr])
                tot += _eval_nll(Xm[te], Y[te], w)
            return round(tot, 2)

        nll_k = cv_nll(np.column_stack([ones, Xk_z]))
        nll_s = cv_nll(np.column_stack([ones, Xs_z]))
        nll_ks = cv_nll(np.column_stack([ones, Xk_z, Xs_z]))
        delta_s_over_k = round(nll_ks - nll_k, 2)

        # (b) Within-session drift (dynamic reaction norms across chronological tertiles)
        cell_stats = {}
        for e in envs:
            for p in patches:
                vals = np.array([x[3] for x in data if x[1] == p and x[2] == e])
                cell_stats[(e, p)] = (float(vals.mean()), max(1e-6, float(vals.std(ddof=1))))

        tert_means = {0: [], 1: [], 2: []}
        online_errs_static, online_errs_adapt = [], []
        for s in subs:
            st = sorted([x for x in data if x[0] == s], key=lambda t: t[4])
            if len(st) < 9:
                continue
            zv = np.array([(x[3] - cell_stats[(x[2], x[1])][0]) / cell_stats[(x[2], x[1])][1] for x in st])
            parts = np.array_split(zv, 3)
            for b in range(3):
                tert_means[b].append(float(np.mean(parts[b])))
            # Block-to-block out-of-sample prediction: predict tertile 3 from global 0 vs. subject's own tertile 2 mean
            online_errs_static.append(abs(float(np.mean(parts[2])) - 0.0))
            online_errs_adapt.append(abs(float(np.mean(parts[2])) - float(np.mean(parts[1]))))

        t0_arr, t1_arr, t2_arr = np.array(tert_means[0]), np.array(tert_means[1]), np.array(tert_means[2])
        fr_stat, fr_p = stats.friedmanchisquare(t0_arr, t1_arr, t2_arr)
        mae_static = float(np.mean(online_errs_static))
        mae_adapt = float(np.mean(online_errs_adapt))
        _, wilc_p = stats.wilcoxon(online_errs_adapt, online_errs_static)
        mae_reduction_pct = 100.0 * (mae_static - mae_adapt) / max(1e-6, mae_static)

        out["cohorts"][ckey] = {
            "label": label,
            "kappa_used": kap,
            "kolling_vs_shenhav": {
                "r_kolling_shenhav": round(corr_ks, 4),
                "vif": round(vif_ks, 3),
                "cv_nll_kolling_only_2p": nll_k,
                "cv_nll_shenhav_only_2p": nll_s,
                "cv_nll_combined_3p": nll_ks,
                "delta_nll_adding_shenhav_to_kolling": delta_s_over_k,
            },
            "dynamic_reaction_norms": {
                "n_subjects": int(len(t0_arr)),
                "tertile_z_means": [round(float(t0_arr.mean()), 3), round(float(t1_arr.mean()), 3), round(float(t2_arr.mean()), 3)],
                "friedman_chi2": round(float(fr_stat), 3),
                "friedman_p": float(fr_p),
                "predict_t3_mae_static_global": round(mae_static, 3),
                "predict_t3_mae_online_adapt": round(mae_adapt, 3),
                "mae_reduction_pct": round(mae_reduction_pct, 1),
                "wilcoxon_p": float(wilc_p),
            },
        }
        print(f"\n  [{label}] Kolling vs Shenhav (kappa={kap}):")
        print(f"    r(K,S)={corr_ks:+.3f} | VIF={vif_ks:.2f} | NLL_K={nll_k:.1f} | NLL_S={nll_s:.1f} | NLL_K+S={nll_ks:.1f} (dS={delta_s_over_k:+.1f} nats)")
        print(f"    Reaction norms (N={len(t0_arr)}): tertile z=[{t0_arr.mean():+.3f}, {t1_arr.mean():+.3f}, {t2_arr.mean():+.3f}] (Friedman p={fr_p:.4f})")
        print(f"    Predict Tertile 3 MAE: static={mae_static:.3f} vs online-adapt={mae_adapt:.3f} (-{mae_reduction_pct:.1f}%, Wilcoxon p={wilc_p:.2e})")

    return out


def main() -> None:
    t0 = time.time()
    results = {
        "seed_master": SEED_MASTER,
        "t3_1_mvt_gud": t3_1_mvt_gud_benchmark(),
        "t3_2_novelty_stability_pareto": t3_2_novelty_stability_pareto(),
        "t3_3_neuromodulators_pupillometry": t3_3_neuromodulators_pupillometry(),
        "t3_4_human_kolling_shenhav_reaction_norms": t3_4_human_kolling_shenhav_and_reaction_norms(),
    }
    results["total_elapsed_s"] = round(time.time() - t0, 2)
    out_file = OUT_DIR / "tier3_elite_results.json"
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {out_file} ({results['total_elapsed_s']} s)")


if __name__ == "__main__":
    main()
