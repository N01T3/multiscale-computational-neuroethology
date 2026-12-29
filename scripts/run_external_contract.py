"""
External-Project Screening CLI for the Multi-Scale Neuroethology Framework (Four-Variable Contract).

Allows any external research or engineering team (games, education, SaaS, assistive interfaces)
to run a first-pass structural pre-human screening of a baseline (C_CONV) against a candidate
(C_NEURO) using only the four normalized telemetry variables (u_unfair, p_eq, c_stab, q_ux)
under default Level 2B reference matrices without depending on Minecraft.

Runs:
  1. Closed-loop 60-minute multi-policy Active Inference B(pi) + OpAL survival (RMST and IRR)
  2. Negative Sham control (Baseline vs. Baseline under an independent RNG seed)
  3. Objective-only ablation holding q_ux fixed at baseline q_ux (isolating u_unfair, p_eq, c_stab)
  4. Anderson's Theorem (1955) fixed-design ceiling vs. M=2..3 adaptive profiles
  5. First-pass screening triage decision report (JSON + console summary)

Note: Full cross-scale verification (Levels 1-3, +/-25-30% sensitivity sweeps, and Cox PH)
uses the dedicated GPU suite scripts; this CPU CLI implements the Level 2B + Anderson screen.

Usage:
  python run_external_contract.py --config example_contract.json --out ./contract_report.json
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _softmax(x):
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


def _simulate_closed_loop(n_agents, horizon_min, seed, u_unfair, p_eq, c_stab, q_ux, dep_rate=0.012):
    rng = np.random.default_rng(seed)
    # 4-phenotype neural heterogeneity stratification (identical to Level 2B)
    u_strata = rng.random(n_agents)
    lam = np.empty(n_agents)
    rho = np.empty(n_agents)
    tax = np.empty(n_agents)
    for i in range(n_agents):
        if u_strata[i] < 0.25:
            lam[i] = np.clip(rng.lognormal(np.log(1.35), 0.25), 0.90, 5.50)
            rho[i] = rng.normal(0.22, 0.08)
            tax[i] = rng.uniform(0.00, 0.06)
        elif u_strata[i] < 0.67:
            lam[i] = np.clip(rng.lognormal(np.log(2.25), 0.30), 0.90, 5.50)
            rho[i] = rng.normal(0.06, 0.08)
            tax[i] = rng.uniform(0.02, 0.10)
        elif u_strata[i] < 0.92:
            lam[i] = np.clip(rng.lognormal(np.log(3.40), 0.25), 0.90, 5.50)
            rho[i] = rng.normal(-0.10, 0.08)
            tax[i] = rng.uniform(0.04, 0.14)
        else:
            lam[i] = np.clip(rng.lognormal(np.log(2.60), 0.30), 0.90, 5.50)
            rho[i] = rng.normal(-0.26, 0.08)
            tax[i] = rng.uniform(0.08, 0.48)
    rho = np.clip(rho, -0.50, 0.50)

    # Stationary state vector p_stat = [Reward, FairNeutral, UnfairPunishment, Friction]
    p2 = 0.03 + 0.38 * u_unfair
    p3 = 0.04 + 0.24 * (1.0 - c_stab) + 0.08 * (1.0 - q_ux)
    p0 = (1.0 - p2 - p3) * (0.42 + 0.32 * p_eq)
    p1 = max(1e-4, 1.0 - p0 - p2 - p3)
    p_stat = np.array([p0, p1, p2, p3], dtype=np.float64)
    p_stat /= p_stat.sum()

    B_eng = 0.35 * np.eye(4) + 0.65 * np.outer(p_stat, np.ones(4))
    B_ret = np.tile(np.array([[0.10], [0.82], [0.01], [0.07]]), (1, 4))

    diag_A = np.array([
        0.66 + 0.14 * p_eq + 0.08 * q_ux,
        0.56 + 0.18 * c_stab + 0.10 * q_ux,
        0.38 + 0.34 * (1.0 - u_unfair) + 0.10 * q_ux,
        0.34 + 0.26 * c_stab + 0.14 * q_ux,
    ])
    diag_A = np.clip(diag_A, 0.30, 0.94)
    A = np.zeros((4, 4))
    for s in range(4):
        A[:, s] = (1.0 - diag_A[s]) / 3.0
        A[s, s] = diag_A[s]
    H_A = -np.sum(A * np.log(np.clip(A, 1e-12, 1.0)), axis=0)  # entropy per state

    pref_logits = np.stack([
        np.full(n_agents, 2.2),
        np.full(n_agents, 0.4),
        -1.2 * lam,
        -0.8 - 2.0 * tax,
    ], axis=1)
    P_o = _softmax(pref_logits)

    # Initial beliefs and OpAL state
    Q = np.tile(np.array([0.25, 0.50, 0.125, 0.125]), (n_agents, 1))
    V_cr = np.zeros(n_agents)
    G_go = np.full(n_agents, 0.50)
    N_nogo = np.full(n_agents, 0.50)

    alive = np.ones(n_agents, dtype=bool)
    exit_min = np.full(n_agents, horizon_min, dtype=np.float64)
    dG_accum = np.zeros(n_agents)
    p_eng_accum = np.zeros(n_agents)

    flu_base = (0.48 + 0.28 * q_ux) - 0.12 * (1.0 - c_stab)
    conf_base = (0.24 - 0.16 * q_ux) + 0.24 * (1.0 - c_stab)

    for m in range(1, horizon_min + 1):
        eta_dep = 1.0 / (1.0 + dep_rate * (m - 1))
        # Sample latent state & observation under engage policy
        s_m = rng.choice(4, size=n_agents, p=p_stat)
        u_obs = rng.random(n_agents)
        obs_probs = A[:, s_m].T  # (N, 4)
        cdf_obs = np.cumsum(obs_probs, axis=1)
        o_m = np.argmax(u_obs[:, None] <= cdf_obs, axis=1)

        # Bayesian belief update Q(s_m)
        pred_Q = Q @ B_eng.T
        lik = A[o_m, :]
        Q = pred_Q * lik
        Q /= np.clip(Q.sum(axis=1, keepdims=True), 1e-12, None)

        # Expected Free Energy under both policies
        q_s_eng = Q @ B_eng.T
        q_o_eng = np.clip(q_s_eng @ A.T, 1e-12, 1.0)
        kl_eng = np.sum(q_o_eng * np.log(q_o_eng / np.clip(P_o, 1e-12, 1.0)), axis=1)
        amb_eng = q_s_eng @ H_A
        G_eng = kl_eng + amb_eng

        q_s_ret = Q @ B_ret.T
        q_o_ret = np.clip(q_s_ret @ A.T, 1e-12, 1.0)
        kl_ret = np.sum(q_o_ret * np.log(q_o_ret / np.clip(P_o, 1e-12, 1.0)), axis=1)
        amb_ret = q_s_ret @ H_A
        G_ret = kl_ret + amb_ret

        dG = G_eng - G_ret
        p_eng = _sigmoid(-2.5 * dG)
        dG_accum += dG
        p_eng_accum += p_eng

        # Minute-scale OpAL update with marginal depletion
        r_pos = (s_m == 0).astype(np.float64) * (0.95 * p_eq) * eta_dep
        r_neg = (s_m == 2).astype(np.float64)
        fric = (s_m == 3).astype(np.float64)
        R_m = 0.70 * r_pos + 0.14 * flu_base - 0.55 * lam * r_neg - 0.22 * (conf_base + 0.35 * fric) - tax
        delta = R_m - V_cr
        V_cr = 0.92 * V_cr + 0.18 * delta
        G_go = np.clip(G_go + 0.16 * G_go * delta - 0.02 * (G_go - 0.5), 0.05, 2.5)
        N_nogo = np.clip(N_nogo - 0.16 * N_nogo * delta - 0.02 * (N_nogo - 0.5), 0.05, 2.5)
        act_m = (1.0 + rho) * G_go - (1.0 - rho) * N_nogo
        snr_m = (flu_base + 0.25 * p_eq) / np.maximum(0.10, conf_base + 0.55 * r_neg + tax)

        logit_h = -3.05 + 1.55 * dG - 1.10 * act_m - 0.35 * (snr_m - 1.0) + 1.05 * (m / horizon_min)
        h_m = _sigmoid(logit_h)
        dropped = alive & (rng.random(n_agents) < h_m)
        exit_min[dropped] = m
        alive[dropped] = False

    rmst = float(np.mean(exit_min))
    ret_half = float(np.mean(exit_min >= horizon_min / 2.0))
    ret_full = float(np.mean(alive))
    events = int(np.sum(~alive))
    person_min = float(np.sum(exit_min))
    return {
        "delta_G_mean": float(np.mean(dG_accum / horizon_min)),
        "p_engage_mean": float(np.mean(p_eng_accum / horizon_min)),
        "rmst_min": rmst,
        "rmst_sd": float(np.std(exit_min, ddof=1)),
        "median_min": float(np.median(exit_min)),
        "ret_half_pct": 100.0 * ret_half,
        "ret_full_pct": 100.0 * ret_full,
        "events": events,
        "person_min": person_min,
        "exit_min_vec": exit_min,
        "dG_vec": dG_accum / horizon_min,
    }


def _anderson_ceiling(sigma_theta=1.0, n_agents=10000, seed=20261227):
    rng = np.random.default_rng(seed)
    lam = np.clip(rng.lognormal(np.log(2.25), 0.35, size=n_agents), 0.90, 5.50)
    delta_i = 1.45 * (lam / 2.25) ** (-0.35)
    theta_star = rng.normal(0.0, sigma_theta, size=n_agents)
    p_analytic = float(np.mean(stats.norm.cdf(delta_i / sigma_theta) - stats.norm.cdf(-delta_i / sigma_theta)))
    p_fixed_emp = float(np.mean(np.abs(theta_star) <= delta_i))
    p_2prof = float(np.mean(np.minimum(np.abs(theta_star + 0.95), np.abs(theta_star - 0.95)) <= delta_i))
    p_3prof = float(np.mean(np.minimum.reduce([
        np.abs(theta_star + 1.35), np.abs(theta_star), np.abs(theta_star - 1.35)
    ]) <= delta_i))
    return {
        "sigma_theta": sigma_theta,
        "fixed_analytic_pct": 100.0 * p_analytic,
        "fixed_empirical_pct": 100.0 * p_fixed_emp,
        "adaptive_2_profiles_pct": 100.0 * p_2prof,
        "adaptive_3_profiles_pct": 100.0 * p_3prof,
    }


def main():
    ap = argparse.ArgumentParser(description="Domain-agnostic 4-variable neurobiological contract evaluator.")
    ap.add_argument("--config", required=True, help="Path to JSON contract file.")
    ap.add_argument("--out", default="./external_contract_report.json", help="Output JSON report path.")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    n_agents = int(cfg.get("n_agents", 5000))
    horizon = int(cfg.get("horizon_min", 60))
    dep_rate = float(cfg.get("depletion_rate", 0.012))
    seed = int(cfg.get("seed", 20261227))
    base = cfg["baseline"]
    cand = cfg["candidate"]
    for block_name, blk in [("baseline", base), ("candidate", cand)]:
        for key in ("u_unfair", "p_eq", "c_stab", "q_ux"):
            val = float(blk[key])
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"{block_name}.{key} must lie in [0.0, 1.0], got {val}")

    res_base = _simulate_closed_loop(n_agents, horizon, seed, base["u_unfair"], base["p_eq"], base["c_stab"], base["q_ux"], dep_rate)
    res_sham = _simulate_closed_loop(n_agents, horizon, seed + 99991, base["u_unfair"], base["p_eq"], base["c_stab"], base["q_ux"], dep_rate)
    # Hold q_ux fixed at baseline q_ux to isolate gains from objective variables (u_unfair, p_eq, c_stab)
    res_obj = _simulate_closed_loop(n_agents, horizon, seed, cand["u_unfair"], cand["p_eq"], cand["c_stab"], base["q_ux"], dep_rate)
    res_cand = _simulate_closed_loop(n_agents, horizon, seed, cand["u_unfair"], cand["p_eq"], cand["c_stab"], cand["q_ux"], dep_rate)

    # Negative Sham control (independent RNG seed: two-sample Welch t-test & Cohen's d)
    sham_t, sham_p = stats.ttest_ind(res_sham["exit_min_vec"], res_base["exit_min_vec"], equal_var=False)
    pooled_sd = math.sqrt(0.5 * (res_sham["rmst_sd"] ** 2 + res_base["rmst_sd"] ** 2))
    sham_dz = float((res_sham["rmst_min"] - res_base["rmst_min"]) / max(1e-12, pooled_sd))

    diff_cand = res_cand["exit_min_vec"] - res_base["exit_min_vec"]
    cand_dz = float(np.mean(diff_cand) / np.std(diff_cand, ddof=1))

    rate_base = res_base["events"] / max(1.0, res_base["person_min"])
    rate_obj = res_obj["events"] / max(1.0, res_obj["person_min"])
    rate_cand = res_cand["events"] / max(1.0, res_cand["person_min"])
    irr_obj = rate_obj / max(1e-12, rate_base)
    irr_cand = rate_cand / max(1e-12, rate_base)

    total_gain = res_cand["rmst_min"] - res_base["rmst_min"]
    obj_gain = res_obj["rmst_min"] - res_base["rmst_min"]
    obj_share = (obj_gain / total_gain) if total_gain > 1e-6 else 0.0

    anderson = _anderson_ceiling(sigma_theta=float(cfg.get("sigma_theta", 1.0)), n_agents=n_agents, seed=seed)

    # Stage 6 GO / NO-GO criteria
    gate_sham = bool(sham_p > 0.05 and abs(sham_dz) < 0.15)
    gate_obj_share = bool(obj_share >= 0.50 and obj_gain > 0.0)
    gate_efe = bool(res_cand["delta_G_mean"] < 0.0 and irr_cand < 0.50)
    verdict = "GO_FOR_HUMAN_VALIDATION" if (gate_sham and gate_obj_share and gate_efe) else "NO_GO_REVISE_INTERVENTION"

    def _strip(d):
        return {k: v for k, v in d.items() if not k.endswith("_vec")}

    report = {
        "project": cfg.get("project_name", "External Interactive System"),
        "n_agents": n_agents,
        "horizon_min": horizon,
        "baseline": _strip(res_base),
        "sham_control": {**_strip(res_sham), "rmst_dz": sham_dz, "rmst_p": float(sham_p)},
        "candidate_objective_only_qux0": {**_strip(res_obj), "irr_vs_baseline": irr_obj, "objective_gain_share": obj_share},
        "candidate_full": {**_strip(res_cand), "rmst_dz": cand_dz, "irr_vs_baseline": irr_cand},
        "anderson_boundary": anderson,
        "stage6_gates": {
            "sham_null": gate_sham,
            "objective_telemetry_majority": gate_obj_share,
            "efe_inversion_and_risk_drop": gate_efe,
            "verdict": verdict,
        },
    }
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"PROJECT: {report['project']}")
    print(f"  Baseline RMST={res_base['rmst_min']:.2f} min | dG={res_base['delta_G_mean']:+.3f} nats")
    print(f"  Sham     RMST={res_sham['rmst_min']:.2f} min | dz={sham_dz:+.4f} (p={sham_p:.3f})")
    print(f"  Obj-Only RMST={res_obj['rmst_min']:.2f} min | dG={res_obj['delta_G_mean']:+.3f} nats | Share={100*obj_share:.1f}% | IRR={irr_obj:.3f}")
    print(f"  FullCand RMST={res_cand['rmst_min']:.2f} min | dG={res_cand['delta_G_mean']:+.3f} nats | dz={cand_dz:+.2f} | IRR={irr_cand:.3f}")
    print(f"  Anderson Fixed={anderson['fixed_empirical_pct']:.2f}% (Analytic={anderson['fixed_analytic_pct']:.2f}%) -> 2-Prof={anderson['adaptive_2_profiles_pct']:.2f}% / 3-Prof={anderson['adaptive_3_profiles_pct']:.2f}%")
    print(f"  STAGE-6 VERDICT: {verdict}")


if __name__ == "__main__":
    main()
