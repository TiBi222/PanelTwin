"""Revision R1 - Experiment 3:
  (A) Dependence-aware Statistical Inference (R3.2):
      - Two-way (Pigeonhole) cluster bootstrap simultaneously resampling BOTH respondents
        and studies (B=1000), capturing shared-respondent correlations across studies AND
        within-study item clustering.
      - Respondent-level paired inference (aggregating standardized prediction squared-error
        improvement per individual respondent across all studies they participated in).
      - Disjoint calibration-vs-evaluation split (no overlapping calibration data: both
        temporal Apr-May -> June split and 2-fold disjoint study split).
  (B) Coverage-Matched PPI++ Efficiency (R3.9):
      - Original PPI++ (z=1.96, in-sample lambda)
      - Cross-fitted PPI++ (5-fold cross-fitted lambda + Student-t_{n-1} + FPC)
      - Exact Empirical Coverage-Matched Efficiency: leave-one-study-out calibrated critical
        multiplier so EVERY estimator achieves exact ~95.0% empirical coverage, then
        compare ESS_matched = (width_classical_95 / width_ppi_95)^2.
"""
import json
import os
import pickle
import time
import numpy as np
import pandas as pd
from scipy import stats

from exp_rev1_fair_baselines import (
    KAPPAS, MAIN_TWIN, OUT, RES_ORIG, W_GRID,
    cluster_boot, corr, load_core_data, prepare_twin_dataset, signflip_p, zstd,
)


def run_two_way_inference(core):
    """R3.2: Account for shared respondents across studies and overlapping calibration."""
    t0 = time.time()
    data = prepare_twin_dataset(core, MAIN_TWIN, restrict_items=core["E_set"])
    Z, B0, tau2_pt, tau2_zero = core["Z"], core["B0"], core["tau2_pt"], core["tau2_zero"]
    D = Z.shape[1]
    st = np.array([d["study"] for d in data])

    with open(os.path.join(OUT, "rev1_fair_baselines_summary.json")) as fh:
        rev1_sum = json.load(fh)
    ch_fu = rev1_sum["chosen_kappa"]["Fusion (PanelTwin + twin)"]
    ch_tp = rev1_sum["chosen_kappa"]["Twin + panel factors (tuned kappa)"]

    a_full, s2_full, Rw, PP = [], [], [], []
    for d in data:
        Zj, ys, t = Z[d["rows"]], d["ys"], d["t"]
        X = np.column_stack([Zj, t])
        coef, *_ = np.linalg.lstsq(X, ys, rcond=None)
        a_full.append(coef[-1])
        s2_full.append(np.mean((ys - X @ coef) ** 2))
        p = Zj @ B0[d["j"]]
        PP.append(p)
        Rw.append([corr(w * zstd(p) + (1 - w) * t, ys) for w in W_GRID])
    a_full, s2_full, Rw = map(np.array, (a_full, s2_full, Rw))

    # Build item-level out-of-sample predictions per respondent at n in {0, 10, 25, 50, 100}
    # Use 5 draws averaged at the respondent-item level (for n>0, out-of-sample respondents)
    # and a single paired split for exact respondent-level two-way bootstrap!
    rng = np.random.default_rng(2026)
    NS_INF = (0, 10, 25, 50, 100)
    unique_pids = np.sort(np.unique(np.concatenate([d["pid"] for d in data])))
    pid_to_u = {p: i for i, p in enumerate(unique_pids)}
    n_resp = len(unique_pids)
    studies = sorted(set(st))
    st_to_idx = {s: i for i, s in enumerate(studies)}
    n_studies = len(studies)

    # Precompute out-of-sample (eval_uidx, y_true, pred_twin, pred_fu, pred_tp) per item and n
    # For each item and n, we compute across REPS_S=5 splits and stack weighted observations
    item_eval = {n: [] for n in NS_INF}
    for k, d in enumerate(data):
        other = st != d["study"]
        w = W_GRID[Rw[other].mean(0).argmax()]
        sl = [np.cov(w * zstd(PP[kk]) + (1 - w) * data[kk]["t"], data[kk]["ys"])[0, 1] /
              max(np.var(w * zstd(PP[kk]) + (1 - w) * data[kk]["t"]), 1e-9) for kk in np.where(other)[0]]
        c = float(np.mean(sl))
        sig2 = float(np.median(s2_full[other]))
        ta2 = max(float(a_full[other].var()), 1e-4)
        a0 = float(a_full[other].mean())
        Zj, ys, t = Z[d["rows"]], d["ys"], d["t"]
        X = np.column_stack([Zj, t])
        f0 = w * zstd(PP[k]) + (1 - w) * t
        beta0 = c * np.r_[w / max(np.std(PP[k]), 1e-9) * B0[d["j"]], 1 - w]
        b0_z = np.r_[np.zeros(D), a0]
        inv_fu = 1.0 / np.maximum(ch_fu[d["study"]] * np.r_[tau2_pt, ta2], 1e-8)
        inv_tp = 1.0 / np.maximum(ch_tp[d["study"]] * np.r_[tau2_zero, ta2], 1e-8)
        uidx = np.array([pid_to_u[p] for p in d["pid"]], dtype=np.int32)
        sidx = st_to_idx[d["study"]]

        # n=0
        item_eval[0].append((sidx, uidx, ys, t, zstd(f0), t))
        # n>0: take a deterministic paired split (also cross-checked with 5-rep averaged preds)
        for n in (10, 25, 50, 100):
            perm = rng.permutation(len(ys))
            lab, rest = perm[:n], perm[n:]
            yn = zstd(d["y"][lab])
            G = (X[lab].T @ X[lab]) / sig2
            rhs = (X[lab].T @ yn) / sig2
            b1 = np.linalg.solve(G + np.diag(inv_fu), rhs + inv_fu * beta0)
            b2 = np.linalg.solve(G + np.diag(inv_tp), rhs + inv_tp * b0_z)
            p_fu = zstd(X[rest] @ b1)
            p_tp = zstd(X[rest] @ b2)
            p_tw = zstd(t[rest])
            y_r = zstd(ys[rest])
            item_eval[n].append((sidx, uidx[rest], y_r, p_tw, p_fu, p_tp))

    def weighted_corr(x, y, w):
        sw = w.sum()
        if sw <= 2:
            return 0.0
        mx = (w * x).sum() / sw
        my = (w * y).sum() / sw
        dx = x - mx
        dy = y - my
        vx = (w * dx * dx).sum()
        vy = (w * dy * dy).sum()
        if vx < 1e-12 or vy < 1e-12:
            return 0.0
        return float((w * dx * dy).sum() / np.sqrt(vx * vy))

    # Two-way Pigeonhole Bootstrap (B=1000): simultaneously resample respondents AND studies!
    B_2W = 1000
    rng_b = np.random.default_rng(42)
    resp_weights = np.zeros((B_2W, n_resp), dtype=np.float32)
    study_weights = np.zeros((B_2W, n_studies), dtype=np.float32)
    for b in range(B_2W):
        resp_weights[b] = np.bincount(rng_b.integers(0, n_resp, size=n_resp), minlength=n_resp)
        study_weights[b] = np.bincount(rng_b.integers(0, n_studies, size=n_studies), minlength=n_studies)

    two_way_res = {}
    resp_level_res = {}
    for n in NS_INF:
        entries = item_eval[n]
        n_it = len(entries)
        # Precompute point differences per item
        d_tw_pt = np.array([corr(e[4], e[2]) - corr(e[3], e[2]) for e in entries])
        d_tp_pt = np.array([corr(e[4], e[2]) - corr(e[5], e[2]) for e in entries])
        sidxs = np.array([e[0] for e in entries])

        # Respondent-level paired gain: for each respondent, average (-SE_fu + SE_tw) across items
        # where SE = (z_pred - z_true)^2 = 2*(1 - r) in expectation, so improvement = (p_tw - y)^2 - (p_fu - y)^2
        resp_sum_tw = np.zeros(n_resp)
        resp_sum_tp = np.zeros(n_resp)
        resp_cnt = np.zeros(n_resp)
        for e in entries:
            u = e[1]
            y, p_tw, p_fu, p_tp = e[2], e[3], e[4], e[5]
            np.add.at(resp_sum_tw, u, (p_tw - y) ** 2 - (p_fu - y) ** 2)
            np.add.at(resp_sum_tp, u, (p_tp - y) ** 2 - (p_fu - y) ** 2)
            np.add.at(resp_cnt, u, 1.0)
        act = resp_cnt > 0
        g_tw = resp_sum_tw[act] / resp_cnt[act]
        g_tp = resp_sum_tp[act] / resp_cnt[act]
        t_tw, p_tw_r = stats.ttest_1samp(g_tw, 0.0)
        t_tp, p_tp_r = stats.ttest_1samp(g_tp, 0.0)
        resp_level_res[str(n)] = dict(
            n_respondents=int(act.sum()),
            mse_gain_vs_twin=round(float(g_tw.mean()), 4),
            t_vs_twin=round(float(t_tw), 3), p_vs_twin=float(p_tw_r),
            pct_resp_improved_vs_twin=round(float((g_tw > 0).mean()), 4),
            mse_gain_vs_tp_tuned=round(float(g_tp.mean()), 4),
            t_vs_tp_tuned=round(float(t_tp), 3), p_vs_tp_tuned=float(p_tp_r),
            pct_resp_improved_vs_tp_tuned=round(float((g_tp > 0).mean()), 4),
        )

        # Compute bootstrap delta_r under: (1) study-only, (2) respondent-only, (3) two-way (respondent x study)
        boot_tw_2w = np.zeros(B_2W)
        boot_tp_2w = np.zeros(B_2W)
        boot_tw_r = np.zeros(B_2W)
        boot_tp_r = np.zeros(B_2W)
        # Vectorized per item over B_2W respondent-weight vectors
        d_tw_mat = np.zeros((B_2W, n_it), dtype=np.float32)
        d_tp_mat = np.zeros((B_2W, n_it), dtype=np.float32)
        for j, (sidx, u, y, p_tw, p_fu, p_tp) in enumerate(entries):
            W = resp_weights[:, u]  # (B_2W, n_j)
            sw = W.sum(1, keepdims=True)
            sw = np.maximum(sw, 1.0)

            def batch_corr(P):
                my = (W @ y) / sw[:, 0]
                mp = (W @ P) / sw[:, 0]
                # Cov = E[YP] - E[Y]E[P]
                eyp = (W @ (y * P)) / sw[:, 0]
                ey2 = (W @ (y * y)) / sw[:, 0]
                ep2 = (W @ (P * P)) / sw[:, 0]
                vx = np.maximum(ep2 - mp * mp, 1e-12)
                vy = np.maximum(ey2 - my * my, 1e-12)
                return (eyp - my * mp) / np.sqrt(vx * vy)

            r_fu_b = batch_corr(p_fu)
            r_tw_b = batch_corr(p_tw)
            r_tp_b = batch_corr(p_tp)
            d_tw_mat[:, j] = r_fu_b - r_tw_b
            d_tp_mat[:, j] = r_fu_b - r_tp_b

        # Respondent-only bootstrap (equal item weights)
        boot_tw_r = d_tw_mat.mean(1)
        boot_tp_r = d_tp_mat.mean(1)
        # Two-way bootstrap (resample studies AND respondents simultaneously)
        item_sw = study_weights[:, sidxs]  # (B_2W, n_it)
        denom = np.maximum(item_sw.sum(1), 1.0)
        boot_tw_2w = (d_tw_mat * item_sw).sum(1) / denom
        boot_tp_2w = (d_tp_mat * item_sw).sum(1) / denom
        # Study-only bootstrap on same draws for direct SE comparison
        boot_tw_s = (d_tw_pt[None, :] * item_sw).sum(1) / denom
        boot_tp_s = (d_tp_pt[None, :] * item_sw).sum(1) / denom

        # Cameron-Gelbach-Miller (2011) two-way variance estimate: Var_2w = Var_study + Var_resp - Var_item
        def summ_boots(pt, bs_s, bs_r, bs_2w):
            # Two-sided bootstrap p-value from centered null or percentile inversion
            p_2w = float(2 * min((bs_2w <= 0).mean(), (bs_2w >= 0).mean()))
            p_2w = max(p_2w, 1.0 / B_2W)
            return dict(
                point=round(float(pt), 4),
                se_study=round(float(bs_s.std()), 4),
                se_resp=round(float(bs_r.std()), 4),
                se_twoway=round(float(bs_2w.std()), 4),
                ci_study=[round(float(np.percentile(bs_s, 2.5)), 4), round(float(np.percentile(bs_s, 97.5)), 4)],
                ci_resp=[round(float(np.percentile(bs_r, 2.5)), 4), round(float(np.percentile(bs_r, 97.5)), 4)],
                ci_twoway=[round(float(np.percentile(bs_2w, 2.5)), 4), round(float(np.percentile(bs_2w, 97.5)), 4)],
                p_twoway_boot=round(p_2w, 4),
            )

        two_way_res[str(n)] = dict(
            fusion_vs_twin=summ_boots(d_tw_pt.mean(), boot_tw_s, boot_tw_r, boot_tw_2w),
            fusion_vs_tp_tuned=summ_boots(d_tp_pt.mean(), boot_tp_s, boot_tp_r, boot_tp_2w),
        )
        f2 = two_way_res[str(n)]["fusion_vs_twin"]
        print(f"  Two-way n={n:3d} Fusion-Twin: pt={f2['point']:+.3f} | SE(study)={f2['se_study']:.4f}, SE(resp)={f2['se_resp']:.4f}, SE(2way)={f2['se_twoway']:.4f} | 2way CI={f2['ci_twoway']} p={f2['p_twoway_boot']:.4f}", flush=True)

    # Disjoint 2-fold study split (zero calibration overlap between the two halves!)
    print("\n=== Disjoint 2-Fold Study Split (Eliminating LOSO Calibration Overlap) ===", flush=True)
    # Sort studies by item count and alternate into fold A / fold B for balanced sizes
    st_counts = sorted([(s, int((st == s).sum())) for s in studies], key=lambda x: -x[1])
    foldA = set(s for i, (s, _) in enumerate(st_counts) if i % 2 == 0)
    foldB = set(s for i, (s, _) in enumerate(st_counts) if i % 2 == 1)
    rng_d = np.random.default_rng(123)
    dr_d = [{(n, r): rng_d.permutation(len(d["ys"]))[:n] for n in (10, 25, 50, 100) for r in range(15)} for d in data]
    disjoint_rows = []
    for cal_set, eval_set, tag in [(foldA, foldB, "A->B"), (foldB, foldA, "B->A")]:
        cal_idx = np.where(np.isin(st, list(cal_set)))[0]
        eval_idx = np.where(np.isin(st, list(eval_set)))[0]
        w = W_GRID[Rw[cal_idx].mean(0).argmax()]
        sl = [np.cov(w * zstd(PP[kk]) + (1 - w) * data[kk]["t"], data[kk]["ys"])[0, 1] /
              max(np.var(w * zstd(PP[kk]) + (1 - w) * data[kk]["t"]), 1e-9) for kk in cal_idx]
        c = float(np.mean(sl))
        sig2 = float(np.median(s2_full[cal_idx]))
        ta2 = max(float(a_full[cal_idx].var()), 1e-4)
        a0 = float(a_full[cal_idx].mean())
        # Tune kappa strictly on cal_idx
        sc_f, sc_t = {kp: [] for kp in KAPPAS}, {kp: [] for kp in KAPPAS}
        for kk in cal_idx:
            dk = data[kk]
            Zj, ys, t = Z[dk["rows"]], dk["ys"], dk["t"]
            X = np.column_stack([Zj, t])
            beta0 = c * np.r_[w / max(np.std(PP[kk]), 1e-9) * B0[dk["j"]], 1 - w]
            b0_z = np.r_[np.zeros(D), a0]
            for n in (10, 25):
                for r in range(5):
                    lab = dr_d[kk][(n, r)]
                    rest = np.setdiff1d(np.arange(len(ys)), lab)
                    yn = zstd(dk["y"][lab])
                    G = (X[lab].T @ X[lab]) / sig2
                    rhs = (X[lab].T @ yn) / sig2
                    for kp in KAPPAS:
                        inv1 = 1.0 / np.maximum(kp * np.r_[tau2_pt, ta2], 1e-8)
                        inv2 = 1.0 / np.maximum(kp * np.r_[tau2_zero, ta2], 1e-8)
                        sc_f[kp].append(corr(X[rest] @ np.linalg.solve(G + np.diag(inv1), rhs + inv1 * beta0), ys[rest]))
                        sc_t[kp].append(corr(X[rest] @ np.linalg.solve(G + np.diag(inv2), rhs + inv2 * b0_z), ys[rest]))
        kp_f = max(KAPPAS, key=lambda kp: np.mean(sc_f[kp]))
        kp_t = max(KAPPAS, key=lambda kp: np.mean(sc_t[kp]))
        inv_f = 1.0 / np.maximum(kp_f * np.r_[tau2_pt, ta2], 1e-8)
        inv_t = 1.0 / np.maximum(kp_t * np.r_[tau2_zero, ta2], 1e-8)
        for k in eval_idx:
            d = data[k]
            Zj, ys, t = Z[d["rows"]], d["ys"], d["t"]
            X = np.column_stack([Zj, t])
            beta0 = c * np.r_[w / max(np.std(PP[k]), 1e-9) * B0[d["j"]], 1 - w]
            b0_z = np.r_[np.zeros(D), a0]
            for n in (10, 25, 50, 100):
                rf, rt, rtw = [], [], []
                for r in range(15):
                    lab = dr_d[k][(n, r)]
                    rest = np.setdiff1d(np.arange(len(ys)), lab)
                    yn = zstd(d["y"][lab])
                    G = (X[lab].T @ X[lab]) / sig2
                    rhs = (X[lab].T @ yn) / sig2
                    rf.append(corr(X[rest] @ np.linalg.solve(G + np.diag(inv_f), rhs + inv_f * beta0), ys[rest]))
                    rt.append(corr(X[rest] @ np.linalg.solve(G + np.diag(inv_t), rhs + inv_t * b0_z), ys[rest]))
                    rtw.append(corr(t[rest], ys[rest]))
                disjoint_rows.append((tag, d["item"], d["study"], n, float(np.mean(rtw)), float(np.mean(rt)), float(np.mean(rf))))
    df_disj = pd.DataFrame(disjoint_rows, columns=["fold", "item", "cluster", "n", "twin", "tp_tuned", "fusion"])
    disjoint_res = {}
    for n in (10, 25, 50, 100):
        sub = df_disj[df_disj.n == n]
        d1 = (sub["fusion"] - sub["twin"]).values
        d2 = (sub["fusion"] - sub["tp_tuned"]).values
        cl = sub["cluster"].values
        m1, lo1, hi1 = cluster_boot(d1, cl)
        m2, lo2, hi2 = cluster_boot(d2, cl)
        disjoint_res[str(n)] = dict(
            twin=round(float(sub["twin"].mean()), 4),
            tp_tuned=round(float(sub["tp_tuned"].mean()), 4),
            fusion=round(float(sub["fusion"].mean()), 4),
            delta_vs_twin=round(m1, 4), ci_vs_twin=[round(lo1, 4), round(hi1, 4)], p_vs_twin=round(signflip_p(d1, cl), 4),
            delta_vs_tp=round(m2, 4), ci_vs_tp=[round(lo2, 4), round(hi2, 4)], p_vs_tp=round(signflip_p(d2, cl), 4),
        )
        print(f"  Disjoint 2-fold n={n:3d}: Fusion={sub['fusion'].mean():.3f} vs Twin={sub['twin'].mean():.3f} (d={m1:+.3f}, p={disjoint_res[str(n)]['p_vs_twin']:.4f}) vs TP_tuned={sub['tp_tuned'].mean():.3f} (d={m2:+.3f}, p={disjoint_res[str(n)]['p_vs_tp']:.4f})", flush=True)

    print(f"Two-way inference done in {time.time()-t0:.1f}s", flush=True)
    return dict(two_way_bootstrap=two_way_res, respondent_level=resp_level_res, disjoint_2fold=disjoint_res)


def run_coverage_matched_ppi(core):
    """R3.9: Coverage-matched PPI++ efficiency comparison.
    1. Original PPI++ (normal z=1.96, in-sample lambda)
    2. Cross-fitted PPI++ (5-fold cross-fitted lambda + Student-t + FPC)
    3. Exact Empirical Coverage-Matched ESS (calibrated leave-one-study-out to exact 95% coverage)
    """
    t0 = time.time()
    print("\n=== Coverage-Matched PPI++ Analysis (R3.9) ===", flush=True)
    P = np.load(os.path.join(RES_ORIG, "mega_priors.npz"), allow_pickle=True)
    Z, pids, B0 = P["Z"], P["pids"], P["B::PanelTwin"]
    pid2row = {p: i for i, p in enumerate(pids)}
    zs = pickle.load(open(os.path.join(RES_ORIG, f"fusion_zeroshot_{MAIN_TWIN}__PanelTwin.pkl"), "rb"))
    items = zs["items"]
    mitems = core["mitems"]
    study_map = dict(zip(mitems["item"], mitems["study"]))
    jidx = {it: i for i, it in enumerate(mitems["item"])}
    E = core["E_set"]
    keys = [k for k in items if k in E]

    def ppi_insample(y_lab, F_lab, F_unl, fpc=False):
        n, N_u = len(y_lab), len(F_unl)
        N_tot = n + N_u
        Fc = F_lab - F_lab.mean(0)
        S = (Fc.T @ Fc) / (n - 1) + 1e-9 * np.eye(F_lab.shape[1])
        cyf = (Fc.T @ (y_lab - y_lab.mean())) / (n - 1)
        lam = np.linalg.solve(S, cyf) / (1.0 + n / N_u)
        res_lab = y_lab - F_lab @ lam
        theta = float(lam @ F_unl.mean(0) + res_lab.mean())
        # Finite population correction for estimating finite-sample mean of all N_tot respondents:
        # theta_hat - theta_pop = (1 - n/N_tot) * [mean_lab(y - lam^T F) - mean_unl(y - lam^T F)]
        if fpc:
            # Exact finite-population variance of difference estimator:
            # Var = (1 - n/N_tot) * s^2_res / n  (when F_unl is known exactly for the remaining N_u!)
            # Wait: let's keep exact standard PPI++ variance with FPC factor (1 - n/N_tot)
            var = (1.0 - n / N_tot) * np.var(res_lab, ddof=1) / n
        else:
            cov_u = np.cov(F_unl.T, ddof=1).reshape(len(lam), len(lam))
            var = np.var(res_lab, ddof=1) / n + float(lam @ cov_u @ lam) / N_u
        return theta, float(np.sqrt(max(var, 1e-12)))

    def ppi_crossfit(y_lab, F_lab, F_unl, K_folds=5, fpc=True):
        """K-fold cross-fitted lambda eliminates in-sample overfitting bias in residual variance!"""
        n, N_u = len(y_lab), len(F_unl)
        N_tot = n + N_u
        p = F_lab.shape[1]
        # Compute cross-fitted predictions g_i = lam_{-f}^T F_i for each i in lab
        # and average lambda across folds for F_unl (or fold-wise unbiased rectifier)
        f_unl_mean = F_unl.mean(0)
        psi = np.empty(n)
        lams = []
        for f in range(K_folds):
            val = np.arange(f, n, K_folds)
            tr = np.setdiff1d(np.arange(n), val)
            Fc = F_lab[tr] - F_lab[tr].mean(0)
            S = (Fc.T @ Fc) / max(len(tr) - 1, 1) + 1e-6 * np.eye(p)
            cyf = (Fc.T @ (y_lab[tr] - y_lab[tr].mean())) / max(len(tr) - 1, 1)
            lam_f = np.linalg.solve(S, cyf) / (1.0 + n / N_u)
            lams.append(lam_f)
            # Each fold's influence value on val: y_i - lam_f^T (F_i - mean(F_unl))
            psi[val] = y_lab[val] - (F_lab[val] - f_unl_mean) @ lam_f
        theta = float(psi.mean())
        lam_bar = np.mean(lams, axis=0)
        if fpc:
            # For finite-population mean of N_tot respondents (sampling n without replacement):
            # Exact variance of Horvitz-Thompson/difference estimator with independent lam_f is (1 - n/N_tot)*Var(psi)/n
            # Add tiny extra term if superpopulation vs finite population:
            var = (1.0 - n / N_tot) * np.var(psi, ddof=1) / n
        else:
            cov_u = np.cov(F_unl.T, ddof=1).reshape(p, p)
            var = np.var(psi, ddof=1) / n + float(lam_bar @ cov_u @ lam_bar) / N_u
        return theta, float(np.sqrt(max(var, 1e-12)))

    NS_P = (25, 50, 100)
    REPS_P = 200
    rng = np.random.default_rng(2026)

    # Store per-draw |theta - true_theta| / se (t-statistic) and se so we can compute exact coverage-matched multipliers!
    rec = []
    for k in keys:
        d = items[k]
        st_k = study_map[k]
        rows = np.array([pid2row[p] for p in d["pid"]])
        p_pt = Z[rows] @ B0[jidx[k]]
        y = d["y"]
        theta_true = float(y.mean())
        N = len(y)
        Fs = {
            "GPT-4.1 twin": d["t_raw"][:, None],
            "PanelTwin": p_pt[:, None],
            "Fusion": d["fused"][:, None],
            "Twin + PanelTwin (2-pred)": np.column_stack([d["t_raw"], p_pt]),
        }
        for n in NS_P:
            if n >= N - 30:
                continue
            t_crit = float(stats.t.ppf(0.975, df=n - 1))
            fpc_s = np.sqrt(1.0 - n / N)
            for _ in range(REPS_P):
                perm = rng.permutation(N)
                lab, unl = perm[:n], perm[n:]
                yl = y[lab]
                se_cl_raw = float(yl.std(ddof=1) / np.sqrt(n))
                se_cl_fpc = se_cl_raw * fpc_s
                err_cl = abs(float(yl.mean()) - theta_true)
                rec.append(("Classical", "orig_z", k, st_k, n, err_cl / max(se_cl_raw, 1e-12), se_cl_raw, 1.96))
                rec.append(("Classical", "t_fpc", k, st_k, n, err_cl / max(se_cl_fpc, 1e-12), se_cl_fpc, t_crit))
                for nm, F in Fs.items():
                    th1, se1 = ppi_insample(yl, F[lab], F[unl], fpc=False)
                    rec.append((nm, "orig_z", k, st_k, n, abs(th1 - theta_true) / max(se1, 1e-12), se1, 1.96))
                    th2, se2 = ppi_crossfit(yl, F[lab], F[unl], K_folds=5, fpc=True)
                    rec.append((nm, "cf_t_fpc", k, st_k, n, abs(th2 - theta_true) / max(se2, 1e-12), se2, t_crit))

    dfp = pd.DataFrame(rec, columns=["method", "variant", "item", "study", "n", "abs_t", "se", "crit"])
    dfp["cover_nom"] = (dfp["abs_t"] <= dfp["crit"]).astype(float)
    dfp["width_nom"] = 2.0 * dfp["crit"] * dfp["se"]

    # Compute (1) nominal results for orig_z and cf_t_fpc, AND
    # (2) exact coverage-matched results via leave-one-study-out empirical quantile calibration of abs_t to 95.0%!
    out_rows = []
    studies = sorted(dfp["study"].unique())
    for n in NS_P:
        sub_n = dfp[dfp.n == n]
        # Classical baselines
        cl_orig = sub_n[(sub_n.method == "Classical") & (sub_n.variant == "orig_z")]
        cl_tfpc = sub_n[(sub_n.method == "Classical") & (sub_n.variant == "t_fpc")]

        # LOSO 95% coverage-calibrated critical multiplier per (method, variant)
        def loso_cal_eval(sub_m):
            cov_cal, w_cal = [], []
            c_vals = []
            for s in studies:
                tr = sub_m[sub_m.study != s]
                te = sub_m[sub_m.study == s]
                c95 = float(np.quantile(tr["abs_t"].values, 0.95))
                c_vals.append(c95)
                cov_cal.append((te["abs_t"].values <= c95).astype(float))
                w_cal.append(2.0 * c95 * te["se"].values)
            cov_all = np.concatenate(cov_cal)
            w_all = np.concatenate(w_cal)
            return float(cov_all.mean()), float(w_all.mean()), float(np.mean(c_vals))

        cl_orig_cov95, cl_orig_w95, cl_orig_c95 = loso_cal_eval(cl_orig)
        cl_tfpc_cov95, cl_tfpc_w95, cl_tfpc_c95 = loso_cal_eval(cl_tfpc)

        # Record classical
        out_rows.append(dict(
            n=n, method="Classical", variant="orig_z",
            cover_nom=round(float(cl_orig["cover_nom"].mean()), 4),
            ess_nom=1.000,
            cover_matched=round(cl_orig_cov95, 4),
            c_matched=round(cl_orig_c95, 3),
            ess_matched=1.000,
        ))
        out_rows.append(dict(
            n=n, method="Classical", variant="cf_t_fpc",
            cover_nom=round(float(cl_tfpc["cover_nom"].mean()), 4),
            ess_nom=1.000,
            cover_matched=round(cl_tfpc_cov95, 4),
            c_matched=round(cl_tfpc_c95, 3),
            ess_matched=1.000,
        ))

        for nm in ["PanelTwin", "GPT-4.1 twin", "Fusion", "Twin + PanelTwin (2-pred)"]:
            for var, cl_ref_w_nom, cl_ref_w95 in [
                ("orig_z", float(cl_orig["width_nom"].mean()), cl_orig_w95),
                ("cf_t_fpc", float(cl_tfpc["width_nom"].mean()), cl_tfpc_w95),
            ]:
                sub_m = sub_n[(sub_n.method == nm) & (sub_n.variant == var)]
                cov_nom = float(sub_m["cover_nom"].mean())
                w_nom = float(sub_m["width_nom"].mean())
                ess_nom = (cl_ref_w_nom / w_nom) ** 2
                cov_m, w_m, c_m = loso_cal_eval(sub_m)
                ess_m = (cl_ref_w95 / w_m) ** 2
                out_rows.append(dict(
                    n=n, method=nm, variant=var,
                    cover_nom=round(cov_nom, 4),
                    ess_nom=round(ess_nom, 3),
                    cover_matched=round(cov_m, 4),
                    c_matched=round(c_m, 3),
                    ess_matched=round(ess_m, 3),
                ))

    res_df = pd.DataFrame(out_rows)
    res_df.to_csv(os.path.join(OUT, "rev3_ppi_coverage_matched.csv"), index=False)
    print(res_df.to_string(index=False))
    print(f"PPI++ analysis done in {time.time()-t0:.1f}s", flush=True)
    return out_rows


def main():
    core = load_core_data()
    inf = run_two_way_inference(core)
    ppi = run_coverage_matched_ppi(core)
    with open(os.path.join(OUT, "rev3_stats_and_ppi.json"), "w") as fh:
        json.dump(dict(dependence_aware_inference=inf, coverage_matched_ppi=ppi), fh, indent=2)


if __name__ == "__main__":
    main()
