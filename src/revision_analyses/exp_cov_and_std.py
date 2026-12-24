"""Revision R1 - Experiment 4:
  (A) Alternative Prior Covariance Structures & Adaptive Uncertainty Calibration (R3.6):
      1. Diagonal empirical covariance (original)
      2. Ledoit-Wolf shrinkage full covariance (capturing cross-factor error correlation)
      3. OAS shrinkage full covariance
      4. Adaptive per-item Type-II ML (Evidence Maximization) kappa_j:
         maximizes marginal log-likelihood log N(y_L | X_L beta0, sigma^2 I + kappa_j X_L Sigma0 X_L^T)
      5. Regularized adaptive kappa_j (shrunk toward LOSO global kappa to prevent low-n overfitting)
      Evaluated both on PanelTwin alone AND on Fusion (PanelTwin + GPT-4.1 twin), plus
      diagnostics on the 3 negative zero-shot studies (e.g., preference_redistribution).

  (B) Few-Shot Standardization Stability & Labeled Sample Composition Sensitivity (R3.8):
      Compare 5 standardization strategies on all items (E), binary items, imbalanced binary
      items (minority class < 25%), and skewed items (|skew| > 1.5):
      1. Sample z-score (original)
      2. EB-shrunk SD standardization (shrinking sample variance toward known-scale prior variance)
      3. Known-scale range standardization (using scale max-min, zero sample variance estimation noise)
      4. Rank-based normal-scores (Van der Waerden)
      5. Intercept-augmented EB posterior with EB-shrunk SD
      Plus sensitivity to labeled sample composition (degenerate zero-variance draw rate,
      random vs class-stratified draws on imbalanced binary items).
"""
import json
import os
import time
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.covariance import LedoitWolf, OAS

from exp_rev1_fair_baselines import (
    KAPPAS, MAIN_TWIN, OUT, RES_ORIG, W_GRID,
    cluster_boot, corr, eb_posterior, load_core_data,
    prepare_twin_dataset, signflip_p, zstd,
)


def estimate_oof_prior_covariance():
    """Reconstruct cross-fitted residual matrix E = B_oracle - B_PanelTwin across the 658
    in-domain items from indomain_template_loadings.npz to estimate full error covariance."""
    L = np.load(os.path.join(RES_ORIG, "indomain_template_loadings.npz"))
    errs = []
    for f in range(10):
        B_orc = L[f"f{f}_oracle"]
        B_pt = L[f"f{f}_B::PanelTwin"]
        errs.append(B_orc - B_pt)
    E_mat = np.vstack(errs)  # (658, 32)
    diag_cov = np.diag(np.maximum((E_mat ** 2).mean(0), 1e-6))
    lw = LedoitWolf(assume_centered=True).fit(E_mat)
    oas = OAS(assume_centered=True).fit(E_mat)
    # Rescale LW/OAS diagonal to match exact mega tau2_pt scale if needed, or use correlation structure
    P = np.load(os.path.join(RES_ORIG, "mega_priors.npz"), allow_pickle=True)
    tau2_pt = P["tau2::PanelTwin"]
    # Extract correlation matrices from LW and OAS and scale by sqrt(tau2_pt) so marginal variances match!
    def corr_to_cov(S, var_target):
        sd_s = np.sqrt(np.maximum(np.diag(S), 1e-12))
        R = S / np.outer(sd_s, sd_s)
        sd_t = np.sqrt(np.maximum(var_target, 1e-8))
        C = R * np.outer(sd_t, sd_t)
        # Ensure strict PD
        vals, vecs = np.linalg.eigh(C)
        vals = np.maximum(vals, 1e-6)
        return (vecs * vals) @ vecs.T

    cov_lw = corr_to_cov(lw.covariance_, tau2_pt)
    cov_oas = corr_to_cov(oas.covariance_, tau2_pt)
    off_diag = np.abs(lw.covariance_ / np.outer(np.sqrt(np.diag(lw.covariance_)), np.sqrt(np.diag(lw.covariance_))))
    np.fill_diagonal(off_diag, 0.0)
    print(f"OOF error matrix {E_mat.shape}: LW shrinkage={lw.shrinkage_:.3f}, OAS shrinkage={oas.shrinkage_:.3f}, "
          f"mean |off-diag corr|={off_diag.mean():.3f}, max={off_diag.max():.3f}", flush=True)
    return cov_lw, cov_oas, float(lw.shrinkage_), float(oas.shrinkage_)


def eb_posterior_cov(X, y, b0, Sigma0_inv, sigma2):
    A = (X.T @ X) / sigma2 + Sigma0_inv
    rhs = (X.T @ y) / sigma2 + Sigma0_inv @ b0
    return np.linalg.solve(A, rhs)


def select_adaptive_kappa_ml(Xl, yl, b0, Sigma0, sigma2, kappa_grid, prior_center=None, reg_strength=0.0):
    """Type-II Maximum Likelihood (Marginal Likelihood / Evidence Maximization) for item-specific kappa_j.
    y_L | kappa_j ~ N(X_L b0, sigma2 I + kappa_j X_L Sigma0 X_L^T).
    Optional log-normal hyperprior centered at log(prior_center) with penalty reg_strength*(log(k) - log(k0))^2.
    """
    r = yl - Xl @ b0
    n = len(yl)
    M = Xl @ Sigma0 @ Xl.T
    # Eigendecompose M = Q diag(lam) Q^T ONCE so evaluating all kappas is O(n)!
    evals, Q = np.linalg.eigh(M)
    evals = np.maximum(evals, 0.0)
    qtr2 = (Q.T @ r) ** 2
    best_obj, best_k = -np.inf, kappa_grid[0]
    for kp in kappa_grid:
        v = sigma2 + kp * evals
        ll = -0.5 * (np.sum(np.log(v)) + np.sum(qtr2 / v))
        if prior_center is not None and reg_strength > 0:
            ll -= reg_strength * (np.log(kp) - np.log(prior_center)) ** 2
        if ll > best_obj:
            best_obj, best_k = ll, kp
    return best_k


def run_covariance_and_adaptive(core):
    t0 = time.time()
    print("\n=== Experiment 4A: Prior Covariance & Adaptive Uncertainty Calibration (R3.6) ===", flush=True)
    cov_lw, cov_oas, lw_sh, oas_sh = estimate_oof_prior_covariance()
    data = prepare_twin_dataset(core, MAIN_TWIN, restrict_items=core["E_set"])
    Z, B0, tau2_pt = core["Z"], core["B0"], core["tau2_pt"]
    sigma2_pt_global = core["sigma2_pt"]
    D = Z.shape[1]
    st = np.array([d["study"] for d in data])

    with open(os.path.join(OUT, "rev1_fair_baselines_summary.json")) as fh:
        rev1_sum = json.load(fh)
    ch_fu = rev1_sum["chosen_kappa"]["Fusion (PanelTwin + twin)"]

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

    NS_C = (10, 25, 50, 100)
    REPS_C = 15
    KAP_ADAPT = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
    rng = np.random.default_rng(2026)

    cov_diag_pt = np.diag(tau2_pt)
    inv_diag_pt = np.linalg.inv(cov_diag_pt)
    inv_lw_pt = np.linalg.inv(cov_lw)
    inv_oas_pt = np.linalg.inv(cov_oas)

    rec = []
    adapt_kappas = []
    for k, d in enumerate(data):
        other = st != d["study"]
        w = W_GRID[Rw[other].mean(0).argmax()]
        sl = [np.cov(w * zstd(PP[kk]) + (1 - w) * data[kk]["t"], data[kk]["ys"])[0, 1] /
              max(np.var(w * zstd(PP[kk]) + (1 - w) * data[kk]["t"]), 1e-9) for kk in np.where(other)[0]]
        c = float(np.mean(sl))
        sig2 = float(np.median(s2_full[other]))
        ta2 = max(float(a_full[other].var()), 1e-4)
        kp_loso = ch_fu[d["study"]]

        Zj, ys, t = Z[d["rows"]], d["ys"], d["t"]
        X = np.column_stack([Zj, t])
        beta0 = c * np.r_[w / max(np.std(PP[k]), 1e-9) * B0[d["j"]], 1 - w]

        # Build block covariance for fusion [Sigma_pt, 0; 0, ta2]
        S_fu_diag = np.zeros((D + 1, D + 1))
        S_fu_diag[:D, :D] = cov_diag_pt
        S_fu_diag[D, D] = ta2
        S_fu_lw = np.zeros((D + 1, D + 1))
        S_fu_lw[:D, :D] = cov_lw
        S_fu_lw[D, D] = ta2
        S_fu_oas = np.zeros((D + 1, D + 1))
        S_fu_oas[:D, :D] = cov_oas
        S_fu_oas[D, D] = ta2

        inv_fu_diag = np.linalg.inv(kp_loso * S_fu_diag)
        inv_fu_lw = np.linalg.inv(kp_loso * S_fu_lw)
        inv_fu_oas = np.linalg.inv(kp_loso * S_fu_oas)

        for n in NS_C:
            acc = {m: [] for m in [
                "PT_diag", "PT_LW", "PT_OAS", "PT_adapt_ML", "PT_adapt_reg",
                "FU_diag_LOSO", "FU_LW_LOSO", "FU_OAS_LOSO", "FU_adapt_ML", "FU_adapt_reg", "FU_LW_adapt_reg"
            ]}
            kps_pt_item, kps_fu_item = [], []
            for _ in range(REPS_C):
                perm = rng.permutation(len(ys))
                lab, rest = perm[:n], perm[n:]
                yn = zstd(d["y"][lab])
                Zl, Xl = Zj[lab], X[lab]
                Zr, Xr, yr = Zj[rest], X[rest], ys[rest]

                # PanelTwin alone variants
                b_pt_d = eb_posterior_cov(Zl, yn, B0[d["j"]], inv_diag_pt, sig2)
                b_pt_lw = eb_posterior_cov(Zl, yn, B0[d["j"]], inv_lw_pt, sig2)
                b_pt_oas = eb_posterior_cov(Zl, yn, B0[d["j"]], inv_oas_pt, sig2)
                kp_pt_ml = select_adaptive_kappa_ml(Zl, yn, B0[d["j"]], cov_diag_pt, sig2, KAP_ADAPT)
                kp_pt_rg = select_adaptive_kappa_ml(Zl, yn, B0[d["j"]], cov_diag_pt, sig2, KAP_ADAPT, prior_center=1.0, reg_strength=1.5)
                b_pt_ml = eb_posterior_cov(Zl, yn, B0[d["j"]], inv_diag_pt / kp_pt_ml, sig2)
                b_pt_rg = eb_posterior_cov(Zl, yn, B0[d["j"]], inv_diag_pt / kp_pt_rg, sig2)
                kps_pt_item.append(kp_pt_ml)

                acc["PT_diag"].append(corr(Zr @ b_pt_d, yr))
                acc["PT_LW"].append(corr(Zr @ b_pt_lw, yr))
                acc["PT_OAS"].append(corr(Zr @ b_pt_oas, yr))
                acc["PT_adapt_ML"].append(corr(Zr @ b_pt_ml, yr))
                acc["PT_adapt_reg"].append(corr(Zr @ b_pt_rg, yr))

                # Fusion variants
                b_fu_d = eb_posterior_cov(Xl, yn, beta0, inv_fu_diag, sig2)
                b_fu_lw = eb_posterior_cov(Xl, yn, beta0, inv_fu_lw, sig2)
                b_fu_oas = eb_posterior_cov(Xl, yn, beta0, inv_fu_oas, sig2)
                kp_fu_ml = select_adaptive_kappa_ml(Xl, yn, beta0, S_fu_diag, sig2, KAP_ADAPT)
                kp_fu_rg = select_adaptive_kappa_ml(Xl, yn, beta0, S_fu_diag, sig2, KAP_ADAPT, prior_center=kp_loso, reg_strength=2.0)
                kp_fu_lw_rg = select_adaptive_kappa_ml(Xl, yn, beta0, S_fu_lw, sig2, KAP_ADAPT, prior_center=kp_loso, reg_strength=2.0)
                b_fu_ml = eb_posterior_cov(Xl, yn, beta0, np.linalg.inv(kp_fu_ml * S_fu_diag), sig2)
                b_fu_rg = eb_posterior_cov(Xl, yn, beta0, np.linalg.inv(kp_fu_rg * S_fu_diag), sig2)
                b_fu_lw_rg = eb_posterior_cov(Xl, yn, beta0, np.linalg.inv(kp_fu_lw_rg * S_fu_lw), sig2)
                kps_fu_item.append(kp_fu_ml)

                acc["FU_diag_LOSO"].append(corr(Xr @ b_fu_d, yr))
                acc["FU_LW_LOSO"].append(corr(Xr @ b_fu_lw, yr))
                acc["FU_OAS_LOSO"].append(corr(Xr @ b_fu_oas, yr))
                acc["FU_adapt_ML"].append(corr(Xr @ b_fu_ml, yr))
                acc["FU_adapt_reg"].append(corr(Xr @ b_fu_rg, yr))
                acc["FU_LW_adapt_reg"].append(corr(Xr @ b_fu_lw_rg, yr))

            for m, vals in acc.items():
                rec.append((m, d["item"], d["study"], n, float(np.mean(vals))))
            if n == 25:
                adapt_kappas.append(dict(item=d["item"], study=d["study"],
                                         pt_zs_r=corr(PP[k], ys),
                                         mean_kp_pt=float(np.mean(kps_pt_item)),
                                         mean_kp_fu=float(np.mean(kps_fu_item))))

    dfc = pd.DataFrame(rec, columns=["method", "item", "cluster", "n", "r"])
    dfc.to_parquet(os.path.join(OUT, "rev4_cov_adaptive.parquet"), index=False)
    piv = dfc.pivot_table(index="method", columns="n", values="r", aggfunc="mean")
    print(piv.round(4).to_string())

    # Check specifically the 3 negative zero-shot studies (preference_redistribution, recommendation_algorithms, promiscuous_donors)
    neg_st = ["preference_redistribution", "recommendation_algorithms", "promiscuous_donors"]
    sub_neg = dfc[(dfc.cluster.isin(neg_st)) & (dfc.n == 25)].pivot_table(index="cluster", columns="method", values="r")
    print("\n--- Negative zero-shot studies at n=25 ---")
    print(sub_neg[["PT_diag", "PT_adapt_ML", "FU_diag_LOSO", "FU_LW_LOSO", "FU_adapt_ML", "FU_adapt_reg"]].round(4).to_string())

    dfk = pd.DataFrame(adapt_kappas)
    corr_kp_zs = corr(dfk["pt_zs_r"].values, np.log(dfk["mean_kp_pt"].values))
    print(f"Correlation between item zero-shot r and log(adaptive kappa_j): r = {corr_kp_zs:.3f} "
          f"(neg-r items mean kappa={dfk[dfk.pt_zs_r<0].mean_kp_pt.mean():.2f} vs pos-r={dfk[dfk.pt_zs_r>0.2].mean_kp_pt.mean():.2f})", flush=True)

    # Summarize paired diffs vs diagonal baseline
    cov_summary = dict(lw_shrinkage=round(lw_sh, 4), oas_shrinkage=round(oas_sh, 4),
                       corr_zs_log_kappa=round(corr_kp_zs, 4),
                       table={m: {str(int(n)): round(float(piv.loc[m, n]), 4) for n in piv.columns} for m in piv.index},
                       neg_studies_n25={st_k: {m: round(float(sub_neg.loc[st_k, m]), 4) for m in ["PT_diag", "PT_adapt_ML", "FU_diag_LOSO", "FU_LW_LOSO", "FU_adapt_ML", "FU_adapt_reg"]} for st_k in sub_neg.index},
                       paired_n25={})
    for a, b in [("PT_LW", "PT_diag"), ("PT_adapt_ML", "PT_diag"), ("PT_adapt_reg", "PT_diag"),
                 ("FU_LW_LOSO", "FU_diag_LOSO"), ("FU_adapt_ML", "FU_diag_LOSO"),
                 ("FU_adapt_reg", "FU_diag_LOSO"), ("FU_LW_adapt_reg", "FU_diag_LOSO")]:
        xa = dfc[(dfc.method == a) & (dfc.n == 25)].set_index("item")
        xb = dfc[(dfc.method == b) & (dfc.n == 25)].set_index("item")
        d_ = (xa["r"] - xb["r"]).values
        cl = xa["cluster"].values
        mu, lo, hi = cluster_boot(d_, cl)
        cov_summary["paired_n25"][f"{a} vs {b}"] = dict(
            delta=round(mu, 4), lo=round(lo, 4), hi=round(hi, 4), p_signflip=round(signflip_p(d_, cl), 4)
        )
    print(f"Exp 4A done in {time.time()-t0:.1f}s", flush=True)
    return cov_summary


def run_standardization_stability(core):
    """R3.8: Few-shot standardization strategies & labeled sample composition sensitivity."""
    t0 = time.time()
    print("\n=== Experiment 4B: Few-Shot Standardization & Sample Composition Stability (R3.8) ===", flush=True)
    data = prepare_twin_dataset(core, MAIN_TWIN, restrict_items=core["E_set"])
    Z, B0, tau2_pt = core["Z"], core["B0"], core["tau2_pt"]
    D = Z.shape[1]
    st = np.array([d["study"] for d in data])

    with open(os.path.join(OUT, "rev1_fair_baselines_summary.json")) as fh:
        rev1_sum = json.load(fh)
    ch_fu = rev1_sum["chosen_kappa"]["Fusion (PanelTwin + twin)"]

    # Classify items by response distribution (binary, imbalanced binary, skewed, multi-point)
    item_meta = {}
    for d in data:
        y = d["y"]
        uniq = np.unique(y)
        n_u = len(uniq)
        is_bin = (n_u == 2)
        min_prop = float(min((y == uniq[0]).mean(), (y == uniq[1]).mean())) if is_bin else 1.0
        is_imbal_bin = is_bin and (min_prop < 0.25)
        sk = float(abs(stats.skew(y)))
        is_skewed = (sk > 1.5)
        rng_y = float(y.max() - y.min())
        # Known-scale theoretical SD prior: for binary [0,1] -> 0.5; for Likert/slider [a,b] -> range / sqrt(12) (~0.289*range)
        s0_scale = 0.5 * rng_y if is_bin else rng_y / np.sqrt(12.0)
        item_meta[d["item"]] = dict(
            n_uniq=n_u, is_bin=is_bin, min_prop=min_prop, is_imbal_bin=is_imbal_bin,
            abs_skew=sk, is_skewed=is_skewed, range=rng_y, s0_scale=max(s0_scale, 1e-6)
        )
    n_bin = sum(v["is_bin"] for v in item_meta.values())
    n_imb = sum(v["is_imbal_bin"] for v in item_meta.values())
    n_skw = sum(v["is_skewed"] for v in item_meta.values())
    print(f"Item taxonomy in E ({len(data)}): binary={n_bin}, imbalanced_binary(<25%)={n_imb}, skewed(|skew|>1.5)={n_skw}", flush=True)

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

    def standardize_y(yl, s0, method):
        n = len(yl)
        mu = yl.mean()
        sd = yl.std(ddof=0)
        if method == "sample_z":
            return (yl - mu) / sd if sd > 1e-9 else np.zeros_like(yl)
        if method == "eb_shrunk_sd":
            # Shrink sample variance toward known-scale variance s0^2 with prior pseudo-count nu0 = 5
            nu0 = 5.0
            v_shrunk = ((n - 1) * (yl.var(ddof=1) if n > 1 else 0.0) + nu0 * (s0 ** 2)) / (max(n - 1, 0) + nu0)
            return (yl - mu) / np.sqrt(max(v_shrunk, 1e-12))
        if method == "scale_range":
            # Pure known-scale standardization (no sample SD estimation!)
            return (yl - mu) / s0
        if method == "rank_normal":
            if sd < 1e-9:
                return np.zeros_like(yl)
            ranks = stats.rankdata(yl)
            u = (ranks - 0.5) / n
            z = stats.norm.ppf(np.clip(u, 1e-4, 1 - 1e-4))
            return zstd(z)
        raise ValueError(method)

    NS_S = (5, 10, 15, 25, 50)
    REPS_S = 25
    rng = np.random.default_rng(2026)
    rec = []
    degen_counts = {n: [] for n in NS_S}

    for k, d in enumerate(data):
        other = st != d["study"]
        w = W_GRID[Rw[other].mean(0).argmax()]
        sl = [np.cov(w * zstd(PP[kk]) + (1 - w) * data[kk]["t"], data[kk]["ys"])[0, 1] /
              max(np.var(w * zstd(PP[kk]) + (1 - w) * data[kk]["t"]), 1e-9) for kk in np.where(other)[0]]
        c = float(np.mean(sl))
        sig2 = float(np.median(s2_full[other]))
        ta2 = max(float(a_full[other].var()), 1e-4)
        kp_loso = ch_fu[d["study"]]

        Zj, ys, t = Z[d["rows"]], d["ys"], d["t"]
        X = np.column_stack([Zj, t])
        X_int = np.column_stack([X, np.ones(len(ys))])  # intercept-augmented
        beta0 = c * np.r_[w / max(np.std(PP[k]), 1e-9) * B0[d["j"]], 1 - w]
        beta0_int = np.r_[beta0, 0.0]
        tau2_fu = kp_loso * np.r_[tau2_pt, ta2]
        tau2_fu_int = np.r_[tau2_fu, 1.0]
        meta = item_meta[d["item"]]

        for n in NS_S:
            acc = {m: [] for m in [
                "PT_sample_z", "PT_eb_shrunk_sd", "PT_scale_range", "PT_rank_normal",
                "FU_sample_z", "FU_eb_shrunk_sd", "FU_scale_range", "FU_rank_normal", "FU_intercept_shrunk"
            ]}
            n_deg = 0
            for _ in range(REPS_S):
                perm = rng.permutation(len(ys))
                lab, rest = perm[:n], perm[n:]
                yl = d["y"][lab]
                if yl.std() < 1e-9:
                    n_deg += 1
                yr = ys[rest]
                for sm in ("sample_z", "eb_shrunk_sd", "scale_range", "rank_normal"):
                    yn = standardize_y(yl, meta["s0_scale"], sm)
                    b_pt = eb_posterior(Zj[lab], yn, B0[d["j"]], tau2_pt, sig2)
                    b_fu = eb_posterior(X[lab], yn, beta0, tau2_fu, sig2)
                    acc[f"PT_{sm}"].append(corr(Zj[rest] @ b_pt, yr))
                    acc[f"FU_{sm}"].append(corr(X[rest] @ b_fu, yr))
                # Intercept-augmented + EB shrunk SD
                yn_sh = standardize_y(yl, meta["s0_scale"], "eb_shrunk_sd")
                b_int = eb_posterior(X_int[lab], yn_sh, beta0_int, tau2_fu_int, sig2)
                acc["FU_intercept_shrunk"].append(corr(X_int[rest] @ b_int, yr))

            degen_counts[n].append((d["item"], meta["is_bin"], meta["is_imbal_bin"], n_deg / REPS_S))
            for m, vals in acc.items():
                rec.append((m, d["item"], d["study"], n, float(np.mean(vals)), float(np.std(vals)),
                            meta["is_bin"], meta["is_imbal_bin"], meta["is_skewed"]))

    dfs = pd.DataFrame(rec, columns=["method", "item", "cluster", "n", "r", "r_sd_across_draws",
                                     "is_bin", "is_imbal_bin", "is_skewed"])
    dfs.to_parquet(os.path.join(OUT, "rev4_standardization.parquet"), index=False)

    # Print tables for All, Binary, Imbalanced Binary, Skewed
    std_summary = {"taxonomy": dict(all=len(data), binary=n_bin, imbalanced_binary=n_imb, skewed=n_skw),
                   "subsets": {}, "degenerate_rate": {}, "stratified_vs_random_binary": {}}
    for sub_nm, mask in [
        ("all", np.ones(len(dfs), dtype=bool)),
        ("binary", dfs["is_bin"].values),
        ("imbalanced_binary", dfs["is_imbal_bin"].values),
        ("skewed", dfs["is_skewed"].values),
    ]:
        s = dfs[mask]
        if len(s) == 0:
            continue
        p = s.pivot_table(index="method", columns="n", values="r", aggfunc="mean")
        psd = s.pivot_table(index="method", columns="n", values="r_sd_across_draws", aggfunc="mean")
        print(f"\n--- Standardization [{sub_nm}] (mean r) ---")
        print(p.round(4).to_string())
        std_summary["subsets"][sub_nm] = {
            "mean_r": {m: {str(int(n)): round(float(p.loc[m, n]), 4) for n in p.columns} for m in p.index},
            "mean_draw_sd": {m: {str(int(n)): round(float(psd.loc[m, n]), 4) for n in psd.columns} for m in psd.index},
        }

    for n in NS_S:
        dd = pd.DataFrame(degen_counts[n], columns=["item", "is_bin", "is_imbal_bin", "deg"])
        std_summary["degenerate_rate"][str(n)] = dict(
            all=round(float(dd["deg"].mean()), 4),
            binary=round(float(dd[dd.is_bin]["deg"].mean()), 4) if dd.is_bin.any() else 0.0,
            imbalanced_binary=round(float(dd[dd.is_imbal_bin]["deg"].mean()), 4) if dd.is_imbal_bin.any() else 0.0,
        )
    print("\nDegenerate zero-variance draw rates:", std_summary["degenerate_rate"])

    # Composition sensitivity on imbalanced binary items: random vs stratified draws at n=10, 25
    bin_items = [k for k, d in enumerate(data) if item_meta[d["item"]]["is_bin"]]
    if bin_items:
        comp_rows = []
        for n in (10, 25):
            r_rand_z, r_rand_eb, r_strat_z, r_strat_eb = [], [], [], []
            sd_rand_z, sd_strat_z = [], []
            for k in bin_items:
                d = data[k]
                other = st != d["study"]
                w = W_GRID[Rw[other].mean(0).argmax()]
                sl = [np.cov(w * zstd(PP[kk]) + (1 - w) * data[kk]["t"], data[kk]["ys"])[0, 1] /
                      max(np.var(w * zstd(PP[kk]) + (1 - w) * data[kk]["t"]), 1e-9) for kk in np.where(other)[0]]
                c = float(np.mean(sl))
                sig2 = float(np.median(s2_full[other]))
                ta2 = max(float(a_full[other].var()), 1e-4)
                kp_loso = ch_fu[d["study"]]
                Zj, ys, t = Z[d["rows"]], d["ys"], d["t"]
                X = np.column_stack([Zj, t])
                beta0 = c * np.r_[w / max(np.std(PP[k]), 1e-9) * B0[d["j"]], 1 - w]
                tau2_fu = kp_loso * np.r_[tau2_pt, ta2]
                s0 = item_meta[d["item"]]["s0_scale"]
                u0, u1 = np.unique(d["y"])
                idx0 = np.where(d["y"] == u0)[0]
                idx1 = np.where(d["y"] == u1)[0]
                n0 = max(1, min(len(idx0) - 1, int(round(n * len(idx0) / len(ys)))))
                n1 = n - n0
                if n1 < 1 or n1 >= len(idx1):
                    continue
                v_rz, v_reb, v_sz, v_seb = [], [], [], []
                for _ in range(REPS_S):
                    # Random
                    perm = rng.permutation(len(ys))
                    lab, rest = perm[:n], perm[n:]
                    v_rz.append(corr(X[rest] @ eb_posterior(X[lab], standardize_y(d["y"][lab], s0, "sample_z"), beta0, tau2_fu, sig2), ys[rest]))
                    v_reb.append(corr(X[rest] @ eb_posterior(X[lab], standardize_y(d["y"][lab], s0, "eb_shrunk_sd"), beta0, tau2_fu, sig2), ys[rest]))
                    # Class-stratified
                    l0 = rng.choice(idx0, n0, replace=False)
                    l1 = rng.choice(idx1, n1, replace=False)
                    lab_s = np.concatenate([l0, l1])
                    rest_s = np.setdiff1d(np.arange(len(ys)), lab_s)
                    v_sz.append(corr(X[rest_s] @ eb_posterior(X[lab_s], standardize_y(d["y"][lab_s], s0, "sample_z"), beta0, tau2_fu, sig2), ys[rest_s]))
                    v_seb.append(corr(X[rest_s] @ eb_posterior(X[lab_s], standardize_y(d["y"][lab_s], s0, "eb_shrunk_sd"), beta0, tau2_fu, sig2), ys[rest_s]))
                r_rand_z.append(np.mean(v_rz))
                r_rand_eb.append(np.mean(v_reb))
                r_strat_z.append(np.mean(v_sz))
                r_strat_eb.append(np.mean(v_seb))
                sd_rand_z.append(np.std(v_rz))
                sd_strat_z.append(np.std(v_sz))
            std_summary["stratified_vs_random_binary"][str(n)] = dict(
                n_binary_items=len(r_rand_z),
                random_sample_z=round(float(np.mean(r_rand_z)), 4),
                random_eb_shrunk=round(float(np.mean(r_rand_eb)), 4),
                stratified_sample_z=round(float(np.mean(r_strat_z)), 4),
                stratified_eb_shrunk=round(float(np.mean(r_strat_eb)), 4),
                mean_sd_random=round(float(np.mean(sd_rand_z)), 4),
                mean_sd_stratified=round(float(np.mean(sd_strat_z)), 4),
            )
        print("Binary composition sensitivity (random vs stratified):", std_summary["stratified_vs_random_binary"])

    print(f"Exp 4B done in {time.time()-t0:.1f}s", flush=True)
    return std_summary


def main():
    core = load_core_data()
    cov = run_covariance_and_adaptive(core)
    std = run_standardization_stability(core)
    with open(os.path.join(OUT, "rev4_cov_and_std.json"), "w") as fh:
        json.dump(dict(covariance_and_adaptive=cov, standardization_stability=std), fh, indent=2)


if __name__ == "__main__":
    main()
