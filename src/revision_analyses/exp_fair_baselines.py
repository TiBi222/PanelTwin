"""Revision R1 - Experiment 1: Fairly Tuned Baselines, Equal Human-Answer Controls,
and Densely Sampled Learning Curve around n=25.

Addresses:
  - R1 Rec 1 & R3.4: Equivalent hyperparameter calibration (LOSO-tuned kappa, 2D kappa,
    and matched prior variance structure) for Twin + panel factors without text prior
    and for Panel only.
  - R1 Rec 2 & R3.3: Strong baselines with equal access to the same n human answers:
      * Twin + panel factors (LOSO-tuned kappa, zero prior)
      * Twin + panel factors (LOSO-tuned 2D kappa_Z, kappa_t, zero prior)
      * Twin + panel factors (LOSO-tuned kappa, matched tau2_pt, zero prior)
      * Twin + historical scales (block-level scale composites, LOSO-tuned kappa)
      * Twin + similar past questions (k=10 TF-IDF nearest items, LOSO-tuned kappa)
      * Twin + demographic/residual calibration (LOSO-tuned ridge)
  - R1.3: Densely sampled learning curve around n=25:
      n in {0, 5, 10, 15, 18, 20, 22, 25, 28, 30, 35, 40, 50, 75, 100}
  - R1 Rec 3 (part 1): Increased repeated draws (REPS=25 for dense curve, plus across
    all 11 official twins at n=25).
"""
import itertools
import json
import os
import time
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_PT = os.path.join(BASE, "paper_run", "server_backup", "data", "pt")
RES_ORIG = os.path.join(BASE, "paper_run", "server_backup", "results", "final")
OUT = os.path.join(BASE, "revision_r1", "results")
os.makedirs(OUT, exist_ok=True)

MAIN_TWIN = "temperature_zero_2025-07-31"
TWINS = [
    "temperature_zero_2025-07-31",
    "with_reasoning_2025-08-01",
    "GPT5_2025-08-11",
    "gemini_3_pro_2025-12-04",
    "persona_summary_2025-08-01",
    "gemini_2025-08-27",
    "deepseek_2025-08-25",
    "full_persona_fine_tuned_temperature_0_2025-09-18",
    "demographics_only_2025-07-31",
    "centaur_persona_summary_2025-09-28",
    "llama_persona_summary_2025-09-29",
]

NS_DENSE = (5, 10, 15, 18, 20, 22, 25, 28, 30, 35, 40, 50, 75, 100)
REPS_MAIN = 25
KAPPAS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
KAPPAS_ORIG = (0.03, 0.1, 0.3, 1.0, 3.0)
KAPPAS_2D = (0.03, 0.1, 0.3, 1.0, 3.0)
W_GRID = np.round(np.arange(0, 1.0001, 0.05), 2)
B_BOOT = 2000


def zstd(x):
    s = np.std(x)
    return (x - np.mean(x)) / s if s > 1e-9 else np.zeros_like(x)


def corr(a, b):
    sa, sb = np.std(a), np.std(b)
    if sa < 1e-12 or sb < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def eb_posterior(X, y, b0, tau2, sigma2):
    inv_t = 1.0 / np.maximum(tau2, 1e-8)
    A = (X.T @ X) / sigma2 + np.diag(inv_t)
    rhs = (X.T @ y) / sigma2 + inv_t * b0
    return np.linalg.solve(A, rhs)


def cluster_boot(vals, clusters, B=B_BOOT, seed=0):
    vals = np.asarray(vals, float)
    clusters = np.asarray(clusters).astype(str)
    us = np.unique(clusters)
    idx = [np.where(clusters == u)[0] for u in us]
    sums = np.array([vals[i].sum() for i in idx])
    cnts = np.array([len(i) for i in idx])
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(us), size=(B, len(us)))
    bs = sums[picks].sum(1) / cnts[picks].sum(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(vals.mean()), float(lo), float(hi)


def signflip_p(diff, clusters):
    diff = np.asarray(diff, float)
    clusters = np.asarray(clusters).astype(str)
    us = np.unique(clusters)
    sums = np.array([diff[clusters == u].sum() for u in us])
    N = len(diff)
    obs = sums.sum() / N
    signs = np.array(list(itertools.product([-1, 1], repeat=len(us))))
    null = signs @ sums / N
    return float((np.abs(null) >= abs(obs) - 1e-12).mean())


def holm(pvals):
    keys = sorted(pvals, key=pvals.get)
    m = len(keys)
    out, running = {}, 0.0
    for i, k in enumerate(keys):
        adj = min(1.0, (m - i) * pvals[k])
        running = max(running, adj)
        out[k] = running
    return out


def build_historical_scales(items_tw, Ys_tw):
    """Build interpretable historical scale composites (1st PC per survey block, plus
    standardized demographic indicators) from Twin-2K-500 past items."""
    scale_cols = []
    demo_cols = []
    for blk, g in items_tw.groupby("block"):
        cols = g.index.values
        Xblk = Ys_tw[:, cols]
        if "demograph" in blk.lower() or "background" in blk.lower() or len(cols) <= 2:
            # Keep demographic items directly (or first 2 PCs if many)
            if len(cols) <= 6:
                for c in cols:
                    demo_cols.append(zstd(Ys_tw[:, c]))
                    scale_cols.append(zstd(Ys_tw[:, c]))
            else:
                pcs = PCA(n_components=min(4, len(cols)), random_state=0).fit_transform(Xblk)
                for p in range(pcs.shape[1]):
                    demo_cols.append(zstd(pcs[:, p]))
                    scale_cols.append(zstd(pcs[:, p]))
        else:
            # 1st principal component of each survey block = historical scale composite
            pc1 = PCA(n_components=1, random_state=0).fit_transform(Xblk)[:, 0]
            scale_cols.append(zstd(pc1))
    S = np.column_stack(scale_cols)
    D_mat = np.column_stack(demo_cols) if demo_cols else S[:, :8]
    print(f"Historical scales matrix: {S.shape}, Demographics matrix: {D_mat.shape}", flush=True)
    return S, D_mat


def load_core_data():
    P = np.load(os.path.join(RES_ORIG, "mega_priors.npz"), allow_pickle=True)
    Z, pids, Btr = P["Z"], P["pids"], P["Btr"]
    B0, tau2_pt, tau2_zero = P["B::PanelTwin"], P["tau2::PanelTwin"], P["tau2_zero"]
    sigma2_pt = float(P["sigma2"])
    pid2row = {p: i for i, p in enumerate(pids)}

    items_tw = pd.read_parquet(os.path.join(DATA_PT, "items.parquet")).reset_index(drop=True)
    Y_tw = np.load(os.path.join(DATA_PT, "Y.npy")).astype(np.float64)
    M_tw = ~np.isnan(Y_tw)
    Ys_tw = np.where(M_tw, (Y_tw - np.nanmean(Y_tw, 0)) / np.nanstd(Y_tw, 0), 0.0)

    mitems = pd.read_parquet(os.path.join(DATA_PT, "mega_items.parquet")).reset_index(drop=True)
    mlong = pd.read_parquet(os.path.join(DATA_PT, "mega_long.parquet"))
    mlong = mlong[mlong["pid"].isin(pid2row)]
    off_all = pd.read_parquet(os.path.join(RES_ORIG, "mega_official_long.parquet"))

    fu_orig = pd.read_parquet(os.path.join(RES_ORIG, f"fusion_{MAIN_TWIN}__PanelTwin.parquet"))
    E_set = set(fu_orig[(fu_orig.method == "融合") & (fu_orig.n == 100)]["item"])

    # TF-IDF similarity between Mega items and Twin items for "Twin + similar past questions"
    vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2).fit(items_tw["text"].tolist())
    X_tw_tf = vec.transform(items_tw["text"].tolist())
    X_mg_tf = vec.transform(mitems["text"].tolist())
    Sim_tf = (X_mg_tf @ X_tw_tf.T).toarray()  # (442, 658)

    S_scales, D_demo = build_historical_scales(items_tw, Ys_tw)

    return dict(
        Z=Z, pids=pids, Btr=Btr, B0=B0, tau2_pt=tau2_pt, tau2_zero=tau2_zero,
        sigma2_pt=sigma2_pt, pid2row=pid2row, items_tw=items_tw, Ys_tw=Ys_tw,
        mitems=mitems, mlong=mlong, off_all=off_all, E_set=E_set,
        Sim_tf=Sim_tf, S_scales=S_scales, D_demo=D_demo,
    )


def prepare_twin_dataset(core, twin_cfg, restrict_items=None):
    off = core["off_all"]
    off = off[off.cfg == twin_cfg].set_index(["pid", "item"])["pred"]
    mitems = core["mitems"]
    pid2row = core["pid2row"]
    data = []
    for item, g in core["mlong"].groupby("item"):
        if restrict_items is not None and item not in restrict_items:
            continue
        j = int(np.where(mitems["item"].values == item)[0][0])
        t = off.reindex(pd.MultiIndex.from_arrays([g["pid"].values, np.repeat(item, len(g))])).values
        ok = np.isfinite(t)
        if ok.sum() < 131:  # exact set E criterion so n<=100 always leaves >30 eval
            continue
        g, t = g[ok], t[ok]
        y = g["y"].values.astype(float)
        if np.std(y) < 1e-9:
            continue
        rows = np.array([pid2row[p] for p in g["pid"]])
        data.append(dict(
            j=j, item=item, study=mitems.loc[j, "study"], rows=rows,
            pid=g["pid"].values, y=y, ys=zstd(y), t=zstd(t), t_raw=t
        ))
    return data


def run_fair_comparison_main(core):
    t0 = time.time()
    data = prepare_twin_dataset(core, MAIN_TWIN, restrict_items=core["E_set"])
    print(f"Main twin E items loaded: {len(data)}", flush=True)
    Z = core["Z"]
    B0 = core["B0"]
    tau2_pt = core["tau2_pt"]
    tau2_zero = core["tau2_zero"]
    S_scales = core["S_scales"]
    D_demo = core["D_demo"]
    Ys_tw = core["Ys_tw"]
    Sim_tf = core["Sim_tf"]
    D = Z.shape[1]
    DS = S_scales.shape[1]
    DD = D_demo.shape[1]
    K_NN = 10

    st = np.array([d["study"] for d in data])
    # Precompute full-sample OLS parameters per item for LOSO calibration
    a_full, s2_full = [], []
    a_sc, s2_sc, B_sc = [], [], []
    a_dm, s2_dm, B_dm = [], [], []
    a_nn, s2_nn, B_nn = [], [], []
    Rw_pt, Rw_nn = [], []
    PP_pt, PP_nn, X_nn_list = [], [], []

    for d in data:
        rows = d["rows"]
        Zj, ys, t = Z[rows], d["ys"], d["t"]
        # 1. Z + t
        X = np.column_stack([Zj, t])
        coef, *_ = np.linalg.lstsq(X, ys, rcond=None)
        a_full.append(coef[-1])
        s2_full.append(np.mean((ys - X @ coef) ** 2))

        # 2. Historical scales + t
        Sj = S_scales[rows]
        Xs = np.column_stack([Sj, t])
        cs, *_ = np.linalg.lstsq(Xs, ys, rcond=None)
        a_sc.append(cs[-1])
        B_sc.append(cs[:-1])
        s2_sc.append(np.mean((ys - Xs @ cs) ** 2))

        # 3. Demographics + t
        Dj = D_demo[rows]
        Xd = np.column_stack([Dj, t])
        cd, *_ = np.linalg.lstsq(Xd, ys, rcond=None)
        a_dm.append(cd[-1])
        B_dm.append(cd[:-1])
        s2_dm.append(np.mean((ys - Xd @ cd) ** 2))

        # 4. Similar past questions (k=10 TF-IDF) + t
        sim_row = Sim_tf[d["j"]]
        top = np.argsort(-sim_row)[:K_NN]
        Xk = Ys_tw[rows][:, top]
        w_sim = np.maximum(sim_row[top], 0.0)
        p_nn = Xk @ (w_sim / (w_sim.sum() + 1e-9))
        PP_nn.append(p_nn)
        X_nn_list.append(Xk)
        Xn = np.column_stack([Xk, t])
        cn, *_ = np.linalg.lstsq(Xn, ys, rcond=None)
        a_nn.append(cn[-1])
        B_nn.append(cn[:-1])
        s2_nn.append(np.mean((ys - Xn @ cn) ** 2))

        p_pt = Zj @ B0[d["j"]]
        PP_pt.append(p_pt)
        Rw_pt.append([corr(w * zstd(p_pt) + (1 - w) * t, ys) for w in W_GRID])
        Rw_nn.append([corr(w * zstd(p_nn) + (1 - w) * t, ys) for w in W_GRID])

    a_full, s2_full = np.array(a_full), np.array(s2_full)
    a_sc, s2_sc, B_sc = np.array(a_sc), np.array(s2_sc), np.array(B_sc)
    a_dm, s2_dm, B_dm = np.array(a_dm), np.array(s2_dm), np.array(B_dm)
    a_nn, s2_nn, B_nn = np.array(a_nn), np.array(s2_nn), np.array(B_nn)
    Rw_pt, Rw_nn = np.array(Rw_pt), np.array(Rw_nn)

    # Fixed shared draws across all methods (REPS_MAIN = 25)
    rng = np.random.default_rng(2026)
    draws = [{(n, r): rng.permutation(len(d["ys"]))[:n] for n in NS_DENSE for r in range(REPS_MAIN)} for d in data]

    # Store per-(k, n, grid_param) performance for LOSO tuning of every method fairly!
    perf_fusion = {}           # (k, n, kap)
    perf_tw_pf_1d = {}         # (k, n, kap)  Twin + panel factors (zero prior, tau2_zero, tuned kappa)
    perf_tw_pf_match = {}      # (k, n, kap)  Twin + panel factors (zero prior, tau2_pt, tuned kappa)
    perf_tw_pf_2d = {}         # (k, n, kz, kt) Twin + panel factors (zero prior, 2D tuned kz, kt)
    perf_tw_scales = {}        # (k, n, kap)  Twin + historical scales (tuned kappa)
    perf_tw_demo = {}          # (k, n, kap)  Twin + demographics calibration (tuned kappa)
    perf_tw_nn = {}            # (k, n, kap)  Twin + similar past questions (k=10, tuned kappa)
    perf_panel_tuned = {}      # (k, n, kap)  Panel only (tuned kappa)
    perf_pt_tuned = {}         # (k, n, kap)  PanelTwin alone (tuned kappa)

    rec_fixed = []  # methods with no kappa tuning or n=0

    for k, d in enumerate(data):
        other = st != d["study"]
        # LOSO calibration for Fusion (PanelTwin + twin)
        w_pt = W_GRID[Rw_pt[other].mean(0).argmax()]
        sl_pt = []
        for kk in np.where(other)[0]:
            ff = w_pt * zstd(PP_pt[kk]) + (1 - w_pt) * data[kk]["t"]
            sl_pt.append(np.cov(ff, data[kk]["ys"])[0, 1] / max(np.var(ff), 1e-9))
        c_pt = float(np.mean(sl_pt))
        sigma2 = float(np.median(s2_full[other]))
        ta2 = max(float(a_full[other].var()), 1e-4)
        a0 = float(a_full[other].mean())

        # LOSO calibration for Twin + historical scales
        sigma2_sc = float(np.median(s2_sc[other]))
        tau2_sc = np.maximum((B_sc[other] ** 2).mean(0), 1e-4)
        ta2_sc = max(float(a_sc[other].var()), 1e-4)
        a0_sc = float(a_sc[other].mean())

        # LOSO calibration for Twin + demographics
        sigma2_dm = float(np.median(s2_dm[other]))
        tau2_dm = np.maximum((B_dm[other] ** 2).mean(0), 1e-4)
        ta2_dm = max(float(a_dm[other].var()), 1e-4)
        a0_dm = float(a_dm[other].mean())

        # LOSO calibration for Twin + similar past questions (also zero-shot fusion of twin + NN!)
        w_nn = W_GRID[Rw_nn[other].mean(0).argmax()]
        sigma2_nn = float(np.median(s2_nn[other]))
        tau2_nn = np.maximum((B_nn[other] ** 2).mean(0), 1e-4)
        ta2_nn = max(float(a_nn[other].var()), 1e-4)
        a0_nn = float(a_nn[other].mean())

        rows = d["rows"]
        Zj, ys, t = Z[rows], d["ys"], d["t"]
        X = np.column_stack([Zj, t])
        Xs = np.column_stack([S_scales[rows], t])
        Xd = np.column_stack([D_demo[rows], t])
        Xn = np.column_stack([X_nn_list[k], t])

        p_pt = PP_pt[k]
        p_nn = PP_nn[k]
        f_pt = w_pt * zstd(p_pt) + (1 - w_pt) * t
        f_nn = w_nn * zstd(p_nn) + (1 - w_nn) * t
        beta0 = c_pt * np.r_[w_pt / max(np.std(p_pt), 1e-9) * B0[d["j"]], 1 - w_pt]
        b0_tw_pf = np.r_[np.zeros(D), a0]
        b0_tw_sc = np.r_[np.zeros(DS), a0_sc]
        b0_tw_dm = np.r_[np.zeros(DD), a0_dm]
        b0_tw_nn = np.r_[np.zeros(K_NN), a0_nn]

        base = (d["item"], d["study"])
        # Zero-shot entries
        rec_fixed.append(("GPT-4.1 twin", *base, 0, corr(t, ys)))
        rec_fixed.append(("PanelTwin", *base, 0, corr(p_pt, ys)))
        rec_fixed.append(("PanelTwin (tuned kappa)", *base, 0, corr(p_pt, ys)))
        rec_fixed.append(("Fusion (PanelTwin + twin)", *base, 0, corr(f_pt, ys)))
        rec_fixed.append(("Twin + similar Qs (TF-IDF, tuned)", *base, 0, corr(f_nn, ys)))

        for n in NS_DENSE:
            if n >= len(ys) - 30:
                continue
            # Pre-extract draws for speed
            labs = [draws[k][(n, r)] for r in range(REPS_MAIN)]
            rests = [np.setdiff1d(np.arange(len(ys)), lab) for lab in labs]
            yns = [zstd(d["y"][lab]) for lab in labs]

            # Untuned fixed baselines
            r_tw, r_pt, r_po, r_twpf0 = [], [], [], []
            for r in range(REPS_MAIN):
                lab, rest, yn = labs[r], rests[r], yns[r]
                r_tw.append(corr(t[rest], ys[rest]))
                r_pt.append(corr(Zj[rest] @ eb_posterior(Zj[lab], yn, B0[d["j"]], tau2_pt, sigma2), ys[rest]))
                r_po.append(corr(Zj[rest] @ eb_posterior(Zj[lab], yn, np.zeros(D), tau2_zero, sigma2), ys[rest]))
                r_twpf0.append(corr(X[rest] @ eb_posterior(X[lab], yn, b0_tw_pf, np.r_[tau2_zero, ta2], sigma2), ys[rest]))
            rec_fixed.append(("GPT-4.1 twin", *base, n, float(np.mean(r_tw))))
            rec_fixed.append(("PanelTwin", *base, n, float(np.mean(r_pt))))
            rec_fixed.append(("Panel only (untuned)", *base, n, float(np.mean(r_po))))
            rec_fixed.append(("Twin + panel factors (untuned)", *base, n, float(np.mean(r_twpf0))))

            # Precompute Gram matrices X[lab]^T X[lab] and X[lab]^T yn across REPS to speed up kappa sweeps 10x!
            XtX = [(X[lab].T @ X[lab]) / sigma2 for lab in labs]
            Xty = [(X[lab].T @ yn) / sigma2 for lab, yn in zip(labs, yns)]
            ZtZ = [(Zj[lab].T @ Zj[lab]) / sigma2 for lab in labs]
            Zty = [(Zj[lab].T @ yn) / sigma2 for lab, yn in zip(labs, yns)]
            XsXs = [(Xs[lab].T @ Xs[lab]) / sigma2_sc for lab in labs]
            Xsy = [(Xs[lab].T @ yn) / sigma2_sc for lab, yn in zip(labs, yns)]
            XdXd = [(Xd[lab].T @ Xd[lab]) / sigma2_dm for lab in labs]
            Xdy = [(Xd[lab].T @ yn) / sigma2_dm for lab, yn in zip(labs, yns)]
            XnXn = [(Xn[lab].T @ Xn[lab]) / sigma2_nn for lab in labs]
            Xny = [(Xn[lab].T @ yn) / sigma2_nn for lab, yn in zip(labs, yns)]

            def eval_grid(Grams, rhss, Xmat, b0_vec, tau2_vec):
                inv_t = 1.0 / np.maximum(tau2_vec, 1e-8)
                diag_inv = np.diag(inv_t)
                prior_rhs = inv_t * b0_vec
                rs = []
                for r in range(REPS_MAIN):
                    b = np.linalg.solve(Grams[r] + diag_inv, rhss[r] + prior_rhs)
                    rs.append(corr(Xmat[rests[r]] @ b, ys[rests[r]]))
                return float(np.mean(rs))

            # 1D kappa grid (same extended grid for ALL models for strict fairness!)
            for kap in KAPPAS:
                perf_fusion[(k, n, kap)] = eval_grid(XtX, Xty, X, beta0, kap * np.r_[tau2_pt, ta2])
                perf_tw_pf_1d[(k, n, kap)] = eval_grid(XtX, Xty, X, b0_tw_pf, kap * np.r_[tau2_zero, ta2])
                perf_tw_pf_match[(k, n, kap)] = eval_grid(XtX, Xty, X, b0_tw_pf, kap * np.r_[tau2_pt, ta2])
                perf_tw_scales[(k, n, kap)] = eval_grid(XsXs, Xsy, Xs, b0_tw_sc, kap * np.r_[tau2_sc, ta2_sc])
                perf_tw_demo[(k, n, kap)] = eval_grid(XdXd, Xdy, Xd, b0_tw_dm, kap * np.r_[tau2_dm, ta2_dm])
                perf_tw_nn[(k, n, kap)] = eval_grid(XnXn, Xny, Xn, b0_tw_nn, kap * np.r_[tau2_nn, ta2_nn])
                perf_panel_tuned[(k, n, kap)] = eval_grid(ZtZ, Zty, Zj, np.zeros(D), kap * tau2_zero)
                perf_pt_tuned[(k, n, kap)] = eval_grid(ZtZ, Zty, Zj, B0[d["j"]], kap * tau2_pt)

            # 2D kappa grid for Twin + panel factors (even more flexible than Fusion's 1D kappa!)
            if n in (10, 15, 20, 25, 30, 50, 100):
                for kz in KAPPAS_2D:
                    for kt in KAPPAS_2D:
                        perf_tw_pf_2d[(k, n, kz, kt)] = eval_grid(
                            XtX, Xty, X, b0_tw_pf, np.r_[kz * tau2_zero, kt * ta2]
                        )

        if (k + 1) % 80 == 0:
            print(f"  processed {k+1}/{len(data)} items ({time.time()-t0:.1f}s)", flush=True)

    # Strict LOSO hyperparameter selection (at n in (10, 25), identical to original protocol)
    def select_loso_1d(perf_dict, name, grid=KAPPAS):
        chosen = {}
        for s in np.unique(st):
            other = np.where(st != s)[0]
            sc = {kap: np.mean([perf_dict[(k, n, kap)] for k in other for n in (10, 25)
                                if (k, n, kap) in perf_dict]) for kap in grid}
            chosen[s] = max(sc, key=sc.get)
        rows = []
        for k, d in enumerate(data):
            kap = chosen[d["study"]]
            for n in NS_DENSE:
                if (k, n, kap) in perf_dict:
                    rows.append((name, d["item"], d["study"], n, perf_dict[(k, n, kap)]))
        print(f"  LOSO {name}: selected kappas = {sorted(set(chosen.values()))}", flush=True)
        return rows, chosen

    all_rows = list(rec_fixed)
    chosen_meta = {}
    for perf_d, nm in [
        (perf_fusion, "Fusion (PanelTwin + twin)"),
        (perf_tw_pf_1d, "Twin + panel factors (tuned kappa)"),
        (perf_tw_pf_match, "Twin + panel factors (tuned kappa, matched tau2)"),
        (perf_tw_scales, "Twin + historical scales (tuned)"),
        (perf_tw_demo, "Twin + demographics (tuned)"),
        (perf_tw_nn, "Twin + similar Qs (TF-IDF, tuned)"),
        (perf_panel_tuned, "Panel only (tuned kappa)"),
        (perf_pt_tuned, "PanelTwin (tuned kappa)"),
    ]:
        rows, ch = select_loso_1d(perf_d, nm)
        all_rows.extend(rows)
        chosen_meta[nm] = {k: float(v) for k, v in ch.items()}

    # 2D LOSO for Twin + panel factors
    chosen_2d = {}
    for s in np.unique(st):
        other = np.where(st != s)[0]
        sc = {(kz, kt): np.mean([perf_tw_pf_2d[(k, n, kz, kt)] for k in other for n in (10, 25)
                                 if (k, n, kz, kt) in perf_tw_pf_2d])
              for kz in KAPPAS_2D for kt in KAPPAS_2D}
        chosen_2d[s] = max(sc, key=sc.get)
    for k, d in enumerate(data):
        kz, kt = chosen_2d[d["study"]]
        for n in (10, 15, 20, 25, 30, 50, 100):
            if (k, n, kz, kt) in perf_tw_pf_2d:
                all_rows.append(("Twin + panel factors (2D tuned)", d["item"], d["study"], n,
                                 perf_tw_pf_2d[(k, n, kz, kt)]))
    print(f"  LOSO 2D Twin+panel: selected (kz, kt) = {sorted(set(chosen_2d.values()))}", flush=True)

    df = pd.DataFrame(all_rows, columns=["method", "item", "cluster", "n", "r"])
    df.to_parquet(os.path.join(OUT, "rev1_fair_baselines_main.parquet"), index=False)

    # Summarize table + paired comparisons
    piv = df.pivot_table(index="method", columns="n", values="r", aggfunc="mean")
    print("\n=== MAIN FAIR COMPARISON (REPS=25, E=396 items, DENSE n) ===")
    print(piv[[0, 5, 10, 15, 18, 20, 22, 25, 28, 30, 35, 40, 50, 75, 100]].round(3).to_string())

    # Detailed paired tests
    summary = {"chosen_kappa": chosen_meta, "means": {}, "paired": {}}
    for m in piv.index:
        summary["means"][m] = {}
        for n in piv.columns:
            sub = df[(df.method == m) & (df.n == n)]
            if len(sub) > 0:
                mu, lo, hi = cluster_boot(sub.r, sub.cluster)
                summary["means"][m][str(int(n))] = dict(mean=round(mu, 4), lo=round(lo, 4), hi=round(hi, 4))

    pairs = [
        ("Fusion (PanelTwin + twin)", "GPT-4.1 twin"),
        ("Fusion (PanelTwin + twin)", "Twin + panel factors (tuned kappa)"),
        ("Fusion (PanelTwin + twin)", "Twin + panel factors (tuned kappa, matched tau2)"),
        ("Fusion (PanelTwin + twin)", "Twin + panel factors (2D tuned)"),
        ("Fusion (PanelTwin + twin)", "Twin + historical scales (tuned)"),
        ("Fusion (PanelTwin + twin)", "Twin + demographics (tuned)"),
        ("Fusion (PanelTwin + twin)", "Twin + similar Qs (TF-IDF, tuned)"),
        ("PanelTwin (tuned kappa)", "Panel only (tuned kappa)"),
        ("PanelTwin", "Panel only (tuned kappa)"),
    ]
    for a, b in pairs:
        key = f"{a} vs {b}"
        summary["paired"][key] = {}
        pvals_raw = {}
        for n in (0, 5, 10, 15, 18, 20, 22, 25, 28, 30, 35, 40, 50, 75, 100):
            xa = df[(df.method == a) & (df.n == n)].set_index("item")
            xb = df[(df.method == b) & (df.n == n)].set_index("item")
            com = xa.index.intersection(xb.index)
            if len(com) == 0:
                continue
            diff = xa.loc[com, "r"].values - xb.loc[com, "r"].values
            cl = xa.loc[com, "cluster"].values
            mu, lo, hi = cluster_boot(diff, cl)
            p_sf = signflip_p(diff, cl)
            pvals_raw[str(n)] = p_sf
            summary["paired"][key][str(n)] = dict(
                delta=round(mu, 4), lo=round(lo, 4), hi=round(hi, 4),
                win=round(float((diff > 0).mean()), 4), p_signflip=round(p_sf, 4), k=int(len(com))
            )
        # Holm over headline grid {0, 10, 25, 50, 100} and dense grid around 25
        sub_p = {n: pvals_raw[n] for n in ("0", "10", "25", "50", "100") if n in pvals_raw}
        if sub_p:
            hm = holm(sub_p)
            for n, pv in hm.items():
                summary["paired"][key][n]["p_holm5"] = round(pv, 4)

    print("\n=== KEY PAIRED DIFFERENCES AT n=10, 20, 25, 50, 100 ===")
    for k, v in summary["paired"].items():
        line_str = f"{k:62s}"
        for n in ("10", "20", "25", "50", "100"):
            if n in v:
                d = v[n]
                line_str += f" | n={n}: {d['delta']:+.3f} [{d['lo']:+.3f},{d['hi']:+.3f}] p={d['p_signflip']:.3f}"
        print(line_str)

    # Also run all 11 official twins at n=25 comparing Fusion vs Twin+panel(tuned kappa)
    print("\n=== ALL 11 TWINS AT n=25: Fusion vs Twin vs Twin+panel(tuned kappa) ===", flush=True)
    by_twin_rows = []
    for cfg in TWINS:
        dt = prepare_twin_dataset(core, cfg)
        st_t = np.array([d["study"] for d in dt])
        a_f, s2_f, Rw_f, PP_f = [], [], [], []
        for d in dt:
            Zj, ys, t = Z[d["rows"]], d["ys"], d["t"]
            X = np.column_stack([Zj, t])
            coef, *_ = np.linalg.lstsq(X, ys, rcond=None)
            a_f.append(coef[-1])
            s2_f.append(np.mean((ys - X @ coef) ** 2))
            p = Zj @ B0[d["j"]]
            PP_f.append(p)
            Rw_f.append([corr(w * zstd(p) + (1 - w) * t, ys) for w in W_GRID])
        a_f, s2_f, Rw_f = map(np.array, (a_f, s2_f, Rw_f))
        rng_t = np.random.default_rng(2026)
        dr_t = [{(n, r): rng_t.permutation(len(d["ys"]))[:n] for n in (10, 25) for r in range(10)} for d in dt]
        pf_fu, pf_tp = {}, {}
        r_tw25 = {}
        for k, d in enumerate(dt):
            other = st_t != d["study"]
            w = W_GRID[Rw_f[other].mean(0).argmax()]
            sl = [np.cov(w * zstd(PP_f[kk]) + (1 - w) * dt[kk]["t"], dt[kk]["ys"])[0, 1] /
                  max(np.var(w * zstd(PP_f[kk]) + (1 - w) * dt[kk]["t"]), 1e-9) for kk in np.where(other)[0]]
            c = float(np.mean(sl))
            sig2 = float(np.median(s2_f[other]))
            ta2 = max(float(a_f[other].var()), 1e-4)
            a0 = float(a_f[other].mean())
            Zj, ys, t = Z[d["rows"]], d["ys"], d["t"]
            X = np.column_stack([Zj, t])
            beta0 = c * np.r_[w / max(np.std(PP_f[k]), 1e-9) * B0[d["j"]], 1 - w]
            b0_z = np.r_[np.zeros(D), a0]
            for n in (10, 25):
                labs = [dr_t[k][(n, r)] for r in range(10)]
                rests = [np.setdiff1d(np.arange(len(ys)), lab) for lab in labs]
                yns = [zstd(d["y"][lab]) for lab in labs]
                if n == 25:
                    r_tw25[k] = float(np.mean([corr(t[rest], ys[rest]) for rest in rests]))
                XtX = [(X[lab].T @ X[lab]) / sig2 for lab in labs]
                Xty = [(X[lab].T @ yn) / sig2 for lab, yn in zip(labs, yns)]
                for kap in KAPPAS:
                    inv1 = 1.0 / np.maximum(kap * np.r_[tau2_pt, ta2], 1e-8)
                    inv2 = 1.0 / np.maximum(kap * np.r_[tau2_zero, ta2], 1e-8)
                    rs1, rs2 = [], []
                    for r in range(10):
                        b1 = np.linalg.solve(XtX[r] + np.diag(inv1), Xty[r] + inv1 * beta0)
                        b2 = np.linalg.solve(XtX[r] + np.diag(inv2), Xty[r] + inv2 * b0_z)
                        rs1.append(corr(X[rests[r]] @ b1, ys[rests[r]]))
                        rs2.append(corr(X[rests[r]] @ b2, ys[rests[r]]))
                    pf_fu[(k, n, kap)] = float(np.mean(rs1))
                    pf_tp[(k, n, kap)] = float(np.mean(rs2))
        ch_fu, ch_tp = {}, {}
        for s in np.unique(st_t):
            other = np.where(st_t != s)[0]
            ch_fu[s] = max(KAPPAS, key=lambda kp: np.mean([pf_fu[(k, n, kp)] for k in other for n in (10, 25)]))
            ch_tp[s] = max(KAPPAS, key=lambda kp: np.mean([pf_tp[(k, n, kp)] for k in other for n in (10, 25)]))
        fu_vals = np.array([pf_fu[(k, 25, ch_fu[dt[k]["study"]])] for k in range(len(dt))])
        tp_vals = np.array([pf_tp[(k, 25, ch_tp[dt[k]["study"]])] for k in range(len(dt))])
        tw_vals = np.array([r_tw25[k] for k in range(len(dt))])
        d_vs_tw = fu_vals - tw_vals
        d_vs_tp = fu_vals - tp_vals
        m1, lo1, hi1 = cluster_boot(d_vs_tw, st_t)
        m2, lo2, hi2 = cluster_boot(d_vs_tp, st_t)
        p1 = signflip_p(d_vs_tw, st_t)
        p2 = signflip_p(d_vs_tp, st_t)
        by_twin_rows.append(dict(
            twin=cfg, items=len(dt), twin_r=round(float(tw_vals.mean()), 4),
            tp_tuned_r=round(float(tp_vals.mean()), 4), fusion_r=round(float(fu_vals.mean()), 4),
            delta_vs_twin=round(m1, 4), lo_tw=round(lo1, 4), hi_tw=round(hi1, 4), p_vs_twin=round(p1, 4),
            delta_vs_tp_tuned=round(m2, 4), lo_tp=round(lo2, 4), hi_tp=round(hi2, 4), p_vs_tp_tuned=round(p2, 4),
            win_vs_tp_tuned=round(float((d_vs_tp > 0).mean()), 4),
        ))
        print(f"  {cfg:48s}: twin={tw_vals.mean():.3f} | tp_tuned={tp_vals.mean():.3f} | fusion={fu_vals.mean():.3f} | d_tp={m2:+.3f} [{lo2:+.3f},{hi2:+.3f}] p={p2:.4f}", flush=True)

    # Holm across 11 twins for Fusion vs Twin+panel(tuned)
    hm_tp = holm({r["twin"]: r["p_vs_tp_tuned"] for r in by_twin_rows})
    hm_tw = holm({r["twin"]: r["p_vs_twin"] for r in by_twin_rows})
    for r in by_twin_rows:
        r["p_holm_vs_tp_tuned"] = round(hm_tp[r["twin"]], 4)
        r["p_holm_vs_twin"] = round(hm_tw[r["twin"]], 4)
    summary["by_twin_n25_fair"] = by_twin_rows

    with open(os.path.join(OUT, "rev1_fair_baselines_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nDone exp_rev1 in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    core = load_core_data()
    run_fair_comparison_main(core)
