"""Fast, thread-contention-free completion of all GPU-embedding downstream experiments (5A-5E).
- Reuses saved Kim & Lee (2023) Twin-2K-500 & Mega-Study results from rev5a_gems_kimlee_*.parquet
- Precomputes 10-fold Twin-2K-500 SVD factors ONCE (5x speedup for 5C sensitivity checks)
- Runs True Residual Bipartite GNN (GEMS, Suh et al. ACL 2026) cleanly across Twin-2K-500,
  Mega-Study (zero-shot & few-shot), and both Independent Panels (Pew ATP W42 & 16PF)
- Runs 5B Full Stimulus, 5C Data-Prep/Paraphrase/Stochastic Gen, 5D Twin+Similar Qs (Qwen4B)
  & Semantic Dedup, and 5E Both Independent Panels (Pew ATP W42 & OpenPsychometrics 16PF).
"""
import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import json
import time
import numpy as np
import pandas as pd
import torch
torch.set_num_threads(6)

from sklearn.model_selection import GroupKFold

from exp_rev1_fair_baselines import (
    KAPPAS, MAIN_TWIN, OUT, W_GRID,
    cluster_boot, corr, eb_posterior, load_core_data,
    prepare_twin_dataset, signflip_p, zstd,
)
from exp_rev5_gpu_downstream import (
    BUNDLE, COLAB_OUT, DATA_PT, align_by_keys, align_npz_dict,
    build_4member_ensemble, eval_prior_on_mega, fit_kim_lee,
    item_loadings, make_twin_groups, pca_feats,
    run_5d_twin_similar_qwen_and_sem_dedup, soft_impute,
    text_to_loadings, tfidf_feats,
)
from exp_rev5a_gems_fix import fit_true_gems


def run_all_fast():
    t0 = time.time()
    core = load_core_data()
    km = json.load(open(os.path.join(COLAB_OUT, "key_orders.json")))
    dst_tw = core["items_tw"]["col"].tolist()
    dst_mg = core["mitems"]["item"].tolist()
    pew_it = pd.read_parquet(os.path.join(BUNDLE, "pew_w42_items.parquet"))
    ipip_it = pd.read_parquet(os.path.join(BUNDLE, "ipip16pf_items.parquet"))
    dst_pew, dst_ipip = pew_it["qid"].tolist(), ipip_it["qid"].tolist()

    def tw_or_mg(k):
        return (km["twin_cols"], dst_tw) if k.startswith("tw_") else (km["mega_items"], dst_mg)

    q8 = align_npz_dict(np.load(os.path.join(COLAB_OUT, "qwen8b_core_twin_mega.npz")), tw_or_mg)
    qstim = align_npz_dict(np.load(os.path.join(COLAB_OUT, "qwen8b_mega_full_stimulus.npz")), tw_or_mg)
    qsens = align_npz_dict(np.load(os.path.join(COLAB_OUT, "qwen8b_sensitivity_prep_paraphrase.npz")), tw_or_mg)
    qstoch = align_npz_dict(np.load(os.path.join(COLAB_OUT, "qwen8b_stochastic_gen_runs.npz")), tw_or_mg)
    qemb_raw = np.load(os.path.join(COLAB_OUT, "qwen_emb4b_all.npz"))
    qemb = dict(
        twin=align_by_keys(qemb_raw["twin"], km["twin_cols"], dst_tw, "emb_tw"),
        mega=align_by_keys(qemb_raw["mega"], km["mega_items"], dst_mg, "emb_mg"),
        mega_stim=align_by_keys(qemb_raw["mega_stim"], km["mega_items"], dst_mg, "emb_ms"),
        pew_w42=align_by_keys(qemb_raw["pew_w42"], km["pew_qids"], dst_pew, "emb_pew"),
        ipip16pf=align_by_keys(qemb_raw["ipip16pf"], km["ipip_qids"], dst_ipip, "emb_ipip"),
    )
    qpew = align_npz_dict(np.load(os.path.join(COLAB_OUT, "qwen8b_indep_pew_w42.npz")), lambda k: (km["pew_qids"], dst_pew))
    qipip = align_npz_dict(np.load(os.path.join(COLAB_OUT, "qwen8b_indep_ipip16pf.npz")), lambda k: (km["ipip_qids"], dst_ipip))

    Y_tw = np.load(os.path.join(DATA_PT, "Y.npy")).astype(np.float64)
    M_tw = ~np.isnan(Y_tw)
    Ys_tw = np.where(M_tw, (Y_tw - np.nanmean(Y_tw, 0)) / np.nanstd(Y_tw, 0), 0.0)
    groups = make_twin_groups(core["items_tw"])
    Btr = core["Btr"]
    data = prepare_twin_dataset(core, MAIN_TWIN, restrict_items=core["E_set"])

    # ---------------- Precompute 10-fold Twin-2K-500 SVD ONCE ----------------
    print("\n[0] Precomputing 10-fold Twin-2K-500 SVD factors once...", flush=True)
    splits_tw = list(GroupKFold(n_splits=10).split(Ys_tw.T, groups=groups))
    cached_folds = []
    for f_idx, (tr, te) in enumerate(splits_tw):
        Zf = soft_impute(Ys_tw[:, tr], M_tw[:, tr], 32)
        Btr_f, _ = item_loadings(Zf, Ys_tw[:, tr], M_tw[:, tr])
        cached_folds.append((tr, te, Zf, Btr_f))
    print(f"  10-fold SVD cached in {time.time()-t0:.1f}s", flush=True)

    # ---------------- 5B & 5C: Full Stimulus + Data Prep + 3 Paraphrases + Stochastic Gen ----------------
    print("\n[1] 5B & 5C: Full Stimulus, Data Prep, 3 Paraphrases & Stochastic Gen...", flush=True)
    mg_rev = pd.read_parquet(os.path.join(BUNDLE, "mega_items_rev.parquet"))
    stim_flag = dict(zip(mg_rev["item"], mg_rev["has_extra_stim"]))
    has_stim_mask = np.array([bool(stim_flag.get(d["item"], False)) for d in data])
    dup_mask = np.array([d["study"] in {"accuracy_nudges", "story_beliefs", "privacy"} for d in data])

    tw_orig = {k: q8[f"tw_{k}"] for k in ("high_L30", "high_L24", "related_L24", "gentrait_L24")}
    mg_orig = {k: q8[f"mg_{k}"] for k in ("high_L30", "high_L24", "related_L24", "gentrait_L24")}
    B_orig, t2_orig = build_4member_ensemble(tw_orig, mg_orig, Btr, groups)
    res_orig, arr_orig = eval_prior_on_mega(core, B_orig, t2_orig, "Original question text (reproduced)", data, has_stim_mask)

    mg_full = {
        "high_L30": qstim["mg_stim_high_L30"], "high_L24": qstim["mg_stim_high_L24"],
        "related_L24": qstim["mg_stim_related_L24"], "gentrait_L24": qstim["mg_stim_gentrait_L24"],
    }
    B_stim, t2_stim = build_4member_ensemble(tw_orig, mg_full, Btr, groups)
    res_stim, arr_stim = eval_prior_on_mega(core, B_stim, t2_stim, "Full stimulus context (R1.2)", data, has_stim_mask)

    stim_paired = {}
    for sub_nm, msk in [
        ("all_E", np.ones(len(data), dtype=bool)),
        ("with_extra_stimulus", has_stim_mask),
        ("dup_text_studies_3", dup_mask),
        ("preference_redistribution", np.array([d["study"] == "preference_redistribution" for d in data])),
    ]:
        idx = np.where(msk)[0]
        d_pt0 = arr_stim["pt_n0"][idx] - arr_orig["pt_n0"][idx]
        d_fu25 = arr_stim["fu_n25"][idx] - arr_orig["fu_n25"][idx]
        gap_orig = float(arr_orig["tw_n0"][idx].mean() - arr_orig["pt_n0"][idx].mean())
        gap_stim = float(arr_stim["tw_n0"][idx].mean() - arr_stim["pt_n0"][idx].mean())
        pct_closed = (gap_orig - gap_stim) / gap_orig * 100.0 if abs(gap_orig) > 1e-6 else 0.0
        stim_paired[sub_nm] = dict(
            n_items=int(len(idx)), twin_n0=round(float(arr_orig["tw_n0"][idx].mean()), 4),
            pt_n0_orig=round(float(arr_orig["pt_n0"][idx].mean()), 4),
            pt_n0_stim=round(float(arr_stim["pt_n0"][idx].mean()), 4),
            delta_pt_n0=round(float(d_pt0.mean()), 4), gap_closed_pct=round(pct_closed, 1),
            fu_n25_orig=round(float(arr_orig["fu_n25"][idx].mean()), 4),
            fu_n25_stim=round(float(arr_stim["fu_n25"][idx].mean()), 4),
            delta_fu_n25=round(float(d_fu25.mean()), 4),
        )
        print(f"  [R1.2] {sub_nm:26s} (k={len(idx):3d}): PT@0 {arr_orig['pt_n0'][idx].mean():.3f}->{arr_stim['pt_n0'][idx].mean():.3f} (gap_closed={pct_closed:.1f}%) | FU@25 {arr_orig['fu_n25'][idx].mean():.3f}->{arr_stim['fu_n25'][idx].mean():.3f}", flush=True)

    def eval_3member_cached(tw_d, mg_d, label_s):
        in_rs = []
        for tr, te, Zf, Btr_f in cached_folds:
            Ftr_f, Fte_f = pca_feats(tw_d["high_L30"][tr], tw_d["high_L30"][te])
            Bte_f, _ = text_to_loadings(Ftr_f, Fte_f, Btr_f, groups[tr])
            for k, j in enumerate(te):
                o = M_tw[:, j]
                in_rs.append(corr(Zf[o] @ Bte_f[k], Ys_tw[o, j]))
        B_m, t2_m = build_4member_ensemble(tw_d, mg_d, Btr, groups)
        res_m, _ = eval_prior_on_mega(core, B_m, t2_m, label_s, data)
        res_m["indomain_highL30_n0"] = round(float(np.mean(in_rs)), 4)
        print(f"  [R1 Rec4] {label_s:44s}: in={res_m['indomain_highL30_n0']:.3f} | ext PT@0={res_m['all_E']['pt_n0']:.3f} | FU@25={res_m['all_E']['fu_n25']:.3f} (d_tw={res_m['all_E']['fu_minus_twin_n25']:+.3f})", flush=True)
        return res_m

    sens_results = {
        "original_3m": eval_3member_cached(
            {k: q8[f"tw_{k}"] for k in ("high_L30", "high_L24", "related_L24")},
            {k: q8[f"mg_{k}"] for k in ("high_L30", "high_L24", "related_L24")},
            "Original suffixes + formatted text",
        ),
        "raw_stem_3m": eval_3member_cached(
            {"high_L30": qsens["tw_raw_high_L30"], "high_L24": qsens["tw_raw_high_L24"], "related_L24": qsens["tw_raw_related_L24"]},
            {"high_L30": qsens["mg_raw_high_L30"], "high_L24": qsens["mg_raw_high_L24"], "related_L24": qsens["mg_raw_related_L24"]},
            "Original suffixes + raw stem (no scale/wrapper)",
        ),
    }
    for pi in (1, 2, 3):
        sens_results[f"paraphrase_{pi}"] = eval_3member_cached(
            {"high_L30": qsens[f"tw_p{pi}_high_L30"], "high_L24": qsens[f"tw_p{pi}_high_L24"], "related_L24": qsens[f"tw_p{pi}_related_L24"]},
            {"high_L30": qsens[f"mg_p{pi}_high_L30"], "high_L24": qsens[f"mg_p{pi}_high_L24"], "related_L24": qsens[f"mg_p{pi}_related_L24"]},
            f"Paraphrased suffixes set {pi}",
        )

    stoch_pt0, stoch_fu25 = [], []
    for s in range(5):
        mg_s = dict(mg_orig)
        mg_s["gentrait_L24"] = qstoch[f"mg_gentrait_T07_s{s}_L24"]
        Bs, t2s = build_4member_ensemble(tw_orig, mg_s, Btr, groups)
        rs, _ = eval_prior_on_mega(core, Bs, t2s, f"stoch_T07_s{s}", data)
        stoch_pt0.append(rs["all_E"]["pt_n0"])
        stoch_fu25.append(rs["all_E"]["fu_n25"])
    stoch_summary = dict(
        pt_n0_runs=stoch_pt0, pt_n0_mean=round(float(np.mean(stoch_pt0)), 4), pt_n0_sd=round(float(np.std(stoch_pt0)), 5),
        fu_n25_runs=stoch_fu25, fu_n25_mean=round(float(np.mean(stoch_fu25)), 4), fu_n25_sd=round(float(np.std(stoch_fu25)), 5),
    )
    print(f"  [R1 Rec3 Stochastic T=0.7 x5] PT@0: {stoch_summary['pt_n0_mean']:.4f} +/- {stoch_summary['pt_n0_sd']:.5f} | FU@25: {stoch_summary['fu_n25_mean']:.4f} +/- {stoch_summary['fu_n25_sd']:.5f}", flush=True)
    res_5b5c = dict(reproduced_orig=res_orig, full_stimulus=res_stim, stimulus_paired=stim_paired,
                    sensitivity=sens_results, stochastic_gen_T07=stoch_summary)

    # ---------------- 5D: Twin + Similar Qs (Qwen4B) & Semantic Dedup ----------------
    res_5d = run_5d_twin_similar_qwen_and_sem_dedup(core, qemb)

    # ---------------- 5A: True Residual Bipartite GNN (GEMS) + Saved Kim & Lee ----------------
    print("\n[3] 5A: True Residual Bipartite GNN (GEMS) + Kim & Lee (2023)...", flush=True)
    E_tw_l36, E_mg_l36 = q8["tw_plain_L36"].astype(np.float64), q8["mg_plain_L36"].astype(np.float64)
    E_tw_emb, E_mg_emb = qemb["twin"].astype(np.float64), qemb["mega"].astype(np.float64)
    E_tw_hi, E_mg_hi = q8["tw_high_L30"].astype(np.float64), q8["mg_high_L30"].astype(np.float64)

    in_gems_rec, r2s = [], []
    for fold, (tr, te) in enumerate(splits_tw):
        U_g, V_g, r2_f = fit_true_gems(Ys_tw[:, tr], M_tw[:, tr], dim=32, epochs=130, lr=0.035, seed=fold)
        r2s.append(r2_f)
        for nm, E_all in [("GEMS-GNN (L36 mean-pool)", E_tw_l36),
                          ("GEMS-GNN (Qwen3-Emb-4B)", E_tw_emb),
                          ("GEMS-GNN (High-L30)", E_tw_hi)]:
            Ftr, Fte = pca_feats(E_all[tr], E_all[te])
            V_te, _ = text_to_loadings(Ftr, Fte, V_g, groups[tr])
            P = U_g @ V_te.T
            for k, j in enumerate(te):
                o = M_tw[:, j]
                in_gems_rec.append((nm, str(j), groups[j], corr(P[o, k], Ys_tw[o, j])))
    print(f"  10-fold GEMS-GNN done (mean train R2={np.mean(r2s):.3f}, elapsed {time.time()-t0:.1f}s)", flush=True)

    U_all, V_all, r2_all = fit_true_gems(Ys_tw, M_tw, dim=32, epochs=150, lr=0.035, seed=0)
    R2_items = [1.0 - np.var(Ys_tw[M_tw[:, j], j] - U_all[M_tw[:, j]] @ V_all[j]) /
                max(np.var(Ys_tw[M_tw[:, j], j]), 1e-9) for j in range(Ys_tw.shape[1])]
    sig2_g = float(np.median(1.0 - np.array(R2_items)))
    priors_mg = {}
    for nm, Etr, Emg in [("GEMS-GNN (L36 mean-pool)", E_tw_l36, E_mg_l36),
                         ("GEMS-GNN (Qwen3-Emb-4B)", E_tw_emb, E_mg_emb),
                         ("GEMS-GNN (High-L30)", E_tw_hi, E_mg_hi)]:
        Ftr, Fmg = pca_feats(Etr, Emg)
        V_mg, V_cv = text_to_loadings(Ftr, Fmg, V_all, groups)
        tau2_g = np.maximum(((V_all - V_cv) ** 2).mean(0), 1e-6)
        priors_mg[nm] = (V_mg, tau2_g)

    rng = np.random.default_rng(2026)
    ex_gems_rec = []
    for d in data:
        j, rows, ys = d["j"], d["rows"], d["ys"]
        Ug = U_all[rows]
        for nm, (V_mg, tau2_g) in priors_mg.items():
            ex_gems_rec.append((nm, d["item"], d["study"], 0, corr(Ug @ V_mg[j], ys)))
        for n in (10, 25, 50, 100):
            labs = [rng.permutation(len(ys))[:n] for _ in range(10)]
            rests = [np.setdiff1d(np.arange(len(ys)), lab) for lab in labs]
            yns = [zstd(d["y"][lab]) for lab in labs]
            for nm, (V_mg, tau2_g) in priors_mg.items():
                rs = [corr(Ug[rests[r]] @ eb_posterior(Ug[labs[r]], yns[r], V_mg[j], tau2_g, sig2_g), ys[rests[r]]) for r in range(10)]
                ex_gems_rec.append((nm, d["item"], d["study"], n, float(np.mean(rs))))

    df_gems_in = pd.DataFrame(in_gems_rec, columns=["method", "item", "cluster", "r"])
    df_gems_ex = pd.DataFrame(ex_gems_rec, columns=["method", "item", "cluster", "n", "r"])
    df_gems_in.to_parquet(os.path.join(OUT, "rev5a_true_gems_indomain.parquet"), index=False)
    df_gems_ex.to_parquet(os.path.join(OUT, "rev5a_true_gems_external.parquet"), index=False)

    # Merge with saved Kim & Lee results
    df_kl_in = pd.read_parquet(os.path.join(OUT, "rev5a_gems_kimlee_indomain.parquet"))
    df_kl_in = df_kl_in[df_kl_in.method.str.startswith("Kim")]
    df_kl_ex = pd.read_parquet(os.path.join(OUT, "rev5a_gems_kimlee_external.parquet"))
    df_kl_ex = df_kl_ex[df_kl_ex.method.str.startswith("Kim")]

    df_5a_in = pd.concat([df_gems_in, df_kl_in], ignore_index=True)
    df_5a_ex = pd.concat([df_gems_ex, df_kl_ex], ignore_index=True)
    res_5a = {"gnn_train_r2_indomain": round(float(np.mean(r2s)), 4), "gnn_train_r2_full": round(r2_all, 4),
              "in_domain_n0": {}, "external": {}}
    print("\n--- 5A Summary: True GEMS-GNN & Kim & Lee (2023) ---")
    for m, g in df_5a_in.groupby("method"):
        mu, lo, hi = cluster_boot(g.r, g.cluster)
        res_5a["in_domain_n0"][m] = dict(mean=round(mu, 4), lo=round(lo, 4), hi=round(hi, 4))
        print(f"  In-domain  {m:30s}: r={mu:.3f} [{lo:.3f}, {hi:.3f}]")
    for (m, n), g in df_5a_ex.groupby(["method", "n"]):
        mu, lo, hi = cluster_boot(g.r, g.cluster)
        res_5a["external"].setdefault(m, {})[str(int(n))] = dict(mean=round(mu, 4), lo=round(lo, 4), hi=round(hi, 4))
    print(df_5a_ex.pivot_table(index="method", columns="n", values="r").round(3).to_string())

    # ---------------- 5E: Two Independent Public Panels (Pew ATP W42 + 16PF) ----------------
    print("\n[4] 5E: Two Independent Public Survey Panels...", flush=True)

    def eval_indep(name, Y_raw, items_df, group_col, q8_p, emb_p, rank_d, n_folds):
        Y = Y_raw.astype(np.float64)
        M = ~np.isnan(Y)
        sd = np.where(np.nanstd(Y, 0) > 1e-9, np.nanstd(Y, 0), 1.0)
        Ys = np.where(M, (Y - np.nanmean(Y, 0)) / sd, 0.0)
        texts = items_df["text"].tolist()
        grps = items_df[group_col].astype(str).values
        ckeys = [k for k in ("high_L30", "high_L24", "related_L24", "related_L30", "trait_L24", "trait_L30", "plain_L24", "plain_L36", "gentrait_L24", "gentrait_L30") if k in q8_p]
        rng_i = np.random.default_rng(2026)
        rec = []
        for fold, (tr, te) in enumerate(GroupKFold(n_splits=n_folds).split(Ys.T, groups=grps)):
            Z = soft_impute(Ys[:, tr], M[:, tr], rank_d, iters=20)
            Btr_i, R2tr_i = item_loadings(Z, Ys[:, tr], M[:, tr])
            _, R2or_i = item_loadings(Z, Ys[:, te], M[:, te])
            sig2_i = float(np.median(1.0 - R2tr_i))
            t2_zero = np.maximum((Btr_i ** 2).mean(0), 1e-6)
            g_tr = grps[tr]

            Ftr_tf, Fte_tf = tfidf_feats([texts[i] for i in tr], [texts[i] for i in te])
            Bte_tf, Bcv_tf = text_to_loadings(Ftr_tf, Fte_tf, Btr_i, g_tr)
            t2_tf = np.maximum(((Btr_i - Bcv_tf) ** 2).mean(0), 1e-6)

            Ftr_e, Fte_e = pca_feats(emb_p[tr], emb_p[te])
            Bte_e, Bcv_e = text_to_loadings(Ftr_e, Fte_e, Btr_i, g_tr)
            t2_e = np.maximum(((Btr_i - Bcv_e) ** 2).mean(0), 1e-6)

            c_preds = {}
            for ck in ckeys:
                Ftr_c, Fte_c = pca_feats(q8_p[ck][tr], q8_p[ck][te])
                c_preds[ck] = text_to_loadings(Ftr_c, Fte_c, Btr_i, g_tr)
            chosen, cur, best_sc = [], None, -np.inf
            for _ in range(10):
                sc = {}
                for ck, (_, Bcv) in c_preds.items():
                    trial = Bcv if cur is None else (cur * len(chosen) + Bcv) / (len(chosen) + 1)
                    sc[ck] = float(np.mean([corr(Z[M[:, j]] @ trial[ii], Ys[M[:, j], j]) for ii, j in enumerate(tr)]))
                bck = max(sc, key=sc.get)
                if sc[bck] <= best_sc + 1e-5:
                    break
                best_sc = sc[bck]
                cur = c_preds[bck][1] if cur is None else (cur * len(chosen) + c_preds[bck][1]) / (len(chosen) + 1)
                chosen.append(bck)
            Bte_pt = np.mean([c_preds[ck][0] for ck in chosen], axis=0)
            Bcv_pt = np.mean([c_preds[ck][1] for ck in chosen], axis=0)
            t2_pt = np.maximum(((Btr_i - Bcv_pt) ** 2).mean(0), 1e-6)

            # True Residual GEMS-GNN & Kim & Lee (2023)
            Ug, Vg, _ = fit_true_gems(Ys[:, tr], M[:, tr], dim=rank_d, epochs=120, lr=0.035, seed=fold)
            Ftr_p36, Fte_p36 = pca_feats(q8_p["plain_L36"][tr], q8_p["plain_L36"][te])
            Vte_g, _ = text_to_loadings(Ftr_p36, Fte_p36, Vg, g_tr)
            P_gems = Ug @ Vte_g.T
            P_kl, _ = fit_kim_lee(Ftr_e, Ys[:, tr], M[:, tr], Fte_e, u_dim=rank_d, epochs=90, seed=fold)

            for k, j in enumerate(te):
                obs = np.where(M[:, j])[0]
                Zj, ys, yr = Z[obs], Ys[obs, j], Y[obs, j]
                cl = grps[j]
                rec.append(("Oracle", str(j), cl, 0, float(np.sqrt(max(R2or_i[k], 0.0)))))
                rec.append(("TF-IDF prior", str(j), cl, 0, corr(Zj @ Bte_tf[k], ys)))
                rec.append(("Encoder (Qwen3-Emb-4B)", str(j), cl, 0, corr(Zj @ Bte_e[k], ys)))
                rec.append(("GEMS-GNN (L36)", str(j), cl, 0, corr(P_gems[obs, k], ys)))
                rec.append(("Kim & Lee (2023)", str(j), cl, 0, corr(P_kl[obs, k], ys)))
                rec.append(("PanelTwin", str(j), cl, 0, corr(Zj @ Bte_pt[k], ys)))
                for n in (10, 25, 50, 100):
                    if n >= len(obs) - 30:
                        continue
                    acc = {m: [] for m in ("Panel only", "TF-IDF prior", "Encoder (Qwen3-Emb-4B)", "PanelTwin")}
                    for _ in range(10):
                        perm = rng_i.permutation(len(obs))
                        lab, rest = perm[:n], perm[n:]
                        yn = zstd(yr[lab])
                        acc["Panel only"].append(corr(Zj[rest] @ eb_posterior(Zj[lab], yn, np.zeros(Z.shape[1]), t2_zero, sig2_i), ys[rest]))
                        acc["TF-IDF prior"].append(corr(Zj[rest] @ eb_posterior(Zj[lab], yn, Bte_tf[k], t2_tf, sig2_i), ys[rest]))
                        acc["Encoder (Qwen3-Emb-4B)"].append(corr(Zj[rest] @ eb_posterior(Zj[lab], yn, Bte_e[k], t2_e, sig2_i), ys[rest]))
                        acc["PanelTwin"].append(corr(Zj[rest] @ eb_posterior(Zj[lab], yn, Bte_pt[k], t2_pt, sig2_i), ys[rest]))
                    for m, vals in acc.items():
                        rec.append((m, str(j), cl, n, float(np.mean(vals))))
        df = pd.DataFrame(rec, columns=["method", "item", "cluster", "n", "r"])
        df.to_parquet(os.path.join(OUT, f"rev5e_indep_{name}.parquet"), index=False)
        piv = df.pivot_table(index="method", columns="n", values="r", aggfunc="mean")
        print(f"\n--- Independent Panel: {name} (N={Y.shape[0]}, K={Y.shape[1]}, d={rank_d}) ---")
        print(piv.round(3).to_string())
        summ = dict(N=int(Y.shape[0]), K=int(Y.shape[1]), rank_d=rank_d, n_groups=int(len(np.unique(grps))),
                    table={m: {str(int(n)): round(float(piv.loc[m, n]), 4) for n in piv.columns if pd.notna(piv.loc[m, n])} for m in piv.index},
                    paired={})
        for b in ["TF-IDF prior", "Encoder (Qwen3-Emb-4B)", "GEMS-GNN (L36)", "Kim & Lee (2023)", "Panel only"]:
            summ["paired"][f"PanelTwin vs {b}"] = {}
            for n in (0, 10, 25, 50):
                xa = df[(df.method == "PanelTwin") & (df.n == n)].set_index("item")
                xb = df[(df.method == b) & (df.n == n)].set_index("item")
                com = xa.index.intersection(xb.index)
                if not len(com):
                    continue
                d_ = xa.loc[com, "r"].values - xb.loc[com, "r"].values
                cl = xa.loc[com, "cluster"].values
                mu, lo, hi = cluster_boot(d_, cl)
                summ["paired"][f"PanelTwin vs {b}"][str(n)] = dict(
                    delta=round(mu, 4), lo=round(lo, 4), hi=round(hi, 4), win=round(float((d_ > 0).mean()), 4)
                )
        return summ

    res_pew = eval_indep("pew_atp_w42", np.load(os.path.join(BUNDLE, "pew_w42_Y.npy")), pew_it, "battery",
                         qpew, qemb["pew_w42"].astype(np.float64), rank_d=12, n_folds=10)
    res_ipip_item = eval_indep("ipip16pf_item", np.load(os.path.join(BUNDLE, "ipip16pf_Y.npy")), ipip_it, "qid",
                               qipip, qemb["ipip16pf"].astype(np.float64), rank_d=16, n_folds=10)
    res_ipip_trait = eval_indep("ipip16pf_trait_holdout", np.load(os.path.join(BUNDLE, "ipip16pf_Y.npy")), ipip_it, "trait",
                                qipip, qemb["ipip16pf"].astype(np.float64), rank_d=16, n_folds=16)

    out_all = dict(
        gems_and_kimlee=res_5a,
        stimulus_and_sensitivity=res_5b5c,
        twin_similar_and_sem_dedup=res_5d,
        independent_panels=dict(
            pew_atp_w42=res_pew,
            ipip16pf_item_cv=res_ipip_item,
            ipip16pf_trait_holdout=res_ipip_trait,
        ),
    )
    json.dump(out_all, open(os.path.join(OUT, "rev5_gpu_downstream.json"), "w"), indent=2)
    print(f"\nALL EXP 5 FAST COMPLETE in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    run_all_fast()
