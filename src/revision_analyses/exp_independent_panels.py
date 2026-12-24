"""Independent-panel generalization benchmark on Pew ATP Wave 42 and OpenPsychometrics 16PF.

Evaluates PanelTwin against TF-IDF, Qwen3-Embedding-4B, residual signed bipartite GEMS-GNN,
Kim & Lee (2023), and Panel-only baselines under grouped cross-validation (10-fold battery CV on
Pew ATP Wave 42; 10-fold item CV and 16-fold entire-trait hold-out on 16PF).
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import json
import time
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold

from exp_fair_baselines import OUT, cluster_boot, corr, eb_posterior, zstd
from gems_bipartite_gnn import fit_true_gems
from exp_gems_kimlee_ablation import (
    BUNDLE, COLAB_OUT, align_by_keys, align_npz_dict, fit_kim_lee,
    item_loadings, pca_feats, soft_impute, text_to_loadings, tfidf_feats,
)


def eval_indep(name, Y_raw, items_df, group_col, q8_p, emb_p, rank_d, n_folds):
    Y = Y_raw.astype(np.float64)
    M = ~np.isnan(Y)
    sd = np.where(np.nanstd(Y, 0) > 1e-9, np.nanstd(Y, 0), 1.0)
    Ys = np.where(M, (Y - np.nanmean(Y, 0)) / sd, 0.0)
    texts = items_df["text"].tolist()
    grps = items_df[group_col].astype(str).values
    ckeys = [k for k in ("high_L30", "high_L24", "related_L24", "related_L30", "trait_L24",
                         "trait_L30", "plain_L24", "plain_L36", "gentrait_L24", "gentrait_L30") if k in q8_p]
    rng = np.random.default_rng(2026)
    rec = []
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=n_folds).split(Ys.T, groups=grps)):
        Z = soft_impute(Ys[:, tr], M[:, tr], rank_d, iters=20)
        Btr, R2tr = item_loadings(Z, Ys[:, tr], M[:, tr])
        _, R2or = item_loadings(Z, Ys[:, te], M[:, te])
        sig2 = float(np.median(1.0 - R2tr))
        t2_zero = np.maximum((Btr ** 2).mean(0), 1e-6)
        g_tr = grps[tr]

        Ftr_tf, Fte_tf = tfidf_feats([texts[i] for i in tr], [texts[i] for i in te])
        Bte_tf, Bcv_tf = text_to_loadings(Ftr_tf, Fte_tf, Btr, g_tr)
        t2_tf = np.maximum(((Btr - Bcv_tf) ** 2).mean(0), 1e-6)

        Ftr_e, Fte_e = pca_feats(emb_p[tr], emb_p[te])
        Bte_e, Bcv_e = text_to_loadings(Ftr_e, Fte_e, Btr, g_tr)
        t2_e = np.maximum(((Btr - Bcv_e) ** 2).mean(0), 1e-6)

        c_preds = {ck: text_to_loadings(*pca_feats(q8_p[ck][tr], q8_p[ck][te]), Btr, g_tr) for ck in ckeys}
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
        t2_pt = np.maximum(((Btr - Bcv_pt) ** 2).mean(0), 1e-6)

        Ug, Vg, _ = fit_true_gems(Ys[:, tr], M[:, tr], dim=rank_d, epochs=120, lr=0.035, seed=fold)
        Ftr_p36, Fte_p36 = pca_feats(q8_p["plain_L36"][tr], q8_p["plain_L36"][te])
        Vte_g, _ = text_to_loadings(Ftr_p36, Fte_p36, Vg, g_tr)
        P_gems = Ug @ Vte_g.T
        P_kl, _ = fit_kim_lee(Ftr_e, Ys[:, tr], M[:, tr], Fte_e, u_dim=rank_d, epochs=80, seed=fold)

        for k, j in enumerate(te):
            obs = np.where(M[:, j])[0]
            Zj, ys, yr, cl = Z[obs], Ys[obs, j], Y[obs, j], grps[j]
            rec.extend([
                ("Oracle", str(j), cl, 0, float(np.sqrt(max(R2or[k], 0.0)))),
                ("TF-IDF prior", str(j), cl, 0, corr(Zj @ Bte_tf[k], ys)),
                ("Encoder (Qwen3-Emb-4B)", str(j), cl, 0, corr(Zj @ Bte_e[k], ys)),
                ("GEMS-GNN (L36)", str(j), cl, 0, corr(P_gems[obs, k], ys)),
                ("Kim & Lee (2023)", str(j), cl, 0, corr(P_kl[obs, k], ys)),
                ("PanelTwin", str(j), cl, 0, corr(Zj @ Bte_pt[k], ys)),
            ])
            for n in (10, 25, 50, 100):
                if n >= len(obs) - 30:
                    continue
                acc = {m: [] for m in ("Panel only", "TF-IDF prior", "Encoder (Qwen3-Emb-4B)", "PanelTwin")}
                for _ in range(10):
                    perm = rng.permutation(len(obs))
                    lab, rest = perm[:n], perm[n:]
                    yn = zstd(yr[lab])
                    acc["Panel only"].append(corr(Zj[rest] @ eb_posterior(Zj[lab], yn, np.zeros(Z.shape[1]), t2_zero, sig2), ys[rest]))
                    acc["TF-IDF prior"].append(corr(Zj[rest] @ eb_posterior(Zj[lab], yn, Bte_tf[k], t2_tf, sig2), ys[rest]))
                    acc["Encoder (Qwen3-Emb-4B)"].append(corr(Zj[rest] @ eb_posterior(Zj[lab], yn, Bte_e[k], t2_e, sig2), ys[rest]))
                    acc["PanelTwin"].append(corr(Zj[rest] @ eb_posterior(Zj[lab], yn, Bte_pt[k], t2_pt, sig2), ys[rest]))
                for m, vals in acc.items():
                    rec.append((m, str(j), cl, n, float(np.mean(vals))))
    df = pd.DataFrame(rec, columns=["method", "item", "cluster", "n", "r"])
    piv = df.pivot_table(index="method", columns="n", values="r", aggfunc="mean")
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
            mu, lo, hi = cluster_boot(d_, xa.loc[com, "cluster"].values)
            summ["paired"][f"PanelTwin vs {b}"][str(n)] = dict(delta=round(mu, 4), lo=round(lo, 4), hi=round(hi, 4), win=round(float((d_ > 0).mean()), 4))
    return summ


def main():
    torch.set_num_threads(6)
    km = json.load(open(os.path.join(COLAB_OUT, "key_orders.json")))
    pew_it = pd.read_parquet(os.path.join(BUNDLE, "pew_w42_items.parquet"))
    ipip_it = pd.read_parquet(os.path.join(BUNDLE, "ipip16pf_items.parquet"))
    dst_pew, dst_ipip = pew_it["qid"].tolist(), ipip_it["qid"].tolist()
    qemb = np.load(os.path.join(COLAB_OUT, "qwen_emb4b_all.npz"))
    emb_pew = align_by_keys(qemb["pew_w42"], km["pew_qids"], dst_pew, "emb_pew").astype(np.float64)
    emb_ipip = align_by_keys(qemb["ipip16pf"], km["ipip_qids"], dst_ipip, "emb_ipip").astype(np.float64)
    qpew = align_npz_dict(np.load(os.path.join(COLAB_OUT, "qwen8b_indep_pew_w42.npz")), lambda k: (km["pew_qids"], dst_pew))
    qipip = align_npz_dict(np.load(os.path.join(COLAB_OUT, "qwen8b_indep_ipip16pf.npz")), lambda k: (km["ipip_qids"], dst_ipip))
    res = dict(
        pew_atp_w42=eval_indep("pew_atp_w42", np.load(os.path.join(BUNDLE, "pew_w42_Y.npy")), pew_it, "battery", qpew, emb_pew, 12, 10),
        ipip16pf_item_cv=eval_indep("ipip16pf_item", np.load(os.path.join(BUNDLE, "ipip16pf_Y.npy")), ipip_it, "qid", qipip, emb_ipip, 16, 10),
        ipip16pf_trait_holdout=eval_indep("ipip16pf_trait_holdout", np.load(os.path.join(BUNDLE, "ipip16pf_Y.npy")), ipip_it, "trait", qipip, emb_ipip, 16, 16),
    )
    json.dump(res, open(os.path.join(OUT, "rev5e_independent_panels.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
