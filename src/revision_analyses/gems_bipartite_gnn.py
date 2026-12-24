"""Revision R1 - Experiment 5A (Fixed): True Residual Bipartite GNN (GEMS, Suh et al. ACL 2026)
across Twin-2K-500 (10-fold template CV), Mega-Study external set E (zero-shot, few-shot,
and fusion), and both Independent Panels (Pew ATP W42 & OpenPsychometrics 16PF).

Uses 2-layer Residual Signed Bipartite Message Passing with LayerNorm so training
reconstructs observed responses faithfully (no vanishing gradient collapse), followed
by grouped-CV ridge mapping from frozen LLM states (L36 mean-pool and Qwen3-Emb-4B)
into the learned GNN item-node embedding space.
"""
import json
import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import GroupKFold

from exp_rev1_fair_baselines import (
    KAPPAS, MAIN_TWIN, OUT, W_GRID,
    cluster_boot, corr, eb_posterior, load_core_data,
    prepare_twin_dataset, signflip_p, zstd,
)
from exp_rev5_gpu_downstream import (
    BUNDLE, COLAB_OUT, DATA_PT, align_by_keys, align_npz_dict,
    make_twin_groups, pca_feats, text_to_loadings,
)


class ResidualBipartiteGEMS(nn.Module):
    """2-layer Residual Bipartite GNN (GraphSAGE/LightGCN-style signed message passing
    with LayerNorm) learning respondent nodes U and item nodes V on observed panel responses."""
    def __init__(self, n_users, n_items, dim=32, n_layers=2):
        super().__init__()
        self.U0 = nn.Parameter(torch.randn(n_users, dim) * 0.25)
        self.V0 = nn.Parameter(torch.randn(n_items, dim) * 0.25)
        self.Wu = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(n_layers)])
        self.Wv = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(n_layers)])
        self.ln_u = nn.ModuleList([nn.LayerNorm(dim) for _ in range(n_layers)])
        self.ln_v = nn.ModuleList([nn.LayerNorm(dim) for _ in range(n_layers)])
        self.scale = nn.Parameter(torch.tensor(0.2))

    def forward(self, A_norm):
        u, v = self.U0, self.V0
        for wu, wv, lnu, lnv in zip(self.Wu, self.Wv, self.ln_u, self.ln_v):
            msg_u = A_norm @ v
            msg_v = A_norm.T @ u
            u = lnu(u + wu(msg_u))
            v = lnv(v + wv(msg_v))
        return u, v * self.scale


def fit_true_gems(Ys_tr, M_tr, dim=32, epochs=220, lr=0.025, seed=0):
    torch.manual_seed(seed)
    N, K = Ys_tr.shape
    Y_t = torch.tensor(Ys_tr, dtype=torch.float32)
    M_t = torch.tensor(M_tr.astype(np.float32), dtype=torch.float32)
    deg_u = M_t.sum(1, keepdim=True).clamp(min=1.0).sqrt()
    deg_v = M_t.sum(0, keepdim=True).clamp(min=1.0).sqrt()
    A_norm = (Y_t * M_t) / (deg_u * deg_v)

    model = ResidualBipartiteGEMS(N, K, dim=dim, n_layers=2)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    denom = M_t.sum().clamp(min=1.0)
    for _ in range(epochs):
        opt.zero_grad()
        u, v = model(A_norm)
        pred = u @ v.T
        loss = (((pred - Y_t) ** 2) * M_t).sum() / denom
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        u, v = model(A_norm)
        U_np = u.numpy().astype(np.float64)
        V_np = v.numpy().astype(np.float64)
        # Scale U columns to unit variance and rescale V inversely (preserving U @ V.T exactly)
        sd = np.maximum(U_np.std(0), 1e-6)
        U_np = U_np / sd
        V_np = V_np * sd
        pred_np = U_np @ V_np.T
        r2_tr = 1.0 - float((((pred_np - Ys_tr) ** 2) * M_tr).sum() / max(((Ys_tr ** 2) * M_tr).sum(), 1e-9))
    return U_np, V_np, r2_tr


def main():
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
    qemb_raw = np.load(os.path.join(COLAB_OUT, "qwen_emb4b_all.npz"))
    qemb = dict(
        twin=align_by_keys(qemb_raw["twin"], km["twin_cols"], dst_tw, "emb_tw"),
        mega=align_by_keys(qemb_raw["mega"], km["mega_items"], dst_mg, "emb_mg"),
        pew=align_by_keys(qemb_raw["pew_w42"], km["pew_qids"], dst_pew, "emb_pew"),
        ipip=align_by_keys(qemb_raw["ipip16pf"], km["ipip_qids"], dst_ipip, "emb_ipip"),
    )
    qpew = align_npz_dict(np.load(os.path.join(COLAB_OUT, "qwen8b_indep_pew_w42.npz")), lambda k: (km["pew_qids"], dst_pew))
    qipip = align_npz_dict(np.load(os.path.join(COLAB_OUT, "qwen8b_indep_ipip16pf.npz")), lambda k: (km["ipip_qids"], dst_ipip))

    Y_tw = np.load(os.path.join(DATA_PT, "Y.npy")).astype(np.float64)
    M_tw = ~np.isnan(Y_tw)
    Ys_tw = np.where(M_tw, (Y_tw - np.nanmean(Y_tw, 0)) / np.nanstd(Y_tw, 0), 0.0)
    groups = make_twin_groups(core["items_tw"])

    E_tw_l36, E_mg_l36 = q8["tw_plain_L36"].astype(np.float64), q8["mg_plain_L36"].astype(np.float64)
    E_tw_emb, E_mg_emb = qemb["twin"].astype(np.float64), qemb["mega"].astype(np.float64)
    E_tw_hi, E_mg_hi = q8["tw_high_L30"].astype(np.float64), q8["mg_high_L30"].astype(np.float64)

    # 1. In-domain 10-fold template CV
    print("=== 1. Twin-2K-500 In-Domain 10-fold CV (True Residual Bipartite GNN GEMS) ===", flush=True)
    in_rec, r2s = [], []
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=10).split(Ys_tw.T, groups=groups)):
        U_g, V_g, r2_f = fit_true_gems(Ys_tw[:, tr], M_tw[:, tr], dim=32, epochs=220, seed=fold)
        r2s.append(r2_f)
        for nm, E_all in [("GEMS-GNN (L36 mean-pool)", E_tw_l36),
                          ("GEMS-GNN (Qwen3-Emb-4B)", E_tw_emb),
                          ("GEMS-GNN (High-L30)", E_tw_hi)]:
            Ftr, Fte = pca_feats(E_all[tr], E_all[te])
            V_te, _ = text_to_loadings(Ftr, Fte, V_g, groups[tr])
            P = U_g @ V_te.T
            for k, j in enumerate(te):
                o = M_tw[:, j]
                in_rec.append((nm, str(j), groups[j], corr(P[o, k], Ys_tw[o, j])))
        print(f"  fold {fold}/9 done (train R2={r2_f:.3f}, {time.time()-t0:.1f}s)", flush=True)
    df_in = pd.DataFrame(in_rec, columns=["method", "item", "cluster", "r"])
    df_in.to_parquet(os.path.join(OUT, "rev5a_true_gems_indomain.parquet"), index=False)

    # 2. External Mega-Study (set E): zero-shot + few-shot EB
    print("\n=== 2. External Mega-Study (True Residual Bipartite GNN GEMS) ===", flush=True)
    U_all, V_all, r2_all = fit_true_gems(Ys_tw, M_tw, dim=32, epochs=240, seed=0)
    print(f"  Full-panel GEMS GNN train R2 = {r2_all:.3f}", flush=True)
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

    data = prepare_twin_dataset(core, MAIN_TWIN, restrict_items=core["E_set"])
    rng = np.random.default_rng(2026)
    ext_rec = []
    for d in data:
        j, rows, ys = d["j"], d["rows"], d["ys"]
        Ug = U_all[rows]
        for nm, (V_mg, tau2_g) in priors_mg.items():
            ext_rec.append((nm, d["item"], d["study"], 0, corr(Ug @ V_mg[j], ys)))
        for n in (10, 25, 50, 100):
            labs = [rng.permutation(len(ys))[:n] for _ in range(15)]
            rests = [np.setdiff1d(np.arange(len(ys)), lab) for lab in labs]
            yns = [zstd(d["y"][lab]) for lab in labs]
            for nm, (V_mg, tau2_g) in priors_mg.items():
                rs = [corr(Ug[rests[r]] @ eb_posterior(Ug[labs[r]], yns[r], V_mg[j], tau2_g, sig2_g), ys[rests[r]])
                      for r in range(15)]
                ext_rec.append((nm, d["item"], d["study"], n, float(np.mean(rs))))
    df_ex = pd.DataFrame(ext_rec, columns=["method", "item", "cluster", "n", "r"])
    df_ex.to_parquet(os.path.join(OUT, "rev5a_true_gems_external.parquet"), index=False)

    # 3. Independent Panels (Pew ATP W42 + 16PF)
    indep_gems = {}
    for pname, Y_raw, it_df, gcol, E_l36, E_e, d_rk, nf in [
        ("pew_atp_w42", np.load(os.path.join(BUNDLE, "pew_w42_Y.npy")), pew_it, "battery",
         qpew["plain_L36"].astype(np.float64), qemb["pew"].astype(np.float64), 12, 10),
        ("ipip16pf_item", np.load(os.path.join(BUNDLE, "ipip16pf_Y.npy")), ipip_it, "qid",
         qipip["plain_L36"].astype(np.float64), qemb["ipip"].astype(np.float64), 16, 10),
        ("ipip16pf_trait", np.load(os.path.join(BUNDLE, "ipip16pf_Y.npy")), ipip_it, "trait",
         qipip["plain_L36"].astype(np.float64), qemb["ipip"].astype(np.float64), 16, 16),
    ]:
        Y = Y_raw.astype(np.float64)
        M = ~np.isnan(Y)
        sd = np.where(np.nanstd(Y, 0) > 1e-9, np.nanstd(Y, 0), 1.0)
        Ys = np.where(M, (Y - np.nanmean(Y, 0)) / sd, 0.0)
        grps = it_df[gcol].astype(str).values
        rec_p = []
        for fold, (tr, te) in enumerate(GroupKFold(n_splits=nf).split(Ys.T, groups=grps)):
            Ug, Vg, _ = fit_true_gems(Ys[:, tr], M[:, tr], dim=d_rk, epochs=180, seed=fold)
            for nm, E_in in [("GEMS-GNN (L36)", E_l36), ("GEMS-GNN (Emb-4B)", E_e)]:
                Ftr, Fte = pca_feats(E_in[tr], E_in[te])
                Vte, _ = text_to_loadings(Ftr, Fte, Vg, grps[tr])
                P = Ug @ Vte.T
                for k, j in enumerate(te):
                    o = M[:, j]
                    rec_p.append((nm, str(j), grps[j], corr(P[o, k], Ys[o, j])))
        dfp = pd.DataFrame(rec_p, columns=["method", "item", "cluster", "r"])
        indep_gems[pname] = {}
        for m, g in dfp.groupby("method"):
            mu, lo, hi = cluster_boot(g.r, g.cluster)
            indep_gems[pname][m] = dict(mean=round(mu, 4), lo=round(lo, 4), hi=round(hi, 4))
        print(f"  Indep {pname}: {indep_gems[pname]}", flush=True)

    summary = dict(in_domain_n0={}, external={}, independent_panels=indep_gems,
                   gnn_train_r2_indomain_mean=round(float(np.mean(r2s)), 4),
                   gnn_train_r2_full=round(r2_all, 4))
    print("\n=== SUMMARY: TRUE RESIDUAL BIPARTITE GNN (GEMS) ===")
    for m, g in df_in.groupby("method"):
        mu, lo, hi = cluster_boot(g.r, g.cluster)
        summary["in_domain_n0"][m] = dict(mean=round(mu, 4), lo=round(lo, 4), hi=round(hi, 4))
        print(f"  In-domain {m:28s}: r={mu:.3f} [{lo:.3f}, {hi:.3f}]")
    for (m, n), g in df_ex.groupby(["method", "n"]):
        mu, lo, hi = cluster_boot(g.r, g.cluster)
        summary["external"].setdefault(m, {})[str(int(n))] = dict(mean=round(mu, 4), lo=round(lo, 4), hi=round(hi, 4))
    print(df_ex.pivot_table(index="method", columns="n", values="r").round(3).to_string())
    json.dump(summary, open(os.path.join(OUT, "rev5a_true_gems_summary.json"), "w"), indent=2)
    print(f"Done true GEMS fix in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
