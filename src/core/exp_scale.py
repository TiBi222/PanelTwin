"""E7 骨干规模消融：Qwen3-1.7B / 4B / 8B，读法集合完全相同（5 种读法 × 3 个相对深度）。
每个规模：在其 15 个表示上做与主方法相同的训练题内贪心集成；
报告域内（模板分组 10 折）与外部（Mega）零样本及 n ∈ {10, 25, 50} 少样本。
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold

from common import (D, REPS, RES, ROOT, corr, featurize, few_shot, greedy_ensemble,
                    item_loadings, load_twin, make_groups, soft_impute, text_to_loadings,
                    zero_shot_r, zstd)

NS_S = (10, 25, 50)


def reps_for(tag):
    names = sorted(os.path.basename(f)[:-4] for f in glob.glob(f"{ROOT}/scale_{tag}_*.npy"))
    return [n for n in names if os.path.exists(f"{ROOT}/mega_{n}.npy")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    names = reps_for(args.tag)
    assert len(names) == 15, f"{args.tag} 表示数 {len(names)} != 15"
    items, Y, M, Ys, pids = load_twin()
    groups = make_groups(items, "template")
    E = {nm: np.load(f"{ROOT}/{nm}.npy") for nm in names}
    Em = {nm: np.load(f"{ROOT}/mega_{nm}.npy") for nm in names}
    rng = np.random.default_rng(0)
    rec = []

    # 域内
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=10).split(Ys.T, groups=groups)):
        Z = soft_impute(Ys[:, tr], M[:, tr], D)
        Btr, R2tr = item_loadings(Z, Ys[:, tr], M[:, tr])
        sigma2 = float(np.median(1 - R2tr))
        cands = {}
        for nm in names:
            Ftr, Fte = featurize("emb", tr, te, E=E[nm])
            cands[nm] = text_to_loadings(Ftr, Fte, Btr, groups[tr])
        chosen = greedy_ensemble(cands, Z, Ys, M, tr)
        Bte = np.mean([cands[k][0] for k in chosen], 0)
        Bcv = np.mean([cands[k][1] for k in chosen], 0)
        tau2 = np.maximum(((Btr - Bcv) ** 2).mean(0), 1e-6)
        for k, j in enumerate(te):
            obs = np.where(M[:, j])[0]
            Zj, ys = Z[obs], Ys[obs, j]
            rec.append(("域内", j, groups[j], 0, corr(Zj @ Bte[k], ys)))
            for nm, n, r in few_shot(Zj, Y[obs, j], ys, {"x": (Zj, Bte[k], tau2)}, sigma2, NS_S, REPS, rng):
                rec.append(("域内", j, groups[j], n, r))

    # 外部
    tr = np.arange(Y.shape[1])
    Z = soft_impute(Ys, M, D)
    Btr, R2tr = item_loadings(Z, Ys, M)
    sigma2 = float(np.median(1 - R2tr))
    cands = {}
    for nm in names:
        mu, sd = E[nm].mean(0), E[nm].std(0) + 1e-6
        p = PCA(64, random_state=0).fit((E[nm] - mu) / sd)
        A, B = p.transform((E[nm] - mu) / sd), p.transform((Em[nm] - mu) / sd)
        m, s = A.mean(0), A.std(0) + 1e-9
        cands[nm] = text_to_loadings((A - m) / s, (B - m) / s, Btr, groups)
    chosen = greedy_ensemble(cands, Z, Ys, M, tr)
    Bn = np.mean([cands[k][0] for k in chosen], 0)
    Bcv = np.mean([cands[k][1] for k in chosen], 0)
    tau2 = np.maximum(((Btr - Bcv) ** 2).mean(0), 1e-6)
    mitems = pd.read_parquet(f"{ROOT}/mega_items.parquet").reset_index(drop=True)
    mlong = pd.read_parquet(f"{ROOT}/mega_long.parquet")
    pid2row = {p: i for i, p in enumerate(pids)}
    mlong = mlong[mlong["pid"].isin(pid2row)]
    by = {k: g for k, g in mlong.groupby("item")}
    for j, row in mitems.iterrows():
        g = by.get(row["item"])
        if g is None or g["y"].std() < 1e-9 or len(g) < 60:
            continue
        rows = np.array([pid2row[p] for p in g["pid"]])
        y_raw = g["y"].values.astype(float)
        ys, Zj = zstd(y_raw), Z[rows]
        rec.append(("外部", row["item"], row["study"], 0, corr(Zj @ Bn[j], ys)))
        for nm, n, r in few_shot(Zj, y_raw, ys, {"x": (Zj, Bn[j], tau2)}, sigma2, NS_S, REPS, rng):
            rec.append(("外部", row["item"], row["study"], n, r))

    df = pd.DataFrame(rec, columns=["split", "item", "cluster", "n", "r"]).assign(backbone=args.tag)
    df["item"] = df["item"].astype(str)        # 域内为整数题号、外部为字符串键
    df["cluster"] = df["cluster"].astype(str)
    df.to_parquet(f"{RES}/scale_{args.tag}.parquet")
    print(args.tag, "外部集成成员:", chosen)
    print(df.pivot_table(index="split", columns="n", values="r").round(3).to_string())


if __name__ == "__main__":
    main()
