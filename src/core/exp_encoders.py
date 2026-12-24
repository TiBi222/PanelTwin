"""E6 文本编码器基线：专用嵌入模型（Qwen3-Embedding-0.6B/4B、BGE-M3）各自作为单一表示，
与 PanelTwin 走完全相同的“文本 -> 载荷”岭回归与经验贝叶斯流程。
报告域内（模板分组 10 折）与外部（Mega）零样本及 n ∈ {10, 25, 50} 少样本。
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold

from common import (D, REPS, RES, ROOT, corr, extra_candidates, featurize, few_shot,
                    item_loadings, load_twin, make_groups, soft_impute, text_to_loadings, zstd)

NS_S = (10, 25, 50)


def main():
    names = extra_candidates("enc_")
    assert names, "没有找到编码器表示"
    items, Y, M, Ys, pids = load_twin()
    groups = make_groups(items, "template")
    E = {nm: np.load(f"{ROOT}/{nm}.npy") for nm in names}
    Em = {nm: np.load(f"{ROOT}/mega_{nm}.npy") for nm in names}
    rng = np.random.default_rng(0)
    rec = []
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=10).split(Ys.T, groups=groups)):
        Z = soft_impute(Ys[:, tr], M[:, tr], D)
        Btr, R2tr = item_loadings(Z, Ys[:, tr], M[:, tr])
        sigma2 = float(np.median(1 - R2tr))
        for nm in names:
            Ftr, Fte = featurize("emb", tr, te, E=E[nm])
            Bte, Bcv = text_to_loadings(Ftr, Fte, Btr, groups[tr])
            tau2 = np.maximum(((Btr - Bcv) ** 2).mean(0), 1e-6)
            for k, j in enumerate(te):
                obs = np.where(M[:, j])[0]
                Zj, ys = Z[obs], Ys[obs, j]
                rec.append((nm, "域内", j, groups[j], 0, corr(Zj @ Bte[k], ys)))
                for _, n, r in few_shot(Zj, Y[obs, j], ys, {"x": (Zj, Bte[k], tau2)}, sigma2, NS_S, REPS, rng):
                    rec.append((nm, "域内", j, groups[j], n, r))
        print(f"  fold {fold} 完成", flush=True)

    Z = soft_impute(Ys, M, D)
    Btr, R2tr = item_loadings(Z, Ys, M)
    sigma2 = float(np.median(1 - R2tr))
    mitems = pd.read_parquet(f"{ROOT}/mega_items.parquet").reset_index(drop=True)
    mlong = pd.read_parquet(f"{ROOT}/mega_long.parquet")
    pid2row = {p: i for i, p in enumerate(pids)}
    mlong = mlong[mlong["pid"].isin(pid2row)]
    by = {k: g for k, g in mlong.groupby("item")}
    for nm in names:
        mu, sd = E[nm].mean(0), E[nm].std(0) + 1e-6
        p = PCA(64, random_state=0).fit((E[nm] - mu) / sd)
        A, B = p.transform((E[nm] - mu) / sd), p.transform((Em[nm] - mu) / sd)
        m, s = A.mean(0), A.std(0) + 1e-9
        Bn, Bcv = text_to_loadings((A - m) / s, (B - m) / s, Btr, groups)
        tau2 = np.maximum(((Btr - Bcv) ** 2).mean(0), 1e-6)
        for j, row in mitems.iterrows():
            g = by.get(row["item"])
            if g is None or g["y"].std() < 1e-9 or len(g) < 60:
                continue
            rows = np.array([pid2row[q] for q in g["pid"]])
            y_raw = g["y"].values.astype(float)
            ys, Zj = zstd(y_raw), Z[rows]
            rec.append((nm, "外部", row["item"], row["study"], 0, corr(Zj @ Bn[j], ys)))
            for _, n, r in few_shot(Zj, y_raw, ys, {"x": (Zj, Bn[j], tau2)}, sigma2, NS_S, REPS, rng):
                rec.append((nm, "外部", row["item"], row["study"], n, r))

    df = pd.DataFrame(rec, columns=["encoder", "split", "item", "cluster", "n", "r"])
    df["item"] = df["item"].astype(str)        # 域内为整数题号、外部为字符串键
    df["cluster"] = df["cluster"].astype(str)
    df.to_parquet(f"{RES}/encoders.parquet")
    print(df.pivot_table(index=["encoder", "split"], columns="n", values="r").round(3).to_string())


if __name__ == "__main__":
    main()
