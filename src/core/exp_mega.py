"""E2 外部验证（Mega-Study 新研究的新题）：先验构建 + 非融合方法 + 官方孪生直接预测。

训练侧只用 Twin-2K-500 的 658 题；所有选择（选层、集成、alpha）在训练题内部完成。
输出：results/final/mega_main.parquet（逐题逐方法逐 n 的 r）
      results/final/mega_priors.npz（Z、各方法新题载荷、tau2 等，供融合与决策实验复用）
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

import sys
sys.path.insert(0, "./data/structtwin/src/pt")
from load_official import load_predictions

from common import (D, NS, REPS, RES, ROOT, V1, V2, corr, emb_path, extra_candidates,
                    few_shot, greedy_ensemble, item_loadings, load_twin, make_groups,
                    soft_impute, text_to_loadings, zero_shot_r, zstd)

OFFICIAL = [
    "temperature_zero_2025-07-31", "with_reasoning_2025-08-01", "GPT5_2025-08-11",
    "gemini_3_pro_2025-12-04", "persona_summary_2025-08-01", "gemini_2025-08-27",
    "deepseek_2025-08-25", "full_persona_fine_tuned_temperature_0_2025-09-18",
    "demographics_only_2025-07-31", "centaur_persona_summary_2025-09-28",
    "llama_persona_summary_2025-09-29",
]


def feats(E_tr, E_new, n_comp=64):
    mu, sd = E_tr.mean(0), E_tr.std(0) + 1e-6
    p = PCA(n_comp, random_state=0).fit((E_tr - mu) / sd)
    A, B = p.transform((E_tr - mu) / sd), p.transform((E_new - mu) / sd)
    m, s = A.mean(0), A.std(0) + 1e-9
    return (A - m) / s, (B - m) / s


def feats_tfidf(t_tr, t_new, n_comp=64):
    v = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2).fit(t_tr)
    Xtr, Xnew = v.transform(t_tr), v.transform(t_new)
    s = TruncatedSVD(n_comp, random_state=0).fit(Xtr)
    A, B = s.transform(Xtr), s.transform(Xnew)
    m, sd = A.mean(0), A.std(0) + 1e-9
    return (A - m) / sd, (B - m) / sd


def main():
    items, Y, M, Ys, pids = load_twin()
    tr = np.arange(Y.shape[1])
    groups = make_groups(items, "template")
    Z = soft_impute(Ys, M, D)
    Btr, R2tr = item_loadings(Z, Ys, M)
    sigma2 = float(np.median(1 - R2tr))
    pid2row = {p: i for i, p in enumerate(pids)}

    mitems = pd.read_parquet(f"{ROOT}/mega_items.parquet").reset_index(drop=True)
    mlong = pd.read_parquet(f"{ROOT}/mega_long.parquet")
    mlong = mlong[mlong["pid"].isin(pid2row)]

    enc = extra_candidates("enc_")
    cands = {}
    Ftr, Fnew = feats_tfidf(items["text"].tolist(), mitems["text"].tolist())
    cands["TF-IDF"] = text_to_loadings(Ftr, Fnew, Btr, groups)
    for nm in V1 + V2 + enc:
        Ftr, Fnew = feats(np.load(emb_path(nm)), np.load(emb_path(nm, mega=True)))
        cands[nm] = text_to_loadings(Ftr, Fnew, Btr, groups)
    score = {nm: zero_shot_r(Z, Ys, M, tr, c[1]) for nm, c in cands.items()}
    best_single = max(V1 + V2, key=score.get)
    chosen = greedy_ensemble({k: cands[k] for k in V1 + V2}, Z, Ys, M, tr)
    ens = (np.mean([cands[k][0] for k in chosen], 0), np.mean([cands[k][1] for k in chosen], 0))
    L = np.load(f"{ROOT}/lora_pred_A_mega.npz")
    assert L["B_ft"].shape[0] == len(mitems)
    methods = {"TF-IDF": cands["TF-IDF"], "LLM-单一(内部选优)": cands[best_single], "PanelTwin": ens,
               "PanelTwin-FT": (L["B_ft"], ens[1]), "PanelTwin-FT+集成": ((L["B_ft"] + ens[0]) / 2, ens[1])}
    for nm in enc:
        methods[f"编码器:{nm[4:]}"] = cands[nm]
    tau2 = {nm: np.maximum(((Btr - c[1]) ** 2).mean(0), 1e-6) for nm, c in methods.items()}
    tau2_zero = (Btr ** 2).mean(0)
    print(f"单一最佳 {best_single}；集成 {chosen}；编码器 {enc}", flush=True)

    # 官方孪生（列匹配缓存复用）
    cache, official = {}, {}
    for cfg in OFFICIAL:
        parts = [load_predictions(st, cfg, mlong, cache) for st in mitems.study.unique()]
        parts = [p for p in parts if p is not None]
        official[cfg] = pd.concat(parts).groupby(["pid", "item"])["pred"].mean()
    off_long = pd.concat([s.rename("pred").reset_index().assign(cfg=c) for c, s in official.items()])
    off_long.to_parquet(f"{RES}/mega_official_long.parquet")

    rng = np.random.default_rng(0)
    rec = []
    by_item = {k: g for k, g in mlong.groupby("item")}
    for j, row in mitems.iterrows():
        g = by_item.get(row["item"])
        if g is None or g["y"].std() < 1e-9 or len(g) < 60:
            continue
        rows = np.array([pid2row[p] for p in g["pid"]])
        y_raw = g["y"].values.astype(float)
        ys = zstd(y_raw)
        Zj = Z[rows]
        base = (row["item"], row["study"])
        for nm, (Bn, _) in methods.items():
            rec.append((nm, *base, 0, corr(Zj @ Bn[j], ys)))
        tw = {}
        for cfg, s in official.items():
            p = s.reindex(pd.MultiIndex.from_arrays([g["pid"].values, np.repeat(row["item"], len(g))])).values
            if np.isfinite(p).sum() >= 30:
                ok = np.isfinite(p)
                rec.append((f"孪生:{cfg}", *base, 0, corr(p[ok], ys[ok])))
                tw[cfg] = p
        priors = {"仅面板(先验0)": (Zj, None, tau2_zero)}
        for nm in methods:
            priors[nm] = (Zj, methods[nm][0][j], tau2[nm])
        extra = {}
        for cfg, p in tw.items():
            def fn(lab, rest, p=p):
                ok = np.isfinite(p[rest])
                return corr(p[rest][ok], ys[rest][ok])
            extra[f"孪生:{cfg}"] = fn
        for nm, n, r in few_shot(Zj, y_raw, ys, priors, sigma2, NS, REPS, rng, extra):
            rec.append((nm, *base, n, r))

    df = pd.DataFrame(rec, columns=["method", "item", "cluster", "n", "r"])
    df.to_parquet(f"{RES}/mega_main.parquet")
    np.savez(f"{RES}/mega_priors.npz", Z=Z, pids=pids, Btr=Btr, sigma2=sigma2,
             tau2_zero=tau2_zero, chosen=np.array(chosen), best_single=best_single,
             **{f"B::{nm}": methods[nm][0] for nm in methods},
             **{f"tau2::{nm}": tau2[nm] for nm in methods})
    z = df[df.n == 0].pivot_table(index="item", columns="method", values="r")
    common = z.dropna().index
    print(f"\n零样本（{len(common)} 道所有方法可评估的新题）平均 r：")
    print(z.loc[common].mean().sort_values(ascending=False).round(3).to_string())
    f = df[df.n > 0].pivot_table(index="method", columns="n", values="r")
    print("\n少样本平均 r：")
    print(f.round(3).sort_values(10, ascending=False).to_string())


if __name__ == "__main__":
    main()
