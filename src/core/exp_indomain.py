"""E1 域内主实验（Twin-2K-500，10 折分组交叉验证）。

方法：
  仅面板(先验0) | TF-IDF | 编码器基线(enc_*) | LLM 各单一读法 | LLM 内部选优(单一)
  PanelTwin(集成)：在 V1+V2 共 28 个表示上贪心集成，只在训练题上选
  PanelTwin-FT：LoRA 微调（仅 template 粒度有逐折预测）
  PanelTwin-FT+集成：两者载荷等权平均（事先固定，不调权重）
  Oracle：留出题用自身全部作答拟合载荷（上限）
输出：results/final/indomain_<group>.parquet（逐题逐方法逐设置的 r）
      results/final/indomain_<group>_loadings.npz（各方法留出题的预测载荷，供消融/异质性分析）
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from common import (D, NS, REPS, RES, ROOT, V1, V2, corr, extra_candidates, featurize,
                    few_shot, greedy_ensemble, item_loadings, load_twin, make_groups,
                    soft_impute, text_to_loadings, zero_shot_r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="template", choices=["template", "qid", "block"])
    ap.add_argument("--d", type=int, default=D)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    items, Y, M, Ys, _ = load_twin()
    texts = items["text"].tolist()
    groups = make_groups(items, args.group)
    enc = extra_candidates("enc_")
    EMB = {nm: np.load(f"{ROOT}/{nm}.npy") for nm in V1 + V2 + enc}
    rng = np.random.default_rng(0)
    rec, load_store = [], {}
    n_folds = min(10, len(np.unique(groups)))

    for fold, (tr, te) in enumerate(GroupKFold(n_splits=n_folds).split(Ys.T, groups=groups)):
        Z = soft_impute(Ys[:, tr], M[:, tr], args.d)
        Btr, R2tr = item_loadings(Z, Ys[:, tr], M[:, tr])
        _, R2or = item_loadings(Z, Ys[:, te], M[:, te])
        Bor, _ = item_loadings(Z, Ys[:, te], M[:, te])
        sigma2 = float(np.median(1 - R2tr))
        g_tr = groups[tr]

        cands = {}
        Ftr, Fte = featurize("tfidf", tr, te, texts=texts)
        cands["TF-IDF"] = text_to_loadings(Ftr, Fte, Btr, g_tr)
        for nm, E in EMB.items():
            Ftr, Fte = featurize("emb", tr, te, E=E)
            cands[nm] = text_to_loadings(Ftr, Fte, Btr, g_tr)
        score = {nm: zero_shot_r(Z, Ys, M, tr, c[1]) for nm, c in cands.items()}
        best_single = max(V1 + V2, key=score.get)
        chosen = greedy_ensemble({k: cands[k] for k in V1 + V2}, Z, Ys, M, tr)
        ens = (np.mean([cands[k][0] for k in chosen], 0), np.mean([cands[k][1] for k in chosen], 0))

        methods = {"TF-IDF": cands["TF-IDF"], "LLM-单一(内部选优)": cands[best_single],
                   "PanelTwin": ens}
        for nm in enc:
            methods[f"编码器:{nm[4:]}"] = cands[nm]
        for nm in V1 + V2:
            methods[f"读法:{nm}"] = cands[nm]
        if args.group == "template" and args.d == 32:
            L = np.load(f"{ROOT}/lora_pred_A_{fold}.npz")
            assert (L["te"].astype(int) == te).all(), "LoRA 折划分不一致"
            methods["PanelTwin-FT"] = (L["B_ft"], ens[1])
            methods["PanelTwin-FT+集成"] = ((L["B_ft"] + ens[0]) / 2, ens[1])

        tau2 = {nm: np.maximum(((Btr - c[1]) ** 2).mean(0), 1e-6) for nm, c in methods.items()}
        tau2_zero = (Btr ** 2).mean(0)
        main_methods = [m for m in methods if not m.startswith("读法:")]

        for k, j in enumerate(te):
            obs = np.where(M[:, j])[0]
            Zj, ys, y_raw = Z[obs], Ys[obs, j], Y[obs, j]
            g = groups[j]
            rec.append(("Oracle", j, g, 0, float(np.sqrt(max(R2or[k], 0)))))
            for nm, (Bte, _) in methods.items():
                rec.append((nm, j, g, 0, corr(Zj @ Bte[k], ys)))
            priors = {"仅面板(先验0)": (Zj, None, tau2_zero)}
            for nm in main_methods:
                priors[nm] = (Zj, methods[nm][0][k], tau2[nm])
            for nm, n, r in few_shot(Zj, y_raw, ys, priors, sigma2, NS, REPS, rng):
                rec.append((nm, j, g, n, r))
        load_store[fold] = dict(te=te, **{f"B::{nm}": methods[nm][0] for nm in main_methods},
                                oracle=Bor)
        print(f"  fold {fold}: 留出 {len(te)} 题；单一 {best_single}；集成 {chosen}", flush=True)

    df = pd.DataFrame(rec, columns=["method", "item", "cluster", "n", "r"])
    tag = f"indomain_{args.group}{'_d' + str(args.d) if args.d != 32 else ''}{args.tag}"
    df.to_parquet(f"{RES}/{tag}.parquet")
    np.savez(f"{RES}/{tag}_loadings.npz",
             **{f"f{f}_{k}": v for f, dct in load_store.items() for k, v in dct.items()})
    piv = df[~df.method.str.startswith("读法:")].pivot_table(
        index="method", columns="n", values="r", aggfunc="mean")
    print(f"\n[{tag}] 平均 r：")
    print(piv.round(3).sort_values(0, ascending=False).to_string())


if __name__ == "__main__":
    main()
