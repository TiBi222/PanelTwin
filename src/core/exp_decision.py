"""E4 决策价值实验（Mega-Study 新题；孪生 = GPT-4.1 温度 0 等，先验 = PanelTwin）。

(a) 精准定向：在评估作答者中，按预测分数选前 20%，lift = 选中者真实标准化作答均值 − 评估样本均值
    （单位：标准差）。n = 0 用零样本预测；n > 0 用经验贝叶斯后验（与 exp_fusion 同一套留一研究校准）。
(b) PPI++ 总体均值：随机标注 n 人，其余为未标注；预测器只用零样本预测（不使用该题的任何标注，避免重复使用）。
    估计量 θ̂ = λᵀ mean_unl(F) + mean_lab(y − λᵀF)，λ 为 PPI++ 功效调优系数（多预测器时为收缩后的回归系数）。
    指标：95% CI 覆盖率、平均宽度、等效样本量倍数 = (经典 CI 宽度 / 本方法 CI 宽度)²。
"""
import argparse
import pickle

import numpy as np
import pandas as pd

from common import RES, corr, eb_posterior, zstd

NS_T = (0, 10, 25, 50, 100)
NS_P = (25, 50, 100, 200)
REPS_T, REPS_P = 20, 200


def lift(pred, ys, frac=0.2):
    k = max(1, int(round(frac * len(ys))))
    sel = np.argsort(-pred, kind="stable")[:k]
    return float(ys[sel].mean() - ys.mean())


def ppi_mean(y_lab, F_lab, F_unl):
    """多预测器 PPI++；F 为 (样本, 预测器数)。返回 (估计, 标准误)。"""
    n, N = len(y_lab), len(F_unl)
    Fc = F_lab - F_lab.mean(0)
    S = Fc.T @ Fc / (n - 1) + 1e-9 * np.eye(F_lab.shape[1])
    cyf = Fc.T @ (y_lab - y_lab.mean()) / (n - 1)
    lam = np.linalg.solve(S, cyf) / (1 + n / N)
    theta = lam @ F_unl.mean(0) + np.mean(y_lab - F_lab @ lam)
    var = np.var(y_lab - F_lab @ lam, ddof=1) / n + lam @ np.cov(F_unl.T, ddof=1).reshape(len(lam), len(lam)) @ lam / N
    return float(theta), float(np.sqrt(max(var, 1e-12)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--twin", default="temperature_zero_2025-07-31")
    ap.add_argument("--prior", default="PanelTwin")
    args = ap.parse_args()
    tag = f"{args.twin}__{args.prior}"
    P = np.load(f"{RES}/mega_priors.npz", allow_pickle=True)
    Z, pids = P["Z"], P["pids"]
    B0, tau2_pt, tau2_zero = P[f"B::{args.prior}"], P[f"tau2::{args.prior}"], P["tau2_zero"]
    D = Z.shape[1]
    pid2row = {p: i for i, p in enumerate(pids)}
    zs = pickle.load(open(f"{RES}/fusion_zeroshot_{tag}.pkl", "rb"))
    items, kappa = zs["items"], zs["kappa"]
    mitems = pd.read_parquet("./data/structtwin/data/pt/mega_items.parquet")
    study = dict(zip(mitems["item"], mitems["study"]))
    jidx = {it: i for i, it in enumerate(mitems["item"])}

    keys = list(items)
    st = np.array([study[k] for k in keys])
    a_full, s2_full = [], []
    for k in keys:
        d = items[k]
        rows = np.array([pid2row[p] for p in d["pid"]])
        X = np.column_stack([Z[rows], d["t"]])
        coef, *_ = np.linalg.lstsq(X, zstd(d["y"]), rcond=None)
        a_full.append(coef[-1])
        s2_full.append(np.mean((zstd(d["y"]) - X @ coef) ** 2))
    a_full, s2_full = np.array(a_full), np.array(s2_full)

    rng = np.random.default_rng(0)
    trec, prec = [], []
    for i, k in enumerate(keys):
        d = items[k]
        other = st != st[i]
        sigma2, ta2 = float(np.median(s2_full[other])), max(a_full[other].var(), 1e-4)
        a0 = float(a_full[other].mean())
        rows = np.array([pid2row[p] for p in d["pid"]])
        Zj, y, ys, t = Z[rows], d["y"], zstd(d["y"]), d["t"]
        X = np.column_stack([Zj, t])
        p_pt = Zj @ B0[jidx[k]]
        beta0 = d["c"] * np.r_[d["w"] / max(np.std(p_pt), 1e-9) * B0[jidx[k]], 1 - d["w"]]
        tau2_f = kappa[st[i]] * np.r_[tau2_pt, ta2]
        N = len(y)

        # (a) 精准定向
        for n in NS_T:
            if n >= N - 30:
                continue
            acc = {}
            for _ in range(REPS_T if n > 0 else 1):
                perm = rng.permutation(N)
                lab, rest = perm[:n], perm[n:]
                if n == 0:
                    preds = {"孪生(直接)": t, args.prior: p_pt, "融合": d["fused"]}
                else:
                    yn = zstd(y[lab])
                    preds = {
                        "孪生(直接)": t,
                        args.prior: Zj @ eb_posterior(Zj[lab], yn, B0[jidx[k]], tau2_pt, sigma2),
                        "仅面板(先验0)": Zj @ eb_posterior(Zj[lab], yn, np.zeros(D), tau2_zero, sigma2),
                        "孪生+面板(先验0)": X @ eb_posterior(X[lab], yn, np.r_[np.zeros(D), a0],
                                                         np.r_[tau2_zero, ta2], sigma2),
                        "融合": X @ eb_posterior(X[lab], yn, beta0, tau2_f, sigma2),
                    }
                for nm, pr in preds.items():
                    acc.setdefault(nm, []).append(lift(pr[rest], ys[rest]))
            for nm, v in acc.items():
                trec.append((nm, k, st[i], n, float(np.mean(v))))

        # (b) PPI++
        theta = y.mean()
        Fs = {"孪生(直接)": d["t_raw"][:, None], args.prior: p_pt[:, None], "融合": d["fused"][:, None],
              "孪生+PanelTwin(双预测器)": np.column_stack([d["t_raw"], p_pt])}
        for n in NS_P:
            if n >= N - 30:
                continue
            for _ in range(REPS_P):
                perm = rng.permutation(N)
                lab, unl = perm[:n], perm[n:]
                se0 = y[lab].std(ddof=1) / np.sqrt(n)
                est = {"经典": (y[lab].mean(), se0)}
                for nm, F in Fs.items():
                    est[nm] = ppi_mean(y[lab], F[lab], F[unl])
                for nm, (th, se) in est.items():
                    prec.append((nm, k, st[i], n, float(abs(th - theta) <= 1.96 * se),
                                 float(2 * 1.96 * se), float(2 * 1.96 * se0)))

    T = pd.DataFrame(trec, columns=["method", "item", "cluster", "n", "lift"])
    Pp = pd.DataFrame(prec, columns=["method", "item", "cluster", "n", "cover", "width", "width_classical"])
    T.to_parquet(f"{RES}/decision_targeting_{tag}.parquet")
    Pp.to_parquet(f"{RES}/decision_ppi_{tag}.parquet")
    print("精准定向 lift@20%（标准差单位）：")
    print(T.pivot_table(index="method", columns="n", values="lift").round(3).to_string())
    g = Pp.groupby(["method", "n"]).agg(cover=("cover", "mean"), width=("width", "mean"),
                                        wc=("width_classical", "mean")).reset_index()
    g["ess"] = (g["wc"] / g["width"]) ** 2
    print("\nPPI++：覆盖率 / 平均宽度 / 等效样本量倍数")
    print(g.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
