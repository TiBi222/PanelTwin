"""PanelTwin 最终实验的公共组件。所有论文数字都由 final/ 下的脚本生成。

事先固定的协议：
  - 个体因子：soft-impute SVD，d = 32（消融实验另测 8/16/64）
  - 域内评估：10 折 GroupKFold，按题干模板分组（另报 QuestionID 与分块两种粒度）
  - 少样本：n ∈ NS，每档 REPS 次随机抽样；未被抽中的作答者用于评估
  - 指标：每题在评估作答者上的 Pearson r，按题平均
  - 显著性：按聚类（模板组或研究）的配对 bootstrap，B = 2000
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "./data/structtwin/src/pt")
from diag2 import (corr, eb_posterior, featurize, item_loadings,  # noqa: F401
                   make_groups, soft_impute, text_to_loadings, zero_shot_r)
from diag4 import V1, V2, greedy_ensemble  # noqa: F401

ROOT = "./data/structtwin/data/pt"
RES = "./data/structtwin/results/final"
NS = (5, 10, 15, 25, 40, 50, 75, 100, 150, 200)
REPS = 5
D = 32
os.makedirs(RES, exist_ok=True)


def load_twin():
    items = pd.read_parquet(f"{ROOT}/items.parquet")
    Y = np.load(f"{ROOT}/Y.npy").astype(np.float64)
    M = ~np.isnan(Y)
    Ys = np.where(M, (Y - np.nanmean(Y, 0)) / np.nanstd(Y, 0), 0.0)
    pids = np.load(f"{ROOT}/pids.npy")
    return items, Y, M, Ys, pids


def emb_path(name, mega=False):
    """V1/V2 名称 -> 文件路径；其他名称（编码器、规模实验）按 data/pt/<name>.npy。"""
    if not mega:
        return f"{ROOT}/{name}.npy"
    if name.startswith("item_"):
        return f"{ROOT}/mega_{name}.npy"
    if name.startswith("item2_"):
        return f"{ROOT}/mega_{name}.npy"
    return f"{ROOT}/mega_{name}.npy"


def extra_candidates(prefix):
    """列出已抽取好的额外表示（编码器 enc_*、规模 scale_*），Twin 与 Mega 两侧都存在才返回。"""
    out = []
    for f in sorted(glob.glob(f"{ROOT}/{prefix}*.npy")):
        nm = os.path.basename(f)[:-4]
        if os.path.exists(emb_path(nm, mega=True)):
            out.append(nm)
    return out


def zstd(x):
    s = np.std(x)
    return (x - x.mean()) / s if s > 1e-9 else np.zeros_like(x)


def few_shot(Zj, y_raw, ys, priors, sigma2, ns, reps, rng, extra=None):
    """对单道题做少样本评估。
    priors: {方法名: (b0, tau2)}，b0=None 表示先验均值为 0。
    extra : {方法名: 函数(lab, rest) -> r}，用于孪生直接预测等非 EB 方法。
    返回 [(方法名, n, r)]，同一 (n, rep) 的抽样对所有方法相同。"""
    out = []
    N = len(ys)
    D_ = Zj.shape[1]
    for n in ns:
        if n >= N - 30:
            continue
        acc = {}
        for _ in range(reps):
            perm = rng.permutation(N)
            lab, rest = perm[:n], perm[n:]
            yn = zstd(y_raw[lab])
            for nm, (X, b0, tau2) in priors.items():
                b0v = np.zeros(X.shape[1]) if b0 is None else b0
                b = eb_posterior(X[lab], yn, b0v, tau2, sigma2)
                acc.setdefault(nm, []).append(corr(X[rest] @ b, ys[rest]))
            for nm, fn in (extra or {}).items():
                acc.setdefault(nm, []).append(fn(lab, rest))
        for nm, v in acc.items():
            out.append((nm, n, float(np.mean(v))))
    return out


def cluster_boot(diff, clusters, B=2000, seed=0):
    """配对差值按聚类重抽样，返回 (均值, 下界, 上界)。"""
    diff, clusters = np.asarray(diff), np.asarray(clusters)
    us = np.unique(clusters)
    idx = [np.where(clusters == u)[0] for u in us]
    sums = np.array([diff[i].sum() for i in idx])
    cnts = np.array([len(i) for i in idx])
    rng = np.random.default_rng(seed)
    bs = np.empty(B)
    for b in range(B):
        pick = rng.integers(0, len(us), len(us))
        bs[b] = sums[pick].sum() / cnts[pick].sum()
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)
