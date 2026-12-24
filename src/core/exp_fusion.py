"""E2b 融合（PanelTwin 先验 × 一种官方孪生），留一研究校准。与 fuse_mega2 方法相同：
  y = [Z, t] β + e；先验均值使先验预测 = c·f，f = w·z(Z b0) + (1-w)·t；
  w、c、σ²、τ²_a、κ 全部只用“其他研究”的题目确定。
--prior 选择 b0：PanelTwin（默认）或 PanelTwin-FT+集成。
额外输出每题零样本的逐人预测（孪生、PanelTwin、融合），供决策实验使用。
"""
import argparse
import pickle

import numpy as np
import pandas as pd

from common import NS, REPS, RES, ROOT, corr, eb_posterior, zstd

KAPPAS = (0.03, 0.1, 0.3, 1.0, 3.0)
W = np.round(np.arange(0, 1.0001, 0.05), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--twin", required=True)
    ap.add_argument("--prior", default="PanelTwin")
    args = ap.parse_args()

    P = np.load(f"{RES}/mega_priors.npz", allow_pickle=True)
    Z, pids, Btr = P["Z"], P["pids"], P["Btr"]
    B0, tau2_pt = P[f"B::{args.prior}"], P[f"tau2::{args.prior}"]
    tau2_zero = P["tau2_zero"]
    D = Z.shape[1]
    pid2row = {p: i for i, p in enumerate(pids)}
    mitems = pd.read_parquet(f"{ROOT}/mega_items.parquet").reset_index(drop=True)
    mlong = pd.read_parquet(f"{ROOT}/mega_long.parquet")
    mlong = mlong[mlong["pid"].isin(pid2row)]
    off = pd.read_parquet(f"{RES}/mega_official_long.parquet")
    off = off[off.cfg == args.twin].set_index(["pid", "item"])["pred"]

    data = []
    for (item, g) in mlong.groupby("item"):
        j = int(np.where(mitems["item"].values == item)[0][0])
        t = off.reindex(pd.MultiIndex.from_arrays([g["pid"].values, np.repeat(item, len(g))])).values
        ok = np.isfinite(t)
        if ok.sum() < 60:
            continue
        g, t = g[ok], t[ok]
        y = g["y"].values.astype(float)
        if np.std(y) < 1e-9:
            continue
        rows = np.array([pid2row[p] for p in g["pid"]])
        data.append(dict(j=j, item=item, study=mitems.loc[j, "study"], rows=rows, pid=g["pid"].values,
                         y=y, ys=zstd(y), t=zstd(t), t_raw=t))
    st = np.array([d["study"] for d in data])

    a_full, s2_full, Rw, PP = [], [], [], []
    for d in data:
        Zj = Z[d["rows"]]
        X = np.column_stack([Zj, d["t"]])
        coef, *_ = np.linalg.lstsq(X, d["ys"], rcond=None)
        a_full.append(coef[-1])
        s2_full.append(np.mean((d["ys"] - X @ coef) ** 2))
        p = Zj @ B0[d["j"]]
        PP.append(p)
        Rw.append([corr(w * zstd(p) + (1 - w) * d["t"], d["ys"]) for w in W])
    a_full, s2_full, Rw = map(np.array, (a_full, s2_full, Rw))

    rng = np.random.default_rng(0)
    draws = [{(n, r): rng.permutation(len(d["ys"]))[:n] for n in NS for r in range(REPS)} for d in data]
    perf, rec, zs_store = {}, [], {}
    for k, d in enumerate(data):
        other = st != d["study"]
        w = W[Rw[other].mean(0).argmax()]
        sl = []
        for kk in np.where(other)[0]:
            ff = w * zstd(PP[kk]) + (1 - w) * data[kk]["t"]
            sl.append(np.cov(ff, data[kk]["ys"])[0, 1] / max(np.var(ff), 1e-9))
        c = float(np.mean(sl))
        sigma2 = float(np.median(s2_full[other]))
        ta2 = max(a_full[other].var(), 1e-4)
        a0 = float(a_full[other].mean())
        Zj, ys, t = Z[d["rows"]], d["ys"], d["t"]
        f = w * zstd(PP[k]) + (1 - w) * t
        X = np.column_stack([Zj, t])
        beta0 = c * np.r_[w / max(np.std(PP[k]), 1e-9) * B0[d["j"]], 1 - w]
        zs_store[d["item"]] = dict(pid=d["pid"], y=d["y"], t_raw=d["t_raw"], t=t,
                                   pt=zstd(PP[k]), fused=f, w=w, c=c)
        base = (d["item"], d["study"])
        rec += [("孪生(直接)", *base, 0, corr(t, ys)), (args.prior, *base, 0, corr(PP[k], ys)),
                ("融合", *base, 0, corr(f, ys))]
        for n in NS:
            if n >= len(ys) - 30:
                continue
            for kap in KAPPAS:
                tau2 = kap * np.r_[tau2_pt, ta2]
                rs = []
                for r in range(REPS):
                    lab = draws[k][(n, r)]
                    rest = np.setdiff1d(np.arange(len(ys)), lab)
                    b = eb_posterior(X[lab], zstd(d["y"][lab]), beta0, tau2, sigma2)
                    rs.append(corr(X[rest] @ b, ys[rest]))
                perf[(k, n, kap)] = float(np.mean(rs))
            acc = {}
            for r in range(REPS):
                lab = draws[k][(n, r)]
                rest = np.setdiff1d(np.arange(len(ys)), lab)
                yn = zstd(d["y"][lab])
                acc.setdefault("孪生(直接)", []).append(corr(t[rest], ys[rest]))
                b = eb_posterior(Zj[lab], yn, B0[d["j"]], tau2_pt, sigma2)
                acc.setdefault(args.prior, []).append(corr(Zj[rest] @ b, ys[rest]))
                b = eb_posterior(Zj[lab], yn, np.zeros(D), tau2_zero, sigma2)
                acc.setdefault("仅面板(先验0)", []).append(corr(Zj[rest] @ b, ys[rest]))
                b = eb_posterior(X[lab], yn, np.r_[np.zeros(D), a0], np.r_[tau2_zero, ta2], sigma2)
                acc.setdefault("孪生+面板(先验0)", []).append(corr(X[rest] @ b, ys[rest]))
            for nm, v in acc.items():
                rec.append((nm, *base, n, float(np.mean(v))))

    chosen = {}
    for s in np.unique(st):
        other = np.where(st != s)[0]
        sc = {kap: np.mean([perf[(k, n, kap)] for k in other for n in (10, 25)
                            if (k, n, kap) in perf]) for kap in KAPPAS}
        chosen[s] = max(sc, key=sc.get)
    for k, d in enumerate(data):
        for n in NS:
            key = (k, n, chosen[d["study"]])
            if key in perf:
                rec.append(("融合", d["item"], d["study"], n, perf[key]))

    df = pd.DataFrame(rec, columns=["method", "item", "cluster", "n", "r"]).assign(
        twin=args.twin, prior=args.prior)
    tag = f"{args.twin}__{args.prior}"
    df.to_parquet(f"{RES}/fusion_{tag}.parquet")
    with open(f"{RES}/fusion_zeroshot_{tag}.pkl", "wb") as fh:
        pickle.dump(dict(items=zs_store, kappa=chosen), fh)
    piv = df.pivot_table(index="method", columns="n", values="r")
    print(f"[{tag}] 题 {len(data)}；各研究 κ {sorted(set(chosen.values()))}")
    print(piv.round(3).to_string())


if __name__ == "__main__":
    main()
