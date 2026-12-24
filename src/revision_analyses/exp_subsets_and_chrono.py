"""Revision R1 - Experiment 2: Uniquely Matched Subset (R3.5), Non-Overlapping Subset (R3.7),
Chronological Validation (R1 Rec 5), Repeated-Run Variance & Study Jackknife (R1 Rec 3).
"""
import glob
import itertools
import json
import os
import re
import time
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from exp_rev1_fair_baselines import (
    B_BOOT, KAPPAS, MAIN_TWIN, OUT, RES_ORIG, DATA_PT, W_GRID,
    cluster_boot, corr, eb_posterior, holm, load_core_data,
    prepare_twin_dataset, signflip_p, zstd,
)

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW_MEGA = os.path.join(BASE, "revision_r1", "raw_mega")
RES_DIR = os.path.join(RAW_MEGA, "results_x", "results")
NS_STD = (10, 25, 50, 100)


def read_official_table(path):
    raw = pd.read_csv(path, header=None, low_memory=False, dtype=str)
    names = raw.iloc[0].tolist()
    pid_j = names.index("TWIN_ID")
    pid = pd.to_numeric(raw.iloc[3:, pid_j], errors="coerce").values
    cols = {}
    for j, nm in enumerate(names):
        try:
            json.loads(raw.iloc[2, j])["ImportId"]
        except Exception:
            continue
        v = pd.to_numeric(raw.iloc[3:, j], errors="coerce").values
        cols[(j, nm)] = v
    return pid, cols


def audit_unique_matches(core):
    mlong = core["mlong"]
    mitems = core["mitems"]
    E = core["E_set"]
    item_to_cols = {}
    ambig_items, multi_col_items, unique_items = set(), set(), set()
    details = []
    for st in sorted(mitems["study"].unique()):
        p = os.path.join(RES_DIR, st, MAIN_TWIN, "consolidated_original_answers_values.csv")
        if not os.path.exists(p):
            continue
        pid, human = read_official_table(p)
        mine = mlong[mlong["item"].str.startswith(st + "::")]
        piv = mine.pivot(index="pid", columns="item", values="y").reindex(pid)
        for c, hv in human.items():
            ok = ~np.isnan(hv)
            if ok.sum() < 50:
                continue
            cands = []
            for it in piv.columns:
                mv = piv[it].values
                both = ok & ~np.isnan(mv)
                if both.sum() < 50:
                    continue
                agree = float((mv[both] == hv[both]).mean())
                if agree >= 0.99:
                    cands.append((it, int(both.sum()), agree))
            if not cands:
                continue
            cands.sort(key=lambda x: (-x[1], -x[2]))
            chosen = cands[0][0]
            item_to_cols.setdefault(chosen, []).append((c[1], len(cands), cands))
            if len(cands) > 1:
                ambig_items.add(chosen)
                details.append(dict(study=st, col=c[1], chosen=chosen, n_cands=len(cands), cands=cands))
            else:
                unique_items.add(chosen)
    for it, cl in item_to_cols.items():
        if len(cl) > 1:
            multi_col_items.add(it)
    E_unique = (E & unique_items) - ambig_items - multi_col_items
    return E_unique, dict(
        E_total=len(E), E_unique=len(E_unique),
        ambig_in_E=sorted(E & ambig_items), multi_col_in_E=sorted(E & multi_col_items),
        details=details,
    )


def audit_semantic_overlap(core):
    tw = core["items_tw"]
    mg = core["mitems"]
    E = core["E_set"]

    def norm_stmt(t):
        m = re.search(r"Statement:\s*(.*?)(?:\.\s*Response|$)", str(t))
        s = m.group(1) if m else str(t)
        return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()

    tw_stmts = set(norm_stmt(t) for t in tw["text"] if len(norm_stmt(t)) >= 12)
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1).fit(tw["text"].tolist() + mg["text"].tolist())
    S = (vec.transform(mg["text"]) @ vec.transform(tw["text"]).T).toarray()
    max_tf = S.max(1)
    best_tw = S.argmax(1)

    flagged_item_level = set()
    rows = []
    for idx, r in mg.iterrows():
        it = r["item"]
        if it not in E:
            continue
        es = norm_stmt(r["text"]) in tw_stmts
        tf = float(max_tf[idx])
        if es or tf >= 0.40:
            flagged_item_level.add(it)
            rows.append(dict(item=it, study=r["study"], exact_stmt=bool(es), max_tfidf=round(tf, 3),
                             matched_twin_item=str(tw.loc[best_tw[idx], "qid"])))

    E_no_overlap_items = E - flagged_item_level
    cm_items = set(mg[mg["study"] == "consumer_minimalism"]["item"])
    E_no_overlap_strict = E_no_overlap_items - cm_items
    return E_no_overlap_items, E_no_overlap_strict, dict(
        flagged_count=len(flagged_item_level),
        E_no_overlap_items=len(E_no_overlap_items),
        E_no_overlap_strict=len(E_no_overlap_strict),
        consumer_minimalism_items_in_E=len(E & cm_items),
        flagged_items=rows,
    )


def get_study_dates(studies):
    dates = {}
    for st in studies:
        csvs = (
            glob.glob(os.path.join(RES_DIR, st, "*human*csv"))
            + glob.glob(os.path.join(RES_DIR, st, "*anonymized*.csv"))
            + glob.glob(os.path.join(RAW_MEGA, ".dat", st, "raw_data", "response.csv"))
        )
        best = None
        for f in set(csvs):
            try:
                d = pd.read_csv(f, low_memory=False).iloc[2:]
                if "StartDate" in d.columns:
                    t = pd.to_datetime(d["StartDate"], errors="coerce").dropna()
                    if len(t) > 0 and (best is None or len(t) > len(best)):
                        best = t
            except Exception:
                pass
        if best is not None:
            dates[st] = dict(
                n=int(len(best)),
                min=str(best.min())[:10],
                median=str(best.median())[:10],
                max=str(best.max())[:10],
                median_ts=float(best.median().timestamp()),
            )
    return dates


def evaluate_subset_from_df(df, item_set, label):
    sub = df[df["item"].isin(item_set)]
    out = dict(label=label, n_items=int(sub["item"].nunique()), n_studies=int(sub["cluster"].nunique()),
               means={}, paired={})
    for m in ["GPT-4.1 twin", "PanelTwin", "Twin + panel factors (tuned kappa)", "Fusion (PanelTwin + twin)"]:
        out["means"][m] = {}
        for n in (0, 10, 25, 50, 100):
            s = sub[(sub.method == m) & (sub.n == n)]
            if len(s):
                mu, lo, hi = cluster_boot(s.r, s.cluster)
                out["means"][m][str(n)] = dict(mean=round(mu, 4), lo=round(lo, 4), hi=round(hi, 4))
    for b in ["GPT-4.1 twin", "Twin + panel factors (tuned kappa)"]:
        out["paired"][f"Fusion vs {b}"] = {}
        pvals = {}
        for n in (0, 10, 25, 50, 100):
            xa = sub[(sub.method == "Fusion (PanelTwin + twin)") & (sub.n == n)].set_index("item")
            xb = sub[(sub.method == b) & (sub.n == n)].set_index("item")
            com = xa.index.intersection(xb.index)
            if not len(com):
                continue
            d = xa.loc[com, "r"].values - xb.loc[com, "r"].values
            cl = xa.loc[com, "cluster"].values
            mu, lo, hi = cluster_boot(d, cl)
            psf = signflip_p(d, cl)
            pvals[str(n)] = psf
            out["paired"][f"Fusion vs {b}"][str(n)] = dict(
                delta=round(mu, 4), lo=round(lo, 4), hi=round(hi, 4),
                win=round(float((d > 0).mean()), 4), p_signflip=round(psf, 4), k=int(len(com)),
            )
        hm = holm(pvals)
        for n, pv in hm.items():
            out["paired"][f"Fusion vs {b}"][n]["p_holm"] = round(pv, 4)
    return out


def run_chronological_validation(core, study_dates):
    """R1 Rec 5: Calibrate fusion & tuned twin+panel ONLY on strictly earlier studies,
    evaluate on later studies (both expanding-window and fixed early-vs-late split)."""
    data = prepare_twin_dataset(core, MAIN_TWIN, restrict_items=core["E_set"])
    dated_studies = sorted([s for s in set(d["study"] for d in data) if s in study_dates],
                           key=lambda s: (study_dates[s]["median_ts"], s))
    print("\n=== Chronological Order of Dated Studies ===")
    for i, s in enumerate(dated_studies):
        n_it = sum(1 for d in data if d["study"] == s)
        print(f"  {i+1:2d}. {s:28s} med={study_dates[s]['median']} items={n_it}")

    data_d = [d for d in data if d["study"] in dated_studies]
    Z, B0, tau2_pt, tau2_zero = core["Z"], core["B0"], core["tau2_pt"], core["tau2_zero"]
    D = Z.shape[1]
    st_arr = np.array([d["study"] for d in data_d])
    st_date = np.array([study_dates[d["study"]]["median"] for d in data_d])

    # Precompute item-level full OLS for calibration pool and draws
    a_full, s2_full, Rw, PP = [], [], [], []
    for d in data_d:
        Zj, ys, t = Z[d["rows"]], d["ys"], d["t"]
        X = np.column_stack([Zj, t])
        coef, *_ = np.linalg.lstsq(X, ys, rcond=None)
        a_full.append(coef[-1])
        s2_full.append(np.mean((ys - X @ coef) ** 2))
        p = Zj @ B0[d["j"]]
        PP.append(p)
        Rw.append([corr(w * zstd(p) + (1 - w) * t, ys) for w in W_GRID])
    a_full, s2_full, Rw = map(np.array, (a_full, s2_full, Rw))

    rng = np.random.default_rng(2026)
    REPS_CH = 25
    draws = [{(n, r): rng.permutation(len(d["ys"]))[:n] for n in NS_STD for r in range(REPS_CH)} for d in data_d]

    def calibrate_on_mask(cal_idx):
        w = W_GRID[Rw[cal_idx].mean(0).argmax()]
        sl = []
        for kk in cal_idx:
            ff = w * zstd(PP[kk]) + (1 - w) * data_d[kk]["t"]
            sl.append(np.cov(ff, data_d[kk]["ys"])[0, 1] / max(np.var(ff), 1e-9))
        c = float(np.mean(sl))
        sigma2 = float(np.median(s2_full[cal_idx]))
        ta2 = max(float(a_full[cal_idx].var()), 1e-4)
        a0 = float(a_full[cal_idx].mean())

        # Choose kappa ONLY on cal_idx (n in (10, 25))
        sc_fu, sc_tp = {kp: [] for kp in KAPPAS}, {kp: [] for kp in KAPPAS}
        for kk in cal_idx:
            dk = data_d[kk]
            Zj, ys, t = Z[dk["rows"]], dk["ys"], dk["t"]
            X = np.column_stack([Zj, t])
            beta0 = c * np.r_[w / max(np.std(PP[kk]), 1e-9) * B0[dk["j"]], 1 - w]
            b0_z = np.r_[np.zeros(D), a0]
            for n in (10, 25):
                labs = [draws[kk][(n, r)] for r in range(10)]
                rests = [np.setdiff1d(np.arange(len(ys)), lab) for lab in labs]
                yns = [zstd(dk["y"][lab]) for lab in labs]
                XtX = [(X[lab].T @ X[lab]) / sigma2 for lab in labs]
                Xty = [(X[lab].T @ yn) / sigma2 for lab, yn in zip(labs, yns)]
                for kp in KAPPAS:
                    inv1 = 1.0 / np.maximum(kp * np.r_[tau2_pt, ta2], 1e-8)
                    inv2 = 1.0 / np.maximum(kp * np.r_[tau2_zero, ta2], 1e-8)
                    r1, r2 = [], []
                    for r in range(10):
                        b1 = np.linalg.solve(XtX[r] + np.diag(inv1), Xty[r] + inv1 * beta0)
                        b2 = np.linalg.solve(XtX[r] + np.diag(inv2), Xty[r] + inv2 * b0_z)
                        r1.append(corr(X[rests[r]] @ b1, ys[rests[r]]))
                        r2.append(corr(X[rests[r]] @ b2, ys[rests[r]]))
                    sc_fu[kp].append(float(np.mean(r1)))
                    sc_tp[kp].append(float(np.mean(r2)))
        kap_fu = max(KAPPAS, key=lambda kp: np.mean(sc_fu[kp]))
        kap_tp = max(KAPPAS, key=lambda kp: np.mean(sc_tp[kp]))
        return dict(w=float(w), c=c, sigma2=sigma2, ta2=ta2, a0=a0, kap_fu=float(kap_fu), kap_tp=float(kap_tp))

    def eval_items_with_cal(eval_idx, cal):
        rows = []
        for k in eval_idx:
            d = data_d[k]
            Zj, ys, t = Z[d["rows"]], d["ys"], d["t"]
            X = np.column_stack([Zj, t])
            f = cal["w"] * zstd(PP[k]) + (1 - cal["w"]) * t
            beta0 = cal["c"] * np.r_[cal["w"] / max(np.std(PP[k]), 1e-9) * B0[d["j"]], 1 - cal["w"]]
            b0_z = np.r_[np.zeros(D), cal["a0"]]
            inv_fu = 1.0 / np.maximum(cal["kap_fu"] * np.r_[tau2_pt, cal["ta2"]], 1e-8)
            inv_tp = 1.0 / np.maximum(cal["kap_tp"] * np.r_[tau2_zero, cal["ta2"]], 1e-8)

            rows.append(("GPT-4.1 twin", d["item"], d["study"], 0, corr(t, ys)))
            rows.append(("PanelTwin", d["item"], d["study"], 0, corr(PP[k], ys)))
            rows.append(("Fusion (chronological)", d["item"], d["study"], 0, corr(f, ys)))

            for n in NS_STD:
                r_tw, r_fu, r_tp = [], [], []
                for r in range(REPS_CH):
                    lab = draws[k][(n, r)]
                    rest = np.setdiff1d(np.arange(len(ys)), lab)
                    yn = zstd(d["y"][lab])
                    G = (X[lab].T @ X[lab]) / cal["sigma2"]
                    rhs = (X[lab].T @ yn) / cal["sigma2"]
                    b1 = np.linalg.solve(G + np.diag(inv_fu), rhs + inv_fu * beta0)
                    b2 = np.linalg.solve(G + np.diag(inv_tp), rhs + inv_tp * b0_z)
                    r_tw.append(corr(t[rest], ys[rest]))
                    r_fu.append(corr(X[rest] @ b1, ys[rest]))
                    r_tp.append(corr(X[rest] @ b2, ys[rest]))
                rows.append(("GPT-4.1 twin", d["item"], d["study"], n, float(np.mean(r_tw))))
                rows.append(("Twin + panel (chronological)", d["item"], d["study"], n, float(np.mean(r_tp))))
                rows.append(("Fusion (chronological)", d["item"], d["study"], n, float(np.mean(r_fu))))
        return rows

    # (A) Expanding-window chronological validation:
    # Start evaluating from May 2025 onward (calibrating strictly on studies with median_date < target median_date)
    # April cohort = 5 studies (privacy, promiscuous_donors, targeting_fairness, junk_fees, story_beliefs)
    exp_rows = []
    cal_log = {}
    unique_dates = sorted(set(study_dates[s]["median"] for s in dated_studies))
    # Evaluate every study whose date > '2025-04-30' (i.e. all May & June studies, 10 studies!)
    eval_studies_exp = [s for s in dated_studies if study_dates[s]["median"] >= "2025-05-01"]
    for s in eval_studies_exp:
        dt_s = study_dates[s]["median"]
        cal_idx = np.where(st_date < dt_s)[0]
        eval_idx = np.where(st_arr == s)[0]
        cal = calibrate_on_mask(cal_idx)
        cal_log[s] = dict(date=dt_s, n_cal_studies=len(set(st_arr[cal_idx])), n_cal_items=len(cal_idx), **cal)
        exp_rows.extend(eval_items_with_cal(eval_idx, cal))
    df_exp = pd.DataFrame(exp_rows, columns=["method", "item", "cluster", "n", "r"])
    df_exp.to_parquet(os.path.join(OUT, "rev2_chronological_expanding.parquet"), index=False)

    # (B) Fixed temporal split: Calibrate on April-May studies (< 2025-06-01, 9 studies) -> Evaluate on June studies (>= 2025-06-01, 6 studies)
    cal_idx_fix = np.where(st_date < "2025-06-01")[0]
    eval_idx_fix = np.where(st_date >= "2025-06-01")[0]
    cal_fix = calibrate_on_mask(cal_idx_fix)
    fix_rows = eval_items_with_cal(eval_idx_fix, cal_fix)
    df_fix = pd.DataFrame(fix_rows, columns=["method", "item", "cluster", "n", "r"])
    df_fix.to_parquet(os.path.join(OUT, "rev2_chronological_fixed_june.parquet"), index=False)

    def summ_chrono(df_c, name):
        out = dict(name=name, n_items=int(df_c["item"].nunique()), n_studies=int(df_c["cluster"].nunique()),
                   means={}, paired={})
        for m in df_c["method"].unique():
            out["means"][m] = {}
            for n in (0, 10, 25, 50, 100):
                s = df_c[(df_c.method == m) & (df_c.n == n)]
                if len(s):
                    mu, lo, hi = cluster_boot(s.r, s.cluster)
                    out["means"][m][str(n)] = dict(mean=round(mu, 4), lo=round(lo, 4), hi=round(hi, 4))
        for b in ["GPT-4.1 twin", "Twin + panel (chronological)"]:
            out["paired"][f"Fusion vs {b}"] = {}
            for n in (0, 10, 25, 50, 100):
                xa = df_c[(df_c.method == "Fusion (chronological)") & (df_c.n == n)].set_index("item")
                xb = df_c[(df_c.method == b) & (df_c.n == n)].set_index("item")
                com = xa.index.intersection(xb.index)
                if not len(com):
                    continue
                d = xa.loc[com, "r"].values - xb.loc[com, "r"].values
                cl = xa.loc[com, "cluster"].values
                mu, lo, hi = cluster_boot(d, cl)
                psf = signflip_p(d, cl)
                out["paired"][f"Fusion vs {b}"][str(n)] = dict(
                    delta=round(mu, 4), lo=round(lo, 4), hi=round(hi, 4),
                    win=round(float((d > 0).mean()), 4), p_signflip=round(psf, 4), k=int(len(com)),
                )
        return out

    return dict(
        study_dates=study_dates,
        expanding_cal_log=cal_log,
        fixed_split_cal=dict(n_cal_studies=len(set(st_arr[cal_idx_fix])), n_cal_items=len(cal_idx_fix), **cal_fix),
        expanding=summ_chrono(df_exp, "Expanding-window chronological (May-June studies, strictly earlier cal)"),
        fixed_june=summ_chrono(df_fix, "Fixed temporal split (Apr-May cal -> June test)"),
    )


def run_repeated_runs_and_jackknife(core, df_main):
    """R1 Rec 3: (a) 50 independent repeated runs variance of few-shot Fusion vs Twin and
    vs Twin+panel(tuned) at n=25; (b) Leave-one-study-out jackknife influence of each study."""
    # (a) 50 independent runs at n=25
    data = prepare_twin_dataset(core, MAIN_TWIN, restrict_items=core["E_set"])
    Z, B0, tau2_pt, tau2_zero = core["Z"], core["B0"], core["tau2_pt"], core["tau2_zero"]
    D = Z.shape[1]
    st = np.array([d["study"] for d in data])
    a_full, s2_full, Rw, PP = [], [], [], []
    for d in data:
        Zj, ys, t = Z[d["rows"]], d["ys"], d["t"]
        X = np.column_stack([Zj, t])
        coef, *_ = np.linalg.lstsq(X, ys, rcond=None)
        a_full.append(coef[-1])
        s2_full.append(np.mean((ys - X @ coef) ** 2))
        p = Zj @ B0[d["j"]]
        PP.append(p)
        Rw.append([corr(w * zstd(p) + (1 - w) * t, ys) for w in W_GRID])
    a_full, s2_full, Rw = map(np.array, (a_full, s2_full, Rw))

    # Load LOSO kappas from exp_rev1 summary
    with open(os.path.join(OUT, "rev1_fair_baselines_summary.json")) as fh:
        rev1_sum = json.load(fh)
    ch_fu = rev1_sum["chosen_kappa"]["Fusion (PanelTwin + twin)"]
    ch_tp = rev1_sum["chosen_kappa"]["Twin + panel factors (tuned kappa)"]

    R50 = 50
    rng = np.random.default_rng(777)
    run_fu = np.zeros((R50, len(data)))
    run_tp = np.zeros((R50, len(data)))
    run_tw = np.zeros((R50, len(data)))
    for k, d in enumerate(data):
        other = st != d["study"]
        w = W_GRID[Rw[other].mean(0).argmax()]
        sl = [np.cov(w * zstd(PP[kk]) + (1 - w) * data[kk]["t"], data[kk]["ys"])[0, 1] /
              max(np.var(w * zstd(PP[kk]) + (1 - w) * data[kk]["t"]), 1e-9) for kk in np.where(other)[0]]
        c = float(np.mean(sl))
        sig2 = float(np.median(s2_full[other]))
        ta2 = max(float(a_full[other].var()), 1e-4)
        a0 = float(a_full[other].mean())
        Zj, ys, t = Z[d["rows"]], d["ys"], d["t"]
        X = np.column_stack([Zj, t])
        beta0 = c * np.r_[w / max(np.std(PP[k]), 1e-9) * B0[d["j"]], 1 - w]
        b0_z = np.r_[np.zeros(D), a0]
        inv_fu = 1.0 / np.maximum(ch_fu[d["study"]] * np.r_[tau2_pt, ta2], 1e-8)
        inv_tp = 1.0 / np.maximum(ch_tp[d["study"]] * np.r_[tau2_zero, ta2], 1e-8)
        for rep in range(R50):
            perm = rng.permutation(len(ys))
            lab, rest = perm[:25], perm[25:]
            yn = zstd(d["y"][lab])
            G = (X[lab].T @ X[lab]) / sig2
            rhs = (X[lab].T @ yn) / sig2
            b1 = np.linalg.solve(G + np.diag(inv_fu), rhs + inv_fu * beta0)
            b2 = np.linalg.solve(G + np.diag(inv_tp), rhs + inv_tp * b0_z)
            run_fu[rep, k] = corr(X[rest] @ b1, ys[rest])
            run_tp[rep, k] = corr(X[rest] @ b2, ys[rest])
            run_tw[rep, k] = corr(t[rest], ys[rest])

    d_tw = run_fu.mean(1) - run_tw.mean(1)
    d_tp = run_fu.mean(1) - run_tp.mean(1)
    rep_summary = dict(
        n=25, n_runs=R50,
        fusion_mean=round(float(run_fu.mean()), 4), fusion_sd_across_runs=round(float(run_fu.mean(1).std()), 5),
        fusion_min=round(float(run_fu.mean(1).min()), 4), fusion_max=round(float(run_fu.mean(1).max()), 4),
        delta_vs_twin_mean=round(float(d_tw.mean()), 4), delta_vs_twin_sd=round(float(d_tw.std()), 5),
        delta_vs_twin_range=[round(float(d_tw.min()), 4), round(float(d_tw.max()), 4)],
        pct_runs_fusion_beats_twin=round(float((d_tw > 0).mean()), 4),
        delta_vs_tp_tuned_mean=round(float(d_tp.mean()), 4), delta_vs_tp_tuned_sd=round(float(d_tp.std()), 5),
        delta_vs_tp_tuned_range=[round(float(d_tp.min()), 4), round(float(d_tp.max()), 4)],
        pct_runs_fusion_beats_tp_tuned=round(float((d_tp > 0).mean()), 4),
    )

    # (b) Leave-one-study-out jackknife influence on main headline delta at n=25
    xa = df_main[(df_main.method == "Fusion (PanelTwin + twin)") & (df_main.n == 25)].set_index("item")
    xb = df_main[(df_main.method == "GPT-4.1 twin") & (df_main.n == 25)].set_index("item")
    xc = df_main[(df_main.method == "Twin + panel factors (tuned kappa)") & (df_main.n == 25)].set_index("item")
    jack = []
    for omit_s in sorted(xa["cluster"].unique()):
        keep = xa["cluster"] != omit_s
        d1 = (xa.loc[keep, "r"] - xb.loc[keep, "r"]).values
        d2 = (xa.loc[keep, "r"] - xc.loc[keep, "r"]).values
        cl = xa.loc[keep, "cluster"].values
        jack.append(dict(
            omitted_study=omit_s,
            n_items_left=int(keep.sum()),
            delta_vs_twin=round(float(d1.mean()), 4),
            p_vs_twin=round(signflip_p(d1, cl), 4),
            delta_vs_tp_tuned=round(float(d2.mean()), 4),
            p_vs_tp_tuned=round(signflip_p(d2, cl), 4),
        ))
    return rep_summary, jack


def main():
    t0 = time.time()
    core = load_core_data()
    df_main = pd.read_parquet(os.path.join(OUT, "rev1_fair_baselines_main.parquet"))

    E_unique, align_info = audit_unique_matches(core)
    E_no_ov_items, E_no_ov_strict, ov_info = audit_semantic_overlap(core)

    sub_unique = evaluate_subset_from_df(df_main, E_unique, "Uniquely matched subset (R3.5)")
    sub_no_ov1 = evaluate_subset_from_df(df_main, E_no_ov_items, "Excluding overlapping items (R3.7a)")
    sub_no_ov2 = evaluate_subset_from_df(df_main, E_no_ov_strict, "Excluding overlapping items + consumer_minimalism (R3.7b)")

    studies = sorted(core["mitems"]["study"].unique())
    dates = get_study_dates(studies)
    chrono = run_chronological_validation(core, dates)
    rep_sum, jack = run_repeated_runs_and_jackknife(core, df_main)

    res = dict(
        alignment_audit=align_info,
        semantic_overlap_audit=ov_info,
        subset_unique=sub_unique,
        subset_no_overlap_items=sub_no_ov1,
        subset_no_overlap_strict=sub_no_ov2,
        chronological=chrono,
        repeated_50runs_n25=rep_sum,
        study_jackknife_n25=jack,
    )
    with open(os.path.join(OUT, "rev2_subsets_chrono_robust.json"), "w") as fh:
        json.dump(res, fh, indent=2)

    print("\n=== SUMMARY: SUBSETS & CHRONOLOGICAL & ROBUSTNESS ===")
    for nm, sb in [("Unique (395)", sub_unique), ("No-Overlap Items", sub_no_ov1), ("No-Overlap Strict", sub_no_ov2)]:
        p25 = sb["paired"]["Fusion vs GPT-4.1 twin"]["25"]
        pt25 = sb["paired"]["Fusion vs Twin + panel factors (tuned kappa)"]["25"]
        print(f"  {nm:20s} (k={sb['n_items']}): Fusion-Twin@25={p25['delta']:+.3f} (p={p25['p_signflip']:.4f}) | Fusion-TP_tuned@25={pt25['delta']:+.3f} (p={pt25['p_signflip']:.4f})")
    for nm, ch in [("Chrono Expanding", chrono["expanding"]), ("Chrono Fixed June", chrono["fixed_june"])]:
        p25 = ch["paired"]["Fusion vs GPT-4.1 twin"]["25"]
        pt25 = ch["paired"]["Fusion vs Twin + panel (chronological)"]["25"]
        print(f"  {nm:20s} (k={ch['n_items']}, S={ch['n_studies']}): Fusion-Twin@25={p25['delta']:+.3f} [{p25['lo']:+.3f},{p25['hi']:+.3f}] p={p25['p_signflip']:.4f} | Fusion-TP@25={pt25['delta']:+.3f} p={pt25['p_signflip']:.4f}")
    print("  50-run repeatability @n=25:", rep_sum)
    d_tw_j = [x["delta_vs_twin"] for x in jack]
    p_tw_j = [x["p_vs_twin"] for x in jack]
    print(f"  Study jackknife @n=25: delta_vs_twin range=[{min(d_tw_j):+.3f}, {max(d_tw_j):+.3f}], max p={max(p_tw_j):.4f}")
    print(f"Done exp_rev2 in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
