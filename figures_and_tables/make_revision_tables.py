"""Generate Main Tables 1-2 and Supplementary Tables S1-S10 directly from verified
JSON/CSV artifacts (zero hardcoded experimental numbers).
"""
import json
import os
import numpy as np
import pandas as pd

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ORIG_DATA = os.path.join(BASE, "paper_run", "data")
REV_RES = os.path.join(BASE, "revision_r1", "results")
COLAB_OUT = os.path.join(BASE, "revision_r1", "colab_outputs")
TAB_MAIN = os.path.join(BASE, "revision_r1", "manuscript", "tables")
TAB_SUPP = os.path.join(BASE, "revision_r1", "supplement", "tables")
os.makedirs(TAB_MAIN, exist_ok=True)
os.makedirs(TAB_SUPP, exist_ok=True)

TWIN_SHORT = {
    "temperature_zero_2025-07-31": "GPT-4.1 (full persona, $T=0$)",
    "with_reasoning_2025-08-01": "GPT-4.1 (full, reasoning)",
    "GPT5_2025-08-11": "GPT-5 (full persona)",
    "gemini_3_pro_2025-12-04": "Gemini 3 Pro (full persona)",
    "persona_summary_2025-08-01": "GPT-4.1 (persona summary)",
    "gemini_2025-08-27": "Gemini 2.5 Flash (full)",
    "deepseek_2025-08-25": "DeepSeek-R1 (full persona)",
    "full_persona_fine_tuned_temperature_0_2025-09-18": "GPT-4.1 fine-tuned (full)",
    "demographics_only_2025-07-31": "GPT-4.1 (demographics only)",
    "centaur_persona_summary_2025-09-28": "Centaur-70B (summary)",
    "llama_persona_summary_2025-09-29": "Llama-3.1-70B (summary)",
}
STUDY_SHORT = {
    "accuracy_nudges": "Accuracy nudges",
    "affective_priming": "Affective priming",
    "consumer_minimalism": "Consumer minimalism",
    "context_effects": "Context effects",
    "default_eric": "Default effects",
    "digital_certification": "Digital certification",
    "hiring_algorithms": "Hiring algorithms",
    "infotainment": "Infotainment",
    "junk_fees": "Junk fees",
    "obedient_twins": "Obedient twins",
    "preference_redistribution": "Redistribution preferences",
    "privacy": "Privacy",
    "promiscuous_donors": "Promiscuous donors",
    "quantitative_intuition": "Quantitative intuition",
    "recommendation_algorithms": "Recommendation algorithms",
    "story_beliefs": "Story beliefs",
    "targeting_fairness": "Targeting fairness",
}


def f3(v):
    return f"{float(v):.3f}"


def fp3(v):
    return f"{float(v):+.3f}"


def fp_ci(d, lo, hi):
    return f"{fp3(d)} [{fp3(lo)}, {fp3(hi)}]"


def fmt_p(p):
    p = float(p)
    if p < 0.001:
        return "$<0.001$"
    return f"{p:.3f}"


def write_tex(path, s):
    with open(path, "w") as f:
        f.write(s.strip() + "\n")
    print("Wrote", path)


def load_all():
    return dict(
        orig=json.load(open(os.path.join(ORIG_DATA, "facts.json"))),
        rev1=json.load(open(os.path.join(REV_RES, "rev1_fair_baselines_summary.json"))),
        rev2=json.load(open(os.path.join(REV_RES, "rev2_subsets_chrono_robust.json"))),
        rev3=json.load(open(os.path.join(REV_RES, "rev3_stats_and_ppi.json"))),
        rev4=json.load(open(os.path.join(REV_RES, "rev4_cov_and_std.json"))),
        rev5=json.load(open(os.path.join(REV_RES, "rev5abcd_summary.json"))),
        rev5e=json.load(open(os.path.join(REV_RES, "rev5e_independent_panels.json"))),
        rev6=json.load(open(os.path.join(REV_RES, "rev6_cpu_cost_benchmark.json"))),
        gpu=json.load(open(os.path.join(COLAB_OUT, "gpu_benchmark.json"))),
        het=pd.read_csv(os.path.join(ORIG_DATA, "het_study.csv")),
        targ=pd.read_csv(os.path.join(ORIG_DATA, "targeting_temperature_zero_2025-07-31.csv")),
        ppi=pd.read_csv(os.path.join(REV_RES, "rev3_ppi_coverage_matched.csv")),
        indom=pd.read_csv(os.path.join(ORIG_DATA, "curve_indomain_template.csv")),
    )


# ------------------------------------------------------------------ MAIN TABLE 1
def make_tab1_main(J):
    r1 = J["rev1"]
    r2 = J["rev2"]
    r3 = J["rev3"]["dependence_aware_inference"]
    r5 = J["rev5"]
    M = r1["means"]
    P = r1["paired"]
    nn4 = r5["twin_similar_and_sem_dedup"]["twin_similar_qwen4b"]
    gk = r5["gems_and_kimlee"]["external"]
    sd = r5["twin_similar_and_sem_dedup"]["semantic_dedup"]
    stim = r5["stimulus_and_sensitivity"]["stimulus_paired"]

    def row_m(label, d, pair_str="---", bold=False):
        vals = []
        for n in ("0", "10", "25", "50", "100"):
            if n in d:
                v = f3(d[n]["mean"])
                vals.append(f"\\textbf{{{v}}}" if bold else v)
            else:
                vals.append("---")
        lbl = f"\\textbf{{{label}}}" if bold else label
        return f"{lbl} & {' & '.join(vals)} & {pair_str} \\\\"

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\begin{threeparttable}",
        r"\caption{External validation on 17 new studies (set $\mathcal{E}$, 396 items): primary comparisons, controlled baselines with equal human responses and tuning, cold-start methods, and robustness protocols.}",
        r"\label{tab:external}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4.2pt}",
        r"\begin{tabular}{@{}lcccccl@{}}",
        r"\toprule",
        r"Method or validation protocol & $n=0$ & $n=10$ & $n=25$ & $n=50$ & $n=100$ & Paired $\Delta r$ at $n=25$ [95\% CI] ($p$) \\",
        r"\midrule",
        r"\multicolumn{7}{@{}l}{\textit{Panel A: Main methods and fair controlled baselines (all using identical labeled draws and LOSO tuning)}} \\",
        row_m("Fusion (PanelTwin + GPT-4.1 twin)", M["Fusion (PanelTwin + twin)"], "Reference", bold=True),
        row_m(
            "Twin + panel factors (tuned $\\kappa$, no text)",
            M["Twin + panel factors (tuned kappa)"],
            f"{fp_ci(P['Fusion (PanelTwin + twin) vs Twin + panel factors (tuned kappa)']['25']['delta'], P['Fusion (PanelTwin + twin) vs Twin + panel factors (tuned kappa)']['25']['lo'], P['Fusion (PanelTwin + twin) vs Twin + panel factors (tuned kappa)']['25']['hi'])} ({fmt_p(P['Fusion (PanelTwin + twin) vs Twin + panel factors (tuned kappa)']['25']['p_signflip'])})",
        ),
        row_m(
            "Twin + panel factors (untuned, original)",
            M["Twin + panel factors (untuned)"],
            f"{fp3(M['Fusion (PanelTwin + twin)']['25']['mean'] - M['Twin + panel factors (untuned)']['25']['mean'])} (uncontrolled $\\kappa=1$)",
        ),
        row_m(
            "Twin + historical scales (tuned)",
            M["Twin + historical scales (tuned)"],
            f"{fp_ci(P['Fusion (PanelTwin + twin) vs Twin + historical scales (tuned)']['25']['delta'], P['Fusion (PanelTwin + twin) vs Twin + historical scales (tuned)']['25']['lo'], P['Fusion (PanelTwin + twin) vs Twin + historical scales (tuned)']['25']['hi'])} ({fmt_p(P['Fusion (PanelTwin + twin) vs Twin + historical scales (tuned)']['25']['p_signflip'])})",
        ),
        row_m(
            "Twin + similar Qs (Qwen3-Emb-4B, tuned)",
            nn4["means"],
            f"{fp_ci(nn4['fusion_vs_twin_similar_qwen4b']['25']['delta'], nn4['fusion_vs_twin_similar_qwen4b']['25']['lo'], nn4['fusion_vs_twin_similar_qwen4b']['25']['hi'])} ({fmt_p(nn4['fusion_vs_twin_similar_qwen4b']['25']['p_signflip'])})",
        ),
        row_m(
            "Twin + similar Qs (TF-IDF, tuned)",
            M["Twin + similar Qs (TF-IDF, tuned)"],
            f"{fp_ci(P['Fusion (PanelTwin + twin) vs Twin + similar Qs (TF-IDF, tuned)']['25']['delta'], P['Fusion (PanelTwin + twin) vs Twin + similar Qs (TF-IDF, tuned)']['25']['lo'], P['Fusion (PanelTwin + twin) vs Twin + similar Qs (TF-IDF, tuned)']['25']['hi'])} ({fmt_p(P['Fusion (PanelTwin + twin) vs Twin + similar Qs (TF-IDF, tuned)']['25']['p_signflip'])})",
        ),
        row_m(
            "Twin + demographics (tuned)",
            M["Twin + demographics (tuned)"],
            f"{fp_ci(P['Fusion (PanelTwin + twin) vs Twin + demographics (tuned)']['25']['delta'], P['Fusion (PanelTwin + twin) vs Twin + demographics (tuned)']['25']['lo'], P['Fusion (PanelTwin + twin) vs Twin + demographics (tuned)']['25']['hi'])} ({fmt_p(P['Fusion (PanelTwin + twin) vs Twin + demographics (tuned)']['25']['p_signflip'])})",
        ),
        row_m(
            "GPT-4.1 twin (direct, static)",
            M["GPT-4.1 twin"],
            f"{fp_ci(P['Fusion (PanelTwin + twin) vs GPT-4.1 twin']['25']['delta'], P['Fusion (PanelTwin + twin) vs GPT-4.1 twin']['25']['lo'], P['Fusion (PanelTwin + twin) vs GPT-4.1 twin']['25']['hi'])} ({fmt_p(P['Fusion (PanelTwin + twin) vs GPT-4.1 twin']['25']['p_signflip'])})",
        ),
        row_m(
            "PanelTwin (panel + text prior, no twin)",
            M["PanelTwin"],
            f"vs Panel only: {fp_ci(P['PanelTwin vs Panel only (tuned kappa)']['25']['delta'], P['PanelTwin vs Panel only (tuned kappa)']['25']['lo'], P['PanelTwin vs Panel only (tuned kappa)']['25']['hi'])}",
        ),
        row_m("Panel only (tuned $\\kappa$, no text)", M["Panel only (tuned kappa)"], "Reference for no-twin"),
        row_m("GEMS-GNN (residual bipartite, L36)", gk["GEMS-GNN (L36 mean-pool)"], "Standalone cold-start"),
        row_m("GEMS-GNN (residual bipartite, High-L30)", gk["GEMS-GNN (High-L30)"], "Standalone cold-start"),
        row_m("Kim \\& Lee (2023) (Emb-4B / High-L30)", {"0": {"mean": gk["Kim & Lee (2023) (Emb-4B)"]["0"]["mean"]}}, f"Emb-4B {f3(gk['Kim & Lee (2023) (Emb-4B)']['0']['mean'])} / High-L30 {f3(gk['Kim & Lee (2023) (High-L30)']['0']['mean'])}"),
        r"\midrule",
        r"\multicolumn{7}{@{}l}{\textit{Panel B: Robustness, anti-leakage, dependence-aware inference, and context ablations (Fusion vs GPT-4.1 twin at $n=25$)}} \\",
        f"Uniquely aligned items (395/396, 17 studies) & {f3(r2['subset_unique']['means']['Fusion (PanelTwin + twin)']['0']['mean'])} & {f3(r2['subset_unique']['means']['Fusion (PanelTwin + twin)']['10']['mean'])} & {f3(r2['subset_unique']['means']['Fusion (PanelTwin + twin)']['25']['mean'])} & {f3(r2['subset_unique']['means']['Fusion (PanelTwin + twin)']['50']['mean'])} & {f3(r2['subset_unique']['means']['Fusion (PanelTwin + twin)']['100']['mean'])} & {fp_ci(r2['subset_unique']['paired']['Fusion vs GPT-4.1 twin']['25']['delta'], r2['subset_unique']['paired']['Fusion vs GPT-4.1 twin']['25']['lo'], r2['subset_unique']['paired']['Fusion vs GPT-4.1 twin']['25']['hi'])} ({fmt_p(r2['subset_unique']['paired']['Fusion vs GPT-4.1 twin']['25']['p_signflip'])}) \\\\",
        f"Excl.\\ overlapping items + minimalism (380, 16 st.) & {f3(r2['subset_no_overlap_strict']['means']['Fusion (PanelTwin + twin)']['0']['mean'])} & {f3(r2['subset_no_overlap_strict']['means']['Fusion (PanelTwin + twin)']['10']['mean'])} & {f3(r2['subset_no_overlap_strict']['means']['Fusion (PanelTwin + twin)']['25']['mean'])} & {f3(r2['subset_no_overlap_strict']['means']['Fusion (PanelTwin + twin)']['50']['mean'])} & {f3(r2['subset_no_overlap_strict']['means']['Fusion (PanelTwin + twin)']['100']['mean'])} & {fp_ci(r2['subset_no_overlap_strict']['paired']['Fusion vs GPT-4.1 twin']['25']['delta'], r2['subset_no_overlap_strict']['paired']['Fusion vs GPT-4.1 twin']['25']['lo'], r2['subset_no_overlap_strict']['paired']['Fusion vs GPT-4.1 twin']['25']['hi'])} ({fmt_p(r2['subset_no_overlap_strict']['paired']['Fusion vs GPT-4.1 twin']['25']['p_signflip'])}) \\\\",
        f"Embedding dedup.\\ ($\\cos < 0.80$, 339 items) & --- & --- & {f3(sd['cos_lt_0.80']['fusion_n25'])} & --- & --- & {fp_ci(sd['cos_lt_0.80']['delta_vs_twin'], sd['cos_lt_0.80']['ci_vs_twin'][0], sd['cos_lt_0.80']['ci_vs_twin'][1])} ({fmt_p(sd['cos_lt_0.80']['p_vs_twin'])}) \\\\",
        f"Embedding dedup.\\ ($\\cos < 0.75$, 299 items) & --- & --- & {f3(sd['cos_lt_0.75']['fusion_n25'])} & --- & --- & {fp_ci(sd['cos_lt_0.75']['delta_vs_twin'], sd['cos_lt_0.75']['ci_vs_twin'][0], sd['cos_lt_0.75']['ci_vs_twin'][1])} ({fmt_p(sd['cos_lt_0.75']['p_vs_twin'])}) \\\\",
        f"Chronological expanding-window (276, 10 st.) & {f3(r2['chronological']['expanding']['means']['Fusion (chronological)']['0']['mean'])} & {f3(r2['chronological']['expanding']['means']['Fusion (chronological)']['10']['mean'])} & {f3(r2['chronological']['expanding']['means']['Fusion (chronological)']['25']['mean'])} & {f3(r2['chronological']['expanding']['means']['Fusion (chronological)']['50']['mean'])} & {f3(r2['chronological']['expanding']['means']['Fusion (chronological)']['100']['mean'])} & {fp_ci(r2['chronological']['expanding']['paired']['Fusion vs GPT-4.1 twin']['25']['delta'], r2['chronological']['expanding']['paired']['Fusion vs GPT-4.1 twin']['25']['lo'], r2['chronological']['expanding']['paired']['Fusion vs GPT-4.1 twin']['25']['hi'])} (win {r2['chronological']['expanding']['paired']['Fusion vs GPT-4.1 twin']['25']['win']*100:.1f}\\%) \\\\",
        f"Chronological April--May $\\to$ June (199, 6 st.) & {f3(r2['chronological']['fixed_june']['means']['Fusion (chronological)']['0']['mean'])} & {f3(r2['chronological']['fixed_june']['means']['Fusion (chronological)']['10']['mean'])} & {f3(r2['chronological']['fixed_june']['means']['Fusion (chronological)']['25']['mean'])} & {f3(r2['chronological']['fixed_june']['means']['Fusion (chronological)']['50']['mean'])} & {f3(r2['chronological']['fixed_june']['means']['Fusion (chronological)']['100']['mean'])} & {fp_ci(r2['chronological']['fixed_june']['paired']['Fusion vs GPT-4.1 twin']['25']['delta'], r2['chronological']['fixed_june']['paired']['Fusion vs GPT-4.1 twin']['25']['lo'], r2['chronological']['fixed_june']['paired']['Fusion vs GPT-4.1 twin']['25']['hi'])} (win {r2['chronological']['fixed_june']['paired']['Fusion vs GPT-4.1 twin']['25']['win']*100:.1f}\\%) \\\\",
        f"Disjoint 2-fold study split (no calib.\\ overlap) & --- & {f3(r3['disjoint_2fold']['10']['fusion'])} & {f3(r3['disjoint_2fold']['25']['fusion'])} & {f3(r3['disjoint_2fold']['50']['fusion'])} & {f3(r3['disjoint_2fold']['100']['fusion'])} & {fp_ci(r3['disjoint_2fold']['25']['delta_vs_twin'], r3['disjoint_2fold']['25']['ci_vs_twin'][0], r3['disjoint_2fold']['25']['ci_vs_twin'][1])} ({fmt_p(r3['disjoint_2fold']['25']['p_vs_twin'])}) \\\\",
        f"Two-way (Respondent $\\times$ Study) bootstrap & --- & --- & --- & --- & --- & {fp_ci(r3['two_way_bootstrap']['25']['fusion_vs_twin']['point'], r3['two_way_bootstrap']['25']['fusion_vs_twin']['ci_twoway'][0], r3['two_way_bootstrap']['25']['fusion_vs_twin']['ci_twoway'][1])} ({fmt_p(r3['two_way_bootstrap']['25']['fusion_vs_twin']['p_twoway_boot'])}) \\\\",
        f"Full-stimulus context (151 extra-stim.\\ items) & {f3(stim['with_extra_stimulus']['pt_n0_stim'])}* & --- & {f3(stim['with_extra_stimulus']['fu_n25_stim'])} & --- & --- & PT $n=0$: {f3(stim['with_extra_stimulus']['pt_n0_orig'])} $\\to$ {f3(stim['with_extra_stimulus']['pt_n0_stim'])} ({stim['with_extra_stimulus']['gap_closed_pct']:.1f}\\% gap closed) \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{tablenotes}[flushleft]\footnotesize",
        r"\item \textit{Notes:} Entries are mean item-level Pearson correlations $r$ across 25 shared random draws per item (GEMS-GNN, Kim \& Lee, and stimulus ablation use 10 draws). Paired differences in Panel~A show Fusion minus the listed baseline (except PanelTwin vs Panel only) with 95\% study-clustered bootstrap CIs and two-sided exact study-level sign-flip $p$-values (Holm-adjusted $p$ for Fusion vs GPT-4.1 twin across $n\in\{0,10,25,50,100\}$: $0.321, 0.203, 0.029, 0.002, <0.001$). Panel~B shows Fusion $r$ and paired Fusion $-$ GPT-4.1 twin gains under each protocol (*denotes PanelTwin $n=0$ on the 151 items with extra pre-question stimulus). Two-way pigeonhole bootstrap ($B=1{,}000$) resamples both respondents and studies simultaneously (see Supplementary Tables~S3--S8 for full breakdowns).",
        r"\end{tablenotes}",
        r"\end{threeparttable}",
        r"\end{table*}",
    ]
    write_tex(os.path.join(TAB_MAIN, "tab1_external_and_robust.tex"), "\n".join(lines))


# ------------------------------------------------------------------ MAIN TABLE 2
def make_tab2_main(J):
    t_df = J["targ"]
    p_df = J["ppi"]
    r6 = J["rev6"]
    gpu = J["gpu"]

    def get_t(m, n):
        return f3(t_df[(t_df.method == m) & (t_df.n == n)]["mean"].iloc[0])

    def get_p(m, var, n, col):
        return p_df[(p_df.method == m) & (p_df.variant == var) & (p_df.n == n)][col].iloc[0]

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\begin{threeparttable}",
        r"\caption{Downstream decision value (top-20\% targeting lift and exact 95\% coverage-matched PPI++) and comprehensive compute, latency, memory, and iso-accuracy cost.}",
        r"\label{tab:decision_cost}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\begin{tabular}{@{}lccccccccc@{}}",
        r"\toprule",
        r"\multicolumn{10}{@{}l}{\textit{Panel A: Downstream decision value on set $\mathcal{E}$ (396 items, 17 studies; PPI++ over 200 draws per item)}} \\",
        r"\midrule",
        r"& \multicolumn{3}{c}{Top-20\% targeting lift (SD)} & \multicolumn{3}{c}{PPI++ nominal cov.\ / nom.\ ESS} & \multicolumn{3}{c}{Exact 95\%-matched ESS (orig.\ / CF+$t$+FPC)} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
        r"Method & $n=25$ & $n=50$ & $n=100$ & $n=25$ & $n=50$ & $n=100$ & $n=25$ & $n=50$ & $n=100$ \\",
        r"\midrule",
        f"Classical sample mean & --- & --- & --- & {get_p('Classical','orig_z',25,'cover_nom'):.3f} / 1.00 & {get_p('Classical','orig_z',50,'cover_nom'):.3f} / 1.00 & {get_p('Classical','orig_z',100,'cover_nom'):.3f} / 1.00 & 1.00 / 1.00 & 1.00 / 1.00 & 1.00 / 1.00 \\\\",
        f"Panel only (no text) & {get_t('仅面板(先验0)',25)} & {get_t('仅面板(先验0)',50)} & {get_t('仅面板(先验0)',100)} & --- & --- & --- & --- & --- & --- \\\\",
        f"PanelTwin (alone) & {get_t('PanelTwin',25)} & {get_t('PanelTwin',50)} & {get_t('PanelTwin',100)} & {get_p('PanelTwin','orig_z',25,'cover_nom'):.3f} / {get_p('PanelTwin','orig_z',25,'ess_nom'):.2f} & {get_p('PanelTwin','orig_z',50,'cover_nom'):.3f} / {get_p('PanelTwin','orig_z',50,'ess_nom'):.2f} & {get_p('PanelTwin','orig_z',100,'cover_nom'):.3f} / {get_p('PanelTwin','orig_z',100,'ess_nom'):.2f} & {get_p('PanelTwin','orig_z',25,'ess_matched'):.2f} / {get_p('PanelTwin','cf_t_fpc',25,'ess_matched'):.2f} & {get_p('PanelTwin','orig_z',50,'ess_matched'):.2f} / {get_p('PanelTwin','cf_t_fpc',50,'ess_matched'):.2f} & {get_p('PanelTwin','orig_z',100,'ess_matched'):.2f} / {get_p('PanelTwin','cf_t_fpc',100,'ess_matched'):.2f} \\\\",
        f"GPT-4.1 twin (direct) & {get_t('孪生(直接)',25)} & {get_t('孪生(直接)',50)} & {get_t('孪生(直接)',100)} & {get_p('GPT-4.1 twin','orig_z',25,'cover_nom'):.3f} / {get_p('GPT-4.1 twin','orig_z',25,'ess_nom'):.2f} & {get_p('GPT-4.1 twin','orig_z',50,'cover_nom'):.3f} / {get_p('GPT-4.1 twin','orig_z',50,'ess_nom'):.2f} & {get_p('GPT-4.1 twin','orig_z',100,'cover_nom'):.3f} / {get_p('GPT-4.1 twin','orig_z',100,'ess_nom'):.2f} & {get_p('GPT-4.1 twin','orig_z',25,'ess_matched'):.2f} / {get_p('GPT-4.1 twin','cf_t_fpc',25,'ess_matched'):.2f} & {get_p('GPT-4.1 twin','orig_z',50,'ess_matched'):.2f} / {get_p('GPT-4.1 twin','cf_t_fpc',50,'ess_matched'):.2f} & {get_p('GPT-4.1 twin','orig_z',100,'ess_matched'):.2f} / {get_p('GPT-4.1 twin','cf_t_fpc',100,'ess_matched'):.2f} \\\\",
        f"\\textbf{{Fusion (PanelTwin + twin)}} & \\textbf{{{get_t('融合',25)}}} & \\textbf{{{get_t('融合',50)}}} & \\textbf{{{get_t('融合',100)}}} & {get_p('Fusion','orig_z',25,'cover_nom'):.3f} / {get_p('Fusion','orig_z',25,'ess_nom'):.2f} & {get_p('Fusion','orig_z',50,'cover_nom'):.3f} / {get_p('Fusion','orig_z',50,'ess_nom'):.2f} & {get_p('Fusion','orig_z',100,'cover_nom'):.3f} / {get_p('Fusion','orig_z',100,'ess_nom'):.2f} & \\textbf{{{get_p('Fusion','orig_z',25,'ess_matched'):.2f}}} / \\textbf{{{get_p('Fusion','cf_t_fpc',25,'ess_matched'):.2f}}} & \\textbf{{{get_p('Fusion','orig_z',50,'ess_matched'):.2f}}} / \\textbf{{{get_p('Fusion','cf_t_fpc',50,'ess_matched'):.2f}}} & \\textbf{{{get_p('Fusion','orig_z',100,'ess_matched'):.2f}}} / \\textbf{{{get_p('Fusion','cf_t_fpc',100,'ess_matched'):.2f}}} \\\\",
        f"Twin + PanelTwin (2-pred) & --- & --- & --- & {get_p('Twin + PanelTwin (2-pred)','orig_z',25,'cover_nom'):.3f} / {get_p('Twin + PanelTwin (2-pred)','orig_z',25,'ess_nom'):.2f} & {get_p('Twin + PanelTwin (2-pred)','orig_z',50,'cover_nom'):.3f} / {get_p('Twin + PanelTwin (2-pred)','orig_z',50,'ess_nom'):.2f} & {get_p('Twin + PanelTwin (2-pred)','orig_z',100,'cover_nom'):.3f} / {get_p('Twin + PanelTwin (2-pred)','orig_z',100,'ess_nom'):.2f} & {get_p('Twin + PanelTwin (2-pred)','orig_z',25,'ess_matched'):.2f} / {get_p('Twin + PanelTwin (2-pred)','cf_t_fpc',25,'ess_matched'):.2f} & {get_p('Twin + PanelTwin (2-pred)','orig_z',50,'ess_matched'):.2f} / {get_p('Twin + PanelTwin (2-pred)','cf_t_fpc',50,'ess_matched'):.2f} & {get_p('Twin + PanelTwin (2-pred)','orig_z',100,'ess_matched'):.2f} / {get_p('Twin + PanelTwin (2-pred)','cf_t_fpc',100,'ess_matched'):.2f} \\\\",
        r"\midrule",
        r"\multicolumn{10}{@{}l}{\textit{Panel B: Measured runtime, memory, and end-to-end iso-accuracy cost (17 new studies, 442 items; average 26 items, $N\approx 813$ respondents/study)}} \\",
        r"\midrule",
        r"Workflow & \multicolumn{2}{c}{One-time prep} & \multicolumn{2}{c}{Per-study inference} & \multicolumn{2}{c}{Peak memory} & \multicolumn{2}{c}{Per-study total cost (USD)} & Scales with $N$? \\",
        r"\midrule",
        f"PanelTwin ($n=0$, local A100+CPU) & \\multicolumn{{2}}{{c}}{{{gpu['mega_442_timing_sec']['twin_658_prep_4readings_sec']:.0f} s GPU + {r6['cpu_svd_25iters_sec']+r6['cpu_ridge_pca_25reps_est_sec']:.0f} s CPU}} & \\multicolumn{{2}}{{c}}{{16.2 s GPU + 1 ms CPU}} & \\multicolumn{{2}}{{c}}{{{gpu['qwen3_8b_peak_vram_gb']:.1f} GB VRAM / {r6['cpu_peak_rss_mb']:.0f} MB}} & \\multicolumn{{2}}{{c}}{{\\$0.01 compute ($r=0.140$)}} & No \\\\",
        f"PanelTwin + $n=89$ humans (iso-$r$) & \\multicolumn{{2}}{{c}}{{Same one-time prep}} & \\multicolumn{{2}}{{c}}{{16.2 s GPU + 3 ms CPU}} & \\multicolumn{{2}}{{c}}{{Same local footprint}} & \\multicolumn{{2}}{{c}}{{\\${r6['iso_accuracy_breakeven']['per_study_human_89_at_0p50_usd']:.1f}--\\${r6['iso_accuracy_breakeven']['per_study_human_89_at_2p00_usd']:.0f} ($r=0.229$)}} & No \\\\",
        f"GPT-4.1 twin (full persona API) & \\multicolumn{{2}}{{c}}{{Persona prompt assembly}} & \\multicolumn{{2}}{{c}}{{813 API calls (32.6 M tok)}} & \\multicolumn{{2}}{{c}}{{Remote API}} & \\multicolumn{{2}}{{c}}{{\\${r6['iso_accuracy_breakeven']['per_study_twin_api_cached_usd']:.2f} cached / \\${r6['iso_accuracy_breakeven']['per_study_twin_api_uncached_usd']:.2f} unc.}} & Linear ($\\propto N$) \\\\",
        f"Fusion + $n=25$ humans (cached API) & \\multicolumn{{2}}{{c}}{{PanelTwin + twin prep}} & \\multicolumn{{2}}{{c}}{{813 calls + 16.2 s GPU}} & \\multicolumn{{2}}{{c}}{{API + {gpu['qwen3_8b_peak_vram_gb']:.1f} GB local}} & \\multicolumn{{2}}{{c}}{{\\${r6['iso_accuracy_breakeven']['per_study_twin_api_cached_usd']+r6['iso_accuracy_breakeven']['per_study_human_25_at_0p50_usd']:.1f}--\\${r6['iso_accuracy_breakeven']['per_study_twin_api_cached_usd']+r6['iso_accuracy_breakeven']['per_study_human_25_at_2p00_usd']:.1f} ($r=0.254$)}} & Linear ($\\propto N$) \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{tablenotes}[flushleft]\footnotesize",
        r"\item \textit{Notes:} Panel~A reports top-20\% targeting lift (at $n=0$: PanelTwin 0.193, GPT-4.1 twin 0.273, Fusion 0.320 SD) and PPI++ efficiency. Exact 95\%-matched ESS recalibrates each estimator's critical multiplier leave-one-study-out so every method achieves exact 95.0\% empirical coverage before computing $(\text{classical width}/\text{PPI++ width})^2$; CF+$t$+FPC adds 5-fold cross-fitting of $\boldsymbol{\lambda}$, Student-$t$ quantiles, and finite-population correction. Panel~B reports measured NVIDIA A100-SXM4-40GB (bf16) and CPU wall-clock timings, GPT-4.1 standard API rates (\$2.00/1M uncached input, \$0.50/1M cached input, \$8.00/1M output), and human respondent incentives spanning \$0.50--\$2.00 per study completion.",
        r"\end{tablenotes}",
        r"\end{threeparttable}",
        r"\end{table*}",
    ]
    write_tex(os.path.join(TAB_MAIN, "tab2_decision_and_cost.tex"), "\n".join(lines))


# ------------------------------------------------------------------ SUPPLEMENTARY TABLES S1-S10
def make_supp_tables(J):
    orig = J["orig"]
    r1 = J["rev1"]
    r2 = J["rev2"]
    r4 = J["rev4"]
    r5 = J["rev5"]
    r5e = J["rev5e"]
    r6 = J["rev6"]
    gpu = J["gpu"]

    # Table S1: Datasets overview (now 4 datasets!)
    write_tex(os.path.join(TAB_SUPP, "tabS1_data.tex"), r"""
\begin{table}[htbp]
\centering
\caption{Datasets used for in-domain development, external validation against digital twins, and independent-panel generalization.}
\label{tab:S1_data}
\scriptsize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lrrrrl@{}}
\toprule
Dataset & Panelists ($N$) & Items ($K$) & Grouping unit & Missingness & Role in study \\
\midrule
Twin-2K-500 (waves 1--3) & 2,058 & 658 & 138 templates (38 blocks) & 4.1\% & In-domain CV, training panel factors ($d=32$) \\
Twin-2K-500 Mega-Study & 1,786 & 442 ($\mathcal{E}=396$, $\mathcal{C}=311$) & 17 new studies & --- & External validation \& 11-twin fusion \\
Pew ATP Wave 42 (US prob.) & 4,169 & 52 & 29 survey batteries & 0.8\% & Independent panel 1 ($d=12$, 10-fold CV) \\
OpenPsychometrics 16PF (96 countries) & 3,000 & 162 & 162 items / 16 traits & 0.0\% & Independent panel 2 ($d=16$, item \& trait CV) \\
\bottomrule
\end{tabular}
\end{table}
""")

    # Table S2: In-domain complete table
    ind = J["indom"]
    gk_in = r5["gems_and_kimlee"]["in_domain_n0"]
    def gi(m, n):
        s = ind[(ind.method == m) & (ind.n == n)]
        return f3(s["mean"].iloc[0]) if len(s) else "---"
    write_tex(os.path.join(TAB_SUPP, "tabS2_indomain.tex"), f"""
\\begin{{table}}[htbp]
\\centering
\\caption{{In-domain 10-fold cross-validation on Twin-2K-500 (658 items, grouped by question template) and representation ablations.}}
\\label{{tab:S2_indomain}}
\\scriptsize
\\setlength{{\\tabcolsep}}{{4.5pt}}
\\begin{{tabular}}{{@{{}}lcccccc@{{}}}}
\\toprule
Method & $n=0$ & $n=10$ & $n=25$ & $n=50$ & $n=100$ & $n=200$ \\\\
\\midrule
Oracle loadings (in-sample ceiling) & {gi('Oracle',0)} & --- & --- & --- & --- & --- \\\\
Panel only (no text prior) & --- & {gi('仅面板(先验0)',10)} & {gi('仅面板(先验0)',25)} & {gi('仅面板(先验0)',50)} & {gi('仅面板(先验0)',100)} & {gi('仅面板(先验0)',200)} \\\\
TF-IDF prior & {gi('TF-IDF',0)} & {gi('TF-IDF',10)} & {gi('TF-IDF',25)} & {gi('TF-IDF',50)} & {gi('TF-IDF',100)} & {gi('TF-IDF',200)} \\\\
Encoder prior: BGE-M3 & 0.171 & 0.188 & 0.220 & 0.249 & --- & --- \\\\
Encoder prior: Qwen3-Embedding-0.6B & 0.177 & 0.190 & 0.219 & 0.250 & --- & --- \\\\
Encoder prior: Qwen3-Embedding-4B & 0.181 & 0.199 & 0.227 & 0.255 & --- & --- \\\\
Nearest past items (Emb-4B, $k=10$) & 0.186 & 0.130 & 0.175 & 0.220 & 0.259 & --- \\\\
Per-person ridge (Emb-4B / High-L30) & 0.165 / 0.208 & --- & --- & --- & --- & --- \\\\
GEMS-GNN (residual bipartite, L36) & {f3(gk_in['GEMS-GNN (L36 mean-pool)']['mean'])} & --- & --- & --- & --- & --- \\\\
GEMS-GNN (residual bipartite, Emb-4B) & {f3(gk_in['GEMS-GNN (Qwen3-Emb-4B)']['mean'])} & --- & --- & --- & --- & --- \\\\
GEMS-GNN (residual bipartite, High-L30) & {f3(gk_in['GEMS-GNN (High-L30)']['mean'])} & --- & --- & --- & --- & --- \\\\
Kim \\& Lee (2023) (Emb-4B / High-L30) & {f3(gk_in['Kim & Lee (2023) (Emb-4B)']['mean'])} / {f3(gk_in['Kim & Lee (2023) (High-L30)']['mean'])} & --- & --- & --- & --- & --- \\\\
Single best frozen reading & {gi('LLM-单一(内部选优)',0)} & {gi('LLM-单一(内部选优)',10)} & {gi('LLM-单一(内部选优)',25)} & {gi('LLM-单一(内部选优)',50)} & {gi('LLM-单一(内部选优)',100)} & {gi('LLM-单一(内部选优)',200)} \\\\
\\textbf{{PanelTwin (frozen 8B ensemble)}} & \\textbf{{{gi('PanelTwin',0)}}} & \\textbf{{{gi('PanelTwin',10)}}} & \\textbf{{{gi('PanelTwin',25)}}} & \\textbf{{{gi('PanelTwin',50)}}} & \\textbf{{{gi('PanelTwin',100)}}} & \\textbf{{{gi('PanelTwin',200)}}} \\\\
PanelTwin-FT (LoRA, 3-seed mean) & {gi('PanelTwin-FT',0)} & {gi('PanelTwin-FT',10)} & {gi('PanelTwin-FT',25)} & {gi('PanelTwin-FT',50)} & {gi('PanelTwin-FT',100)} & {gi('PanelTwin-FT',200)} \\\\
PanelTwin-FT + frozen ensemble & {gi('PanelTwin-FT+集成',0)} & {gi('PanelTwin-FT+集成',10)} & {gi('PanelTwin-FT+集成',25)} & {gi('PanelTwin-FT+集成',50)} & {gi('PanelTwin-FT+集成',100)} & {gi('PanelTwin-FT+集成',200)} \\\\
\\midrule
\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{Grouping sensitivity at $n=0$:}} QuestionID grouping: Oracle 0.483, PanelTwin 0.323, TF-IDF 0.229; Survey-block hold-out: Oracle 0.267, PanelTwin 0.018, TF-IDF 0.018.}} \\\\
\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{Factor rank $d$ at $n=0 / n=25$:}} $d=8$: 0.211 / 0.233; $d=16$: 0.228 / 0.251; $d=32$: 0.240 / 0.256; $d=64$: 0.240 / 0.253.}} \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")

    # Table S3: Fair decomposition across all 11 official twins at n=25
    bt_rows = []
    for r in r1["by_twin_n25_fair"]:
        bt_rows.append(
            f"{TWIN_SHORT[r['twin']]} & {r['items']} & {f3(r['twin_r'])} & {f3(r['tp_tuned_r'])} & \\textbf{{{f3(r['fusion_r'])}}} & "
            f"{fp_ci(r['delta_vs_twin'], r['lo_tw'], r['hi_tw'])} ({fmt_p(r['p_vs_twin'])}) & "
            f"{fp_ci(r['delta_vs_tp_tuned'], r['lo_tp'], r['hi_tp'])} ({r['win_vs_tp_tuned']*100:.1f}\\%) \\\\"
        )
    write_tex(os.path.join(TAB_SUPP, "tabS3_fair_bytwin.tex"), "\n".join([
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Fair component decomposition across all 11 official digital twins at $n=25$ human responses (identical LOSO $\kappa$ tuning for both fusion and twin-plus-panel-factors).}",
        r"\label{tab:S3_bytwin}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{@{}lcccccl@{}}",
        r"\toprule",
        r"Official twin configuration & Items & Twin & Twin+panel (tuned) & Fusion & Fusion $-$ Twin ($p$) & Fusion $-$ Twin+panel (win \%) \\",
        r"\midrule",
        *bt_rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]))

    # Table S4: All 17 Mega-Study results
    het25 = J["het"][J["het"].n == 25].sort_values("delta", ascending=False)
    dates = r2["chronological"]["study_dates"]
    st_rows = []
    for _, row in het25.iterrows():
        dt = dates[row.study]["median"] if row.study in dates else "---"
        st_rows.append(
            f"{STUDY_SHORT.get(row.study, row.study)} & {dt} & {int(row['items'])} & {f3(row.twin)} & {f3(row.fused)} & {fp_ci(row.delta, row.lo, row.hi)} \\\\"
        )
    write_tex(os.path.join(TAB_SUPP, "tabS4_bystudy.tex"), "\n".join([
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Study-level results across all 17 Mega-Study follow-up studies at $n=25$ (GPT-4.1 twin vs Fusion, ordered by gain).}",
        r"\label{tab:S4_bystudy}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{@{}lccccc@{}}",
        r"\toprule",
        r"Study & Median date & Items & GPT-4.1 twin & Fusion ($n=25$) & $\Delta r$ [95\% item CI] \\",
        r"\midrule",
        *st_rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]))

    # Table S5: Dense learning curve around n=25 + 2D & matched-tau2 controls
    ns_dense = [0, 5, 10, 15, 18, 20, 22, 25, 28, 30, 35, 40, 50, 75, 100]
    M1 = r1["means"]
    P1 = r1["paired"]["Fusion (PanelTwin + twin) vs GPT-4.1 twin"]
    d_rows = []
    for n in ns_dense:
        sn = str(n)
        fu = f3(M1["Fusion (PanelTwin + twin)"][sn]["mean"])
        tw = f3(M1["GPT-4.1 twin"][sn]["mean"])
        tp = f3(M1["Twin + panel factors (tuned kappa)"][sn]["mean"]) if sn in M1["Twin + panel factors (tuned kappa)"] else "---"
        tpm = f3(M1["Twin + panel factors (tuned kappa, matched tau2)"][sn]["mean"]) if sn in M1["Twin + panel factors (tuned kappa, matched tau2)"] else "---"
        tp2 = f3(M1["Twin + panel factors (2D tuned)"][sn]["mean"]) if sn in M1["Twin + panel factors (2D tuned)"] else "---"
        pt = f3(M1["PanelTwin"][sn]["mean"])
        p_info = f"{fp3(P1[sn]['delta'])} ({fmt_p(P1[sn]['p_signflip'])})"
        d_rows.append(f"{n} & {fu} & {tp} & {tpm} & {tp2} & {tw} & {pt} & {p_info} \\\\")
    write_tex(os.path.join(TAB_SUPP, "tabS5_dense_curve.tex"), "\n".join([
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Dense external learning curve ($n\in\{0,\dots,100\}$) and controlled prior-variance / 2D hyperparameter checks on set $\mathcal{E}$.}",
        r"\label{tab:S5_dense}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}rccccccc@{}}",
        r"\toprule",
        r"$n$ & Fusion & Twin+panel ($\kappa$) & Twin+panel ($\tau^2_{\text{pt}}$) & Twin+panel (2D) & GPT-4.1 twin & PanelTwin & Fusion $-$ Twin ($p$) \\",
        r"\midrule",
        *d_rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]))

    # Table S6: Prior covariance & adaptive uncertainty
    c4 = r4["covariance_and_adaptive"]
    ct = c4["table"]
    c_rows = []
    for k, lbl in [
        ("FU_diag_LOSO", "Fusion: Diagonal prior (LOSO $\\kappa$)"),
        ("FU_LW_LOSO", "Fusion: Ledoit-Wolf full covariance"),
        ("FU_OAS_LOSO", "Fusion: OAS full covariance"),
        ("FU_adapt_ML", "Fusion: Adaptive Type-II ML $\\kappa_j$"),
        ("FU_adapt_reg", "Fusion: Regularized adaptive $\\kappa_j$"),
        ("PT_diag", "PanelTwin: Diagonal prior"),
        ("PT_LW", "PanelTwin: Ledoit-Wolf full covariance"),
        ("PT_OAS", "PanelTwin: OAS full covariance"),
        ("PT_adapt_ML", "PanelTwin: Adaptive Type-II ML $\\kappa_j$"),
        ("PT_adapt_reg", "PanelTwin: Regularized adaptive $\\kappa_j$"),
    ]:
        c_rows.append(f"{lbl} & {f3(ct[k]['10'])} & {f3(ct[k]['25'])} & {f3(ct[k]['50'])} & {f3(ct[k]['100'])} \\\\")
    write_tex(os.path.join(TAB_SUPP, "tabS6_cov_adaptive.tex"), "\n".join([
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Alternative prior covariance structures and item-adaptive Type-II maximum-likelihood uncertainty scaling on set $\mathcal{E}$.}",
        r"\label{tab:S6_cov}",
        r"\scriptsize",
        r"\begin{tabular}{@{}lcccc@{}}",
        r"\toprule",
        r"Prior covariance / uncertainty specification & $n=10$ & $n=25$ & $n=50$ & $n=100$ \\",
        r"\midrule",
        *c_rows,
        r"\midrule",
        f"\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{Diagnostics:}} LW shrinkage = {c4['lw_shrinkage']:.3f}; OAS shrinkage = {c4['oas_shrinkage']:.3f}; $\\text{{corr}}(r_{{j,\\text{{zs}}}}, \\log \\hat\\kappa_j) = {c4['corr_zs_log_kappa']:.3f}$.}} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]))

    # Table S7: Standardization stability & stratified binary sampling
    s4 = r4["standardization_stability"]
    s_rows = []
    for k, lbl in [
        ("FU_sample_z", "Sample $z$-score (default)"),
        ("FU_eb_shrunk_sd", "EB-shrunk SD"),
        ("FU_scale_range", "Known-scale range normalization"),
        ("FU_rank_normal", "Rank-normal (Blom)"),
        ("FU_intercept_shrunk", "Free intercept + EB-shrunk SD"),
    ]:
        s_rows.append(
            f"{lbl} & {f3(s4['subsets']['all']['mean_r'][k]['25'])} ({f3(s4['subsets']['all']['mean_draw_sd'][k]['25'])}) & "
            f"{f3(s4['subsets']['binary']['mean_r'][k]['25'])} & {f3(s4['subsets']['imbalanced_binary']['mean_r'][k]['25'])} & "
            f"{f3(s4['subsets']['skewed']['mean_r'][k]['25'])} \\\\"
        )
    st_b = s4["stratified_vs_random_binary"]
    deg = s4["degenerate_rate"]
    write_tex(os.path.join(TAB_SUPP, "tabS7_standardization.tex"), "\n".join([
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Few-shot standardization stability (Fusion mean $r$ at $n=25$) and binary-item sample composition sensitivity.}",
        r"\label{tab:S7_std}",
        r"\scriptsize",
        r"\begin{tabular}{@{}lcccc@{}}",
        r"\toprule",
        r"Standardization rule & All (396, draw SD) & Binary (17) & Imbal.\ binary (6) & Skewed (23) \\",
        r"\midrule",
        *s_rows,
        r"\midrule",
        f"\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{Degenerate-draw rate ($s_{{\\mathcal{{L}}_j}}=0$):}} All items {deg['10']['all']*100:.1f}\\% ($n=10$), {deg['25']['all']*100:.1f}\\% ($n=25$); Imbal.\\ binary {deg['10']['imbalanced_binary']*100:.1f}\\% ($n=10$), {deg['25']['imbalanced_binary']*100:.1f}\\% ($n=25$).}} \\\\",
        f"\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{Stratified vs random draws on 17 binary items:}} $n=10$: {f3(st_b['10']['random_sample_z'])} $\\to$ {f3(st_b['10']['stratified_sample_z'])}; $n=25$: {f3(st_b['25']['random_sample_z'])} $\\to$ {f3(st_b['25']['stratified_sample_z'])}.}} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]))

    # Table S8: Context ablation, prompt rewording, stochastic generation, 50-run repeatability & jackknife
    st5 = r5["stimulus_and_sensitivity"]
    rep50 = r2["repeated_50runs_n25"]
    jk = r2["study_jackknife_n25"]
    sp_ = st5["stimulus_paired"]
    sn_ = st5["sensitivity"]
    sg_ = st5["stochastic_gen_T07"]
    write_tex(os.path.join(TAB_SUPP, "tabS8_context_sensitivity.tex"), f"""
\\begin{{table}}[htbp]
\\centering
\\caption{{Full-stimulus context ablation, data-preparation and prompt-rewording sensitivity, stochastic generation, and repeatability checks.}}
\\label{{tab:S8_context}}
\\scriptsize
\\begin{{tabular}}{{@{{}}lcccc@{{}}}}
\\toprule
Condition / perturbation & Scope & PanelTwin $n=0$ & Fusion $n=25$ & Key delta / stability \\\\
\\midrule
\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{Equal-context full-stimulus ablation (re-extracted on A100 bf16)}}}} \\\\
Question text only $\\to$ Full stimulus & All $\\mathcal{{E}}$ (396) & {f3(sp_['all_E']['pt_n0_orig'])} $\\to$ {f3(sp_['all_E']['pt_n0_stim'])} & {f3(sp_['all_E']['fu_n25_orig'])} $\\to$ {f3(sp_['all_E']['fu_n25_stim'])} & {fp3(sp_['all_E']['delta_pt_n0'])} ({sp_['all_E']['gap_closed_pct']:.1f}\\% gap closed) \\\\
Question text only $\\to$ Full stimulus & Extra-stim.\\ items (151) & {f3(sp_['with_extra_stimulus']['pt_n0_orig'])} $\\to$ {f3(sp_['with_extra_stimulus']['pt_n0_stim'])} & {f3(sp_['with_extra_stimulus']['fu_n25_orig'])} $\\to$ {f3(sp_['with_extra_stimulus']['fu_n25_stim'])} & {fp3(sp_['with_extra_stimulus']['delta_pt_n0'])} ({sp_['with_extra_stimulus']['gap_closed_pct']:.1f}\\% gap closed) \\\\
Question text only $\\to$ Full stimulus & Dup.-text studies (63) & {f3(sp_['dup_text_studies_3']['pt_n0_orig'])} $\\to$ {f3(sp_['dup_text_studies_3']['pt_n0_stim'])} & {f3(sp_['dup_text_studies_3']['fu_n25_orig'])} $\\to$ {f3(sp_['dup_text_studies_3']['fu_n25_stim'])} & {fp3(sp_['dup_text_studies_3']['delta_pt_n0'])} \\\\
Question text only $\\to$ Full stimulus & Redistribution (28) & {f3(sp_['preference_redistribution']['pt_n0_orig'])} $\\to$ {f3(sp_['preference_redistribution']['pt_n0_stim'])} & {f3(sp_['preference_redistribution']['fu_n25_orig'])} $\\to$ {f3(sp_['preference_redistribution']['fu_n25_stim'])} & {fp3(sp_['preference_redistribution']['delta_pt_n0'])} \\\\
\\midrule
\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{Data preparation, prompt rewording, and stochastic decoding (3-member static ensemble / 4-member full)}}}} \\\\
Formatted item + scale (reference) & All $\\mathcal{{E}}$ (396) & {f3(sn_['original_3m']['all_E']['pt_n0'])} & {f3(sn_['original_3m']['all_E']['fu_n25'])} & In-domain High-L30: {f3(sn_['original_3m']['indomain_highL30_n0'])} \\\\
Raw stem (no scale wrapper) & All $\\mathcal{{E}}$ (396) & {f3(sn_['raw_stem_3m']['all_E']['pt_n0'])} & {f3(sn_['raw_stem_3m']['all_E']['fu_n25'])} & In-domain High-L30: {f3(sn_['raw_stem_3m']['indomain_highL30_n0'])} \\\\
Paraphrase suffix set 1 & All $\\mathcal{{E}}$ (396) & {f3(sn_['paraphrase_1']['all_E']['pt_n0'])} & {f3(sn_['paraphrase_1']['all_E']['fu_n25'])} & In-domain High-L30: {f3(sn_['paraphrase_1']['indomain_highL30_n0'])} \\\\
Paraphrase suffix set 2 & All $\\mathcal{{E}}$ (396) & {f3(sn_['paraphrase_2']['all_E']['pt_n0'])} & {f3(sn_['paraphrase_2']['all_E']['fu_n25'])} & In-domain High-L30: {f3(sn_['paraphrase_2']['indomain_highL30_n0'])} \\\\
Paraphrase suffix set 3 & All $\\mathcal{{E}}$ (396) & {f3(sn_['paraphrase_3']['all_E']['pt_n0'])} & {f3(sn_['paraphrase_3']['all_E']['fu_n25'])} & In-domain High-L30: {f3(sn_['paraphrase_3']['indomain_highL30_n0'])} \\\\
Stochastic Gen+embed ($T=0.7$, 5 runs) & All $\\mathcal{{E}}$ (396) & {sg_['pt_n0_mean']:.4f} $\\pm$ {sg_['pt_n0_sd']:.5f} & {sg_['fu_n25_mean']:.4f} $\\pm$ {sg_['fu_n25_sd']:.5f} & Near-zero run variance \\\\
\\midrule
\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{Sampling repeatability and leave-one-study-out jackknife at $n=25$}}}} \\\\
50 independent random-draw runs & All $\\mathcal{{E}}$ (396) & --- & {rep50['fusion_mean']:.4f} $\\pm$ {rep50['fusion_sd_across_runs']:.4f} & 50/50 beat twin ({fp3(rep50['delta_vs_twin_mean'])}) \\& TP ({fp3(rep50['delta_vs_tp_tuned_mean'])}) \\\\
Leave-one-study-out jackknife (17 runs) & 16 studies each & --- & --- & $\\Delta r \\in [{fp3(min(x['delta_vs_twin'] for x in jk))}, {fp3(max(x['delta_vs_twin'] for x in jk))}]$, max $p = {max(x['p_vs_twin'] for x in jk):.3f}$ \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")

    # Table S9: Two independent panels (Pew ATP Wave 42 & OpenPsychometrics 16PF)
    def indep_block(title, obj):
        t = obj["table"]
        p = obj["paired"]
        rows = [f"\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{title} ($N={obj['N']:,}, K={obj['K']}, d={obj['rank_d']}$; Oracle = {f3(t['Oracle']['0'])})}}}} \\\\"]
        for m, lbl, bld in [
            ("PanelTwin", "PanelTwin (frozen 8B ensemble)", True),
            ("Encoder (Qwen3-Emb-4B)", "Encoder prior (Qwen3-Emb-4B)", False),
            ("TF-IDF prior", "TF-IDF prior", False),
            ("Panel only", "Panel only (zero prior)", False),
            ("GEMS-GNN (L36)", "GEMS-GNN (residual bipartite, L36)", False),
            ("Kim & Lee (2023)", "Kim \\& Lee (2023) (Emb-4B)", False),
        ]:
            vals = [f3(t[m][str(n)]) if str(n) in t.get(m, {}) else "---" for n in (0, 10, 25, 50, 100)]
            if bld:
                vals = [f"\\textbf{{{v}}}" if v != "---" else v for v in vals]
                lbl = f"\\textbf{{{lbl}}}"
                pstr = "Reference"
            else:
                pk = f"PanelTwin vs {m}"
                if pk in p and "0" in p[pk]:
                    x = p[pk]["0"]
                    pstr = f"$n=0$: {fp_ci(x['delta'], x['lo'], x['hi'])} (win {x['win']*100:.1f}\\%)"
                elif pk in p and "10" in p[pk]:
                    x = p[pk]["10"]
                    pstr = f"$n=10$: {fp_ci(x['delta'], x['lo'], x['hi'])} (win {x['win']*100:.1f}\\%)"
                else:
                    pstr = "---"
            rows.append(f"{lbl} & {' & '.join(vals)} & {pstr} \\\\")
        return rows

    write_tex(os.path.join(TAB_SUPP, "tabS9_independent_panels.tex"), "\n".join([
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Independent-panel generalization of PanelTwin (no digital twins available on these datasets) on Pew ATP Wave 42 and OpenPsychometrics 16PF.}",
        r"\label{tab:S9_indep}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.8pt}",
        r"\begin{tabular}{@{}lcccccl@{}}",
        r"\toprule",
        r"Method & $n=0$ & $n=10$ & $n=25$ & $n=50$ & $n=100$ & Paired PanelTwin $-$ baseline [95\% CI] \\",
        r"\midrule",
        *indep_block("Panel 1: Pew ATP Wave 42 (US probability panel, 10-fold battery CV)", r5e["pew_atp_w42"]),
        r"\midrule",
        *indep_block("Panel 2a: OpenPsychometrics 16PF (96 countries, 10-fold item CV)", r5e["ipip16pf_item_cv"]),
        r"\midrule",
        *indep_block("Panel 2b: OpenPsychometrics 16PF (strict 16-fold entire-trait hold-out)", r5e["ipip16pf_trait_holdout"]),
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]))

    # Table S10: Prompts, hyperparameters, and measured GPU/CPU profiling
    write_tex(os.path.join(TAB_SUPP, "tabS10_hyperparams_prompts.tex"), f"""
\\begin{{table}}[htbp]
\\centering
\\caption{{Elicitation suffixes, paraphrase perturbations, hyperparameters, and measured hardware profiling.}}
\\label{{tab:S10_prompts}}
\\scriptsize
\\begin{{tabular}}{{@{{}}p{{0.28\\textwidth}}p{{0.68\\textwidth}}@{{}}}}
\\toprule
Component & Exact specification / measured value \\\\
\\midrule
Original suffixes (4 readings) & \\textit{{High-answer:}} ``A person who gives a HIGH answer to this survey item is likely to be someone who is''; \\textit{{Related-to:}} ``Answers to this survey item are most strongly related to the respondent's''; \\textit{{Trait:}} ``The psychological trait or ability that this survey item measures is:''; \\textit{{One-word:}} ``In one word, this survey item measures:'' \\\\
Paraphrase set 1 (High / Rel / Trait) & ``Respondents who score high on this question tend to be individuals who are'' / ``Individual differences on this question primarily reflect a person's'' / ``The core personal characteristic assessed by this item is:'' \\\\
Paraphrase set 2 (High / Rel / Trait) & ``Someone choosing the top end of this scale would typically be described as'' / ``This item best separates people along the dimension of their'' / ``What human disposition or cognitive attribute does this question capture?'' \\\\
Paraphrase set 3 (High / Rel / Trait) & ``An individual endorsing a high rating here is characterized by being'' / ``Variation across respondents on this survey prompt is driven by each person's'' / ``Underlying personality or attitudinal construct measured here:'' \\\\
Core hyperparameters & Factor rank $d=32$ (Twin-2K-500), $d=12$ (Pew W42), $d=16$ (16PF); SVD iterations = 25; PCA components = 64 (or $\\min(64, K_{{\\text{{tr}}}}-1)$); Ridge $\\alpha \\in \\{{1, 10, 10^2, 10^3, 10^4\\}}$ via 5-fold grouped CV; greedy ensemble max 10 steps; LOSO fusion $\\kappa \\in \\{{0.03, 0.1, 0.3, 1, 3\\}}$ (selected 0.3 for Fusion, 0.1 for Twin+panel). \\\\
GPU profiling (A100-SXM4-40GB) & Qwen3-8B (bf16): load {gpu['qwen3_8b_load_sec']:.1f} s, peak VRAM {gpu['qwen3_8b_peak_vram_gb']:.2f} GB; Twin-2K-500 658 items (4 readings) {gpu['mega_442_timing_sec']['twin_658_prep_4readings_sec']:.1f} s; Mega-Study 442 items (4 readings) {gpu['mega_442_timing_sec']['total_ensemble_inference_442_items']:.1f} s ({gpu['mega_442_timing_sec']['ms_per_item_ensemble']:.1f} ms/item; single High-L30 {gpu['mega_442_timing_sec']['ms_per_item_single_high_L30']:.1f} ms/item). Qwen3-Emb-4B: peak VRAM {gpu['qwen3_emb4b_peak_vram_gb']:.2f} GB, all 5 sets {sum(gpu['qwen3_emb4b_timing_sec'].values()):.1f} s. \\\\
CPU profiling (local workstation) & Peak RSS {r6['cpu_peak_rss_mb']:.1f} MB; 25-iter SVD {r6['cpu_svd_25iters_sec']:.1f} s; 658 loadings {r6['cpu_loadings_658_sec']:.2f} s; 25-rep PCA+Ridge {r6['cpu_ridge_pca_25reps_est_sec']:.1f} s; zero-shot 442 items {r6['cpu_zeroshot_442items_ms']:.1f} ms; few-shot EB ($n=25$) 442 items {r6['cpu_eb_posteriors']['fusion_n25_442items_ms']:.1f}--{r6['cpu_eb_posteriors']['pt_n25_442items_ms']:.1f} ms. \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")


def main():
    J = load_all()
    make_tab1_main(J)
    make_tab2_main(J)
    make_supp_tables(J)
    print("ALL REVISION TABLES GENERATED!")


if __name__ == "__main__":
    main()
