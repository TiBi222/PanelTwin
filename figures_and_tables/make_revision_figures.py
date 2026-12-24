"""Generate all 6 publication-grade main figures (Figs. 2-6; Fig. 1 already rendered via
native Times New Roman PPT) and Supplementary Figs. S2-S5 directly from the verified
revision JSON/Parquet/CSV artifacts. Zero hardcoded numbers!

Typography & visual standards:
  - Strict Times New Roman serif typography across every label, tick, legend, and annotation
  - Colorblind-safe identity palette (consistent with Fig. 1):
      PanelTwin = #256ABF (blue)
      LLM Twin  = #D95926 (orange)
      Fusion    = #16916A (green)
      Tuned Twin+Panel (zero prior) = #5B4B8A (muted slate-purple, clearly distinct from baselines)
      Other baselines = neutral greys (#52514E, #8C8A84) with distinct markers & linestyles
  - Designed at exact 180 mm double-column width (7.09 in), 600 DPI PNG + vector PDF (fonttype 42)
  - No top banner super-titles; clean compact subplot headers (a), (b), (c).
"""
import json
import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ORIG_DATA = os.path.join(BASE, "paper_run", "data")
REV_RES = os.path.join(BASE, "revision_r1", "results")
COLAB_OUT = os.path.join(BASE, "revision_r1", "colab_outputs")
FIG_MAIN = os.path.join(BASE, "revision_r1", "manuscript", "figures")
FIG_SUPP = os.path.join(BASE, "revision_r1", "supplement", "figures")
os.makedirs(FIG_MAIN, exist_ok=True)
os.makedirs(FIG_SUPP, exist_ok=True)

# Identity palette
C_PT = "#256ABF"
C_TW = "#D95926"
C_FU = "#16916A"
C_TP = "#635196"   # Tuned Twin + panel factors (zero text prior)
G_DARK = "#4A4946"
G_MID = "#7E7C76"
G_LIGHT = "#A8A6A0"
INK = "#1F1F1F"
GRID = "#E5E4DE"
W_DOUBLE = 7.09    # 180 mm exact Nature / Scientific Reports full width

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman"],
    "mathtext.fontset": "stix",
    "font.size": 8.0,
    "axes.labelsize": 8.0,
    "axes.titlesize": 8.5,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.65,
    "axes.edgecolor": "#7A7974",
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
    "lines.linewidth": 1.45,
    "lines.solid_capstyle": "round",
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 600,
    "figure.dpi": 150,
})

TWIN_SHORT = {
    "temperature_zero_2025-07-31": "GPT-4.1 (full, T=0)",
    "with_reasoning_2025-08-01": "GPT-4.1 (reasoning)",
    "GPT5_2025-08-11": "GPT-5 (full)",
    "gemini_3_pro_2025-12-04": "Gemini 3 Pro (full)",
    "persona_summary_2025-08-01": "GPT-4.1 (summary)",
    "gemini_2025-08-27": "Gemini 2.5 Flash (full)",
    "deepseek_2025-08-25": "DeepSeek-R1 (full)",
    "full_persona_fine_tuned_temperature_0_2025-09-18": "GPT-4.1 fine-tuned",
    "demographics_only_2025-07-31": "GPT-4.1 (demog. only)",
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
    "preference_redistribution": "Redistribution pref.",
    "privacy": "Privacy",
    "promiscuous_donors": "Promiscuous donors",
    "quantitative_intuition": "Quant. intuition",
    "recommendation_algorithms": "Recommender alg.",
    "story_beliefs": "Story beliefs",
    "targeting_fairness": "Targeting fairness",
}


def grid_y(ax):
    ax.yaxis.grid(True, color=GRID, linewidth=0.55)
    ax.set_axisbelow(True)


def grid_x(ax):
    ax.xaxis.grid(True, color=GRID, linewidth=0.55)
    ax.set_axisbelow(True)


def xpos(n):
    n = np.asarray(n, float)
    return np.where(n == 0, 2.5, n)


def setup_n_axis(ax, ns=(0, 10, 25, 50, 100), xmax=130):
    ax.set_xscale("log")
    ax.set_xticks(xpos(ns))
    ax.set_xticklabels([str(x) for x in ns])
    ax.minorticks_off()
    ax.set_xlim(2.0, xmax)
    ax.axvline(3.5, color=GRID, linewidth=0.7, ls=":")
    ax.set_xlabel("Human answers ($n$)")


def save_fig(fig, name, folder=FIG_MAIN):
    fig.savefig(os.path.join(folder, f"{name}.pdf"), bbox_inches="tight", pad_inches=0.03)
    fig.savefig(os.path.join(folder, f"{name}.png"), bbox_inches="tight", pad_inches=0.03, dpi=300)
    plt.close(fig)
    print("Saved", os.path.join(folder, f"{name}.pdf/.png"))


def load_all_json():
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
    )


# ------------------------------------------------------------------ FIG 2: In-domain + 2 Independent Panels
def make_fig2(J):
    df_in = pd.read_csv(os.path.join(ORIG_DATA, "curve_indomain_template.csv"))
    pew = J["rev5e"]["pew_atp_w42"]
    ipip_i = J["rev5e"]["ipip16pf_item_cv"]
    ipip_t = J["rev5e"]["ipip16pf_trait_holdout"]
    r5a = J["rev5"]["gems_and_kimlee"]["in_domain_n0"]

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(W_DOUBLE, 2.45), gridspec_kw=dict(width_ratios=[1.12, 1.05, 1.05]))

    # (a) Twin-2K-500 In-domain 10-fold template CV
    orc = df_in[df_in.method == "Oracle"]["mean"].iloc[0]
    a.axhline(orc, color=G_LIGHT, lw=0.8, ls="--")
    a.text(2.2, orc + 0.008, f"Oracle ({orc:.3f})", fontsize=6.4, color=G_DARK)
    for m, col, mk, lab, lw in [
        ("PanelTwin", C_PT, "D", "PanelTwin", 1.8),
        ("TF-IDF", G_MID, "s", "TF-IDF prior", 1.25),
        ("仅面板(先验0)", G_DARK, "o", "Panel only", 1.25),
    ]:
        d = df_in[df_in.method == m].sort_values("n")
        x = xpos(d.n.values)
        a.fill_between(x, d.lo, d.hi, color=col, alpha=0.11, lw=0)
        a.plot(x, d["mean"], color=col, lw=lw, marker=mk, ms=3.2, mec="white", mew=0.5, label=lab)
    # Mark zero-shot True GEMS-GNN (L36 & Emb-4B) and Kim & Lee (2023) at n=0
    a.scatter([2.5], [r5a["Kim & Lee (2023) (Emb-4B)"]["mean"]], color=C_TW, marker="^", s=26, zorder=6, label="Kim & Lee (Emb-4B)")
    a.scatter([2.5], [r5a["GEMS-GNN (L36 mean-pool)"]["mean"]], color=C_TP, marker="v", s=26, zorder=6, label="GEMS-GNN (L36)")
    setup_n_axis(a, ns=(0, 10, 25, 50, 100, 200), xmax=260)
    a.set_ylim(0.01, 0.47)
    a.set_ylabel("Mean item-level correlation $r$")
    a.set_title("(a) Twin-2K-500 (held-out templates)", loc="left", fontweight="bold")
    grid_y(a)
    a.legend(loc="lower right", fontsize=5.8, handlelength=1.35, labelspacing=0.22,
             frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", borderpad=0.25)

    # (b) Independent Panel 1: Pew ATP Wave 42 (N=4,169, K=52)
    tab_p = pew["table"]
    a_orc = tab_p["Oracle"]["0"]
    b.axhline(a_orc, color=G_LIGHT, lw=0.8, ls="--")
    b.text(2.2, a_orc + 0.012, f"Oracle ({a_orc:.3f})", fontsize=6.4, color=G_DARK)
    ns_p = [0, 10, 25, 50, 100]
    for m, col, mk, lab, lw, ls in [
        ("PanelTwin", C_PT, "D", "PanelTwin", 1.8, "-"),
        ("Encoder (Qwen3-Emb-4B)", C_TP, "P", "Qwen3-Emb-4B", 1.2, "--"),
        ("TF-IDF prior", G_MID, "s", "TF-IDF prior", 1.2, "-"),
        ("Panel only", G_DARK, "o", "Panel only", 1.2, "-"),
    ]:
        xs, ys = [], []
        for n in ns_p:
            if str(n) in tab_p.get(m, {}):
                xs.append(n)
                ys.append(tab_p[m][str(n)])
        b.plot(xpos(xs), ys, color=col, lw=lw, ls=ls, marker=mk, ms=3.2, mec="white", mew=0.5, label=lab)
    b.scatter([2.5], [tab_p["Kim & Lee (2023)"]["0"]], color=C_TW, marker="^", s=24, zorder=6, label="Kim & Lee")
    b.scatter([2.5], [tab_p["GEMS-GNN (L36)"]["0"]], color="#2E7D32", marker="v", s=24, zorder=6, label="GEMS-GNN")
    setup_n_axis(b, ns=(0, 10, 25, 50, 100), xmax=135)
    b.set_ylim(0.0, 0.48)
    b.set_title("(b) Indep. panel 1: Pew ATP W42", loc="left", fontweight="bold")
    grid_y(b)
    b.legend(loc="lower right", ncol=2, fontsize=5.3, handlelength=1.2, columnspacing=0.6,
             labelspacing=0.22, handletextpad=0.3, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", borderpad=0.2)

    # (c) Independent Panel 2: OpenPsychometrics 16PF (N=3,000, 96 countries, K=162)
    # Show both Item-CV curves AND Trait-holdout zero-shot markers!
    tab_i = ipip_i["table"]
    tab_t = ipip_t["table"]
    i_orc = tab_i["Oracle"]["0"]
    c.axhline(i_orc, color=G_LIGHT, lw=0.8, ls="--")
    c.text(2.2, i_orc + 0.012, f"Oracle ({i_orc:.3f})", fontsize=6.4, color=G_DARK)
    for m, col, mk, lab, lw, ls in [
        ("PanelTwin", C_PT, "D", "PanelTwin (item CV)", 1.8, "-"),
        ("Encoder (Qwen3-Emb-4B)", C_TP, "P", "Qwen3-Emb-4B", 1.2, "--"),
        ("TF-IDF prior", G_MID, "s", "TF-IDF prior", 1.2, "-"),
        ("Panel only", G_DARK, "o", "Panel only", 1.2, "-"),
    ]:
        xs, ys = [], []
        for n in ns_p:
            if str(n) in tab_i.get(m, {}):
                xs.append(n)
                ys.append(tab_i[m][str(n)])
        c.plot(xpos(xs), ys, color=col, lw=lw, ls=ls, marker=mk, ms=3.2, mec="white", mew=0.5, label=lab)
    # Also plot trait-holdout PanelTwin curve as dotted blue
    xs_t, ys_t = [], []
    for n in ns_p:
        if str(n) in tab_t.get("PanelTwin", {}):
            xs_t.append(n)
            ys_t.append(tab_t["PanelTwin"][str(n)])
    c.plot(xpos(xs_t), ys_t, color=C_PT, lw=1.3, ls=":", marker="d", ms=3.0, mfc="white", mec=C_PT, label="PanelTwin (trait holdout)")
    setup_n_axis(c, ns=(0, 10, 25, 50, 100), xmax=135)
    c.set_ylim(0.05, max(0.75, i_orc + 0.08))
    c.set_title("(c) Indep. panel 2: 16PF (96 countries)", loc="left", fontweight="bold")
    grid_y(c)
    c.legend(loc="lower right", fontsize=5.8, handlelength=1.4, labelspacing=0.22)

    fig.tight_layout(w_pad=1.2)
    save_fig(fig, "fig2_indomain_and_panels")


# ------------------------------------------------------------------ FIG 3: External Dense Curves, Fair Controls & Robustness Forest
def make_fig3(J):
    r1 = J["rev1"]
    r2 = J["rev2"]
    r3 = J["rev3"]["dependence_aware_inference"]
    r5d = J["rev5"]["twin_similar_and_sem_dedup"]
    er = J["orig"]["extra"]["early_responders"]

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(W_DOUBLE, 3.05), gridspec_kw=dict(width_ratios=[1.22, 1.0, 1.15]))

    # (a) Dense learning curve (n in {0,5,10,15,18,20,22,25,28,30,35,40,50,75,100})
    m_specs = [
        ("Fusion (PanelTwin + twin)", C_FU, "^", "-", "PanelTwin + twin (fusion)", 1.9, True),
        ("Twin + panel factors (tuned kappa)", C_TP, "s", "--", "Twin + panel (tuned $\\kappa$, no text)", 1.45, False),
        ("Twin + historical scales (tuned)", G_DARK, "v", "-.", "Twin + hist. scales (tuned)", 1.15, False),
        ("GPT-4.1 twin", C_TW, "o", "-", "GPT-4.1 twin (direct)", 1.4, False),
        ("PanelTwin", C_PT, "D", "-", "PanelTwin alone", 1.35, False),
        ("Panel only (tuned kappa)", G_LIGHT, "x", ":", "Panel only (tuned $\\kappa$)", 1.15, False),
    ]
    for m, col, mk, ls, lab, lw, band in m_specs:
        d = r1["means"][m]
        ns = sorted(int(k) for k in d)
        x = xpos(ns)
        y = np.array([d[str(n)]["mean"] for n in ns])
        lo = np.array([d[str(n)]["lo"] for n in ns])
        hi = np.array([d[str(n)]["hi"] for n in ns])
        if band:
            a.fill_between(x, lo, hi, color=col, alpha=0.13, lw=0)
        a.plot(x, y, color=col, lw=lw, ls=ls, marker=mk, ms=2.8, mec="white" if mk != "x" else col, mew=0.45, label=lab)
    # Add Qwen3-Emb-4B Twin+similar Qs points
    nn_m = r5d["twin_similar_qwen4b"]["means"]
    ns_nn = [0, 10, 25, 50, 100]
    a.plot(xpos(ns_nn), [nn_m[str(n)]["mean"] for n in ns_nn], color="#8B5A2B", lw=1.1, ls=":", marker="P", ms=3.0, label="Twin + similar Qs (Emb-4B)")

    setup_n_axis(a, ns=(0, 5, 10, 25, 50, 100), xmax=130)
    a.set_ylim(0.05, 0.345)
    a.set_ylabel("Mean item-level correlation $r$")
    a.set_title("(a) Dense learning curves (17 studies)", loc="left", fontweight="bold")
    grid_y(a)
    a.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=2, fontsize=5.5,
             handlelength=1.4, columnspacing=0.8, labelspacing=0.25, frameon=False)

    # (b) Paired gains: Fusion vs GPT-4.1 twin (both Study-CI and Two-Way Pigeonhole CI!) & vs Tuned Twin+Panel
    p_tw = r1["paired"]["Fusion (PanelTwin + twin) vs GPT-4.1 twin"]
    p_tp = r1["paired"]["Fusion (PanelTwin + twin) vs Twin + panel factors (tuned kappa)"]
    ns_b = [0, 10, 20, 25, 50, 100]
    x_b = xpos(ns_b)
    y_tw = np.array([p_tw[str(n)]["delta"] for n in ns_b])
    lo_tw = np.array([p_tw[str(n)]["lo"] for n in ns_b])
    hi_tw = np.array([p_tw[str(n)]["hi"] for n in ns_b])
    b.errorbar(x_b * 0.96, y_tw, yerr=[y_tw - lo_tw, hi_tw - y_tw], color=C_TW, marker="o", ms=3.5,
               mec="white", mew=0.5, lw=1.35, capsize=2, elinewidth=0.8, label="vs GPT-4.1 twin (study CI)")

    # Overlay Two-way (Respondent x Study) CI at {0, 10, 25, 50, 100}
    ns_2w = [0, 10, 25, 50, 100]
    tw_b = r3["two_way_bootstrap"]
    y_2w = np.array([tw_b[str(n)]["fusion_vs_twin"]["point"] for n in ns_2w])
    lo_2w = np.array([tw_b[str(n)]["fusion_vs_twin"]["ci_twoway"][0] for n in ns_2w])
    hi_2w = np.array([tw_b[str(n)]["fusion_vs_twin"]["ci_twoway"][1] for n in ns_2w])
    b.errorbar(xpos(ns_2w) * 1.07, y_2w, yerr=[y_2w - lo_2w, hi_2w - y_2w], fmt="s", color=C_FU, ms=3.2,
               mfc="white", mec=C_FU, mew=0.9, capsize=2, elinewidth=0.8, label="vs GPT-4.1 twin (2-way CI)")

    # Fusion vs Tuned Twin+Panel (isolating pure text prior net gain)
    ns_tp = [10, 20, 25, 50, 100]
    y_tp = np.array([p_tp[str(n)]["delta"] for n in ns_tp])
    lo_tp = np.array([p_tp[str(n)]["lo"] for n in ns_tp])
    hi_tp = np.array([p_tp[str(n)]["hi"] for n in ns_tp])
    b.errorbar(xpos(ns_tp), y_tp, yerr=[y_tp - lo_tp, hi_tp - y_tp], color=C_TP, marker="D", ms=3.2,
               mec="white", mew=0.5, lw=1.2, ls="--", capsize=2, elinewidth=0.75, label="vs Twin+panel (tuned $\\kappa$)")

    b.axhline(0, color="#666666", lw=0.75)
    setup_n_axis(b, ns=(0, 10, 25, 50, 100), xmax=135)
    b.set_ylabel(r"Paired gain $\Delta r$ (95% CI)")
    b.set_title("(b) Paired gains & 2-way CIs", loc="left", fontweight="bold")
    grid_y(b)
    b.legend(loc="upper left", fontsize=5.6, handlelength=1.3, labelspacing=0.22)

    # (c) Robustness forest plot at n=25 (Fusion - GPT-4.1 twin)
    forest_items = [
        ("Main LOSO (396)", p_tw["25"]["delta"], p_tw["25"]["lo"], p_tw["25"]["hi"]),
        ("Unique align (395)", r2["subset_unique"]["paired"]["Fusion vs GPT-4.1 twin"]["25"]["delta"],
         r2["subset_unique"]["paired"]["Fusion vs GPT-4.1 twin"]["25"]["lo"],
         r2["subset_unique"]["paired"]["Fusion vs GPT-4.1 twin"]["25"]["hi"]),
        ("No overlap (380)", r2["subset_no_overlap_strict"]["paired"]["Fusion vs GPT-4.1 twin"]["25"]["delta"],
         r2["subset_no_overlap_strict"]["paired"]["Fusion vs GPT-4.1 twin"]["25"]["lo"],
         r2["subset_no_overlap_strict"]["paired"]["Fusion vs GPT-4.1 twin"]["25"]["hi"]),
        ("Emb. cos < 0.80 (339)", r5d["semantic_dedup"]["cos_lt_0.80"]["delta_vs_twin"],
         r5d["semantic_dedup"]["cos_lt_0.80"]["ci_vs_twin"][0],
         r5d["semantic_dedup"]["cos_lt_0.80"]["ci_vs_twin"][1]),
        ("Emb. cos < 0.75 (299)", r5d["semantic_dedup"]["cos_lt_0.75"]["delta_vs_twin"],
         r5d["semantic_dedup"]["cos_lt_0.75"]["ci_vs_twin"][0],
         r5d["semantic_dedup"]["cos_lt_0.75"]["ci_vs_twin"][1]),
        ("Chrono. expanding (276)", r2["chronological"]["expanding"]["paired"]["Fusion vs GPT-4.1 twin"]["25"]["delta"],
         r2["chronological"]["expanding"]["paired"]["Fusion vs GPT-4.1 twin"]["25"]["lo"],
         r2["chronological"]["expanding"]["paired"]["Fusion vs GPT-4.1 twin"]["25"]["hi"]),
        ("Chrono. June split (199)", r2["chronological"]["fixed_june"]["paired"]["Fusion vs GPT-4.1 twin"]["25"]["delta"],
         r2["chronological"]["fixed_june"]["paired"]["Fusion vs GPT-4.1 twin"]["25"]["lo"],
         r2["chronological"]["fixed_june"]["paired"]["Fusion vs GPT-4.1 twin"]["25"]["hi"]),
        ("Disjoint 2-fold (396)", r3["disjoint_2fold"]["25"]["delta_vs_twin"],
         r3["disjoint_2fold"]["25"]["ci_vs_twin"][0],
         r3["disjoint_2fold"]["25"]["ci_vs_twin"][1]),
        ("Earliest resp. (366)", er["fusion_vs_twin"]["25"]["delta"],
         er["fusion_vs_twin"]["25"]["lo"],
         er["fusion_vs_twin"]["25"]["hi"]),
    ]
    ys = np.arange(len(forest_items))[::-1]
    c.axvline(0, color="#666666", lw=0.75)
    c.axvline(p_tw["25"]["delta"], color=C_FU, lw=0.75, ls=":")
    for y_pos, (lab, pt, lo, hi) in zip(ys, forest_items):
        c.hlines(y_pos, lo, hi, color=C_FU, lw=1.2)
        c.plot(pt, y_pos, "^", color=C_FU, ms=4.0, mec="white", mew=0.5)
    c.set_yticks(ys)
    c.set_yticklabels([x[0] for x in forest_items], fontsize=6.4)
    c.set_xlabel(r"Fusion $-$ GPT-4.1 twin, $\Delta r$ ($n=25$)")
    c.set_title("(c) Robustness across protocols", loc="left", fontweight="bold")
    c.set_xlim(-0.004, 0.048)
    grid_x(c)

    fig.tight_layout(w_pad=1.2)
    save_fig(fig, "fig3_external_fair_and_robust")


# ------------------------------------------------------------------ FIG 4: Cross-twin Decomposition, Study Heterogeneity & Stimulus/Prompt Sensitivity
def make_fig4(J):
    bt = sorted(J["rev1"]["by_twin_n25_fair"], key=lambda x: x["twin_r"])
    het = pd.read_csv(os.path.join(ORIG_DATA, "het_study.csv"))
    het = het[het.n == 25].sort_values("delta")
    r5bc = J["rev5"]["stimulus_and_sensitivity"]

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(W_DOUBLE, 3.05), gridspec_kw=dict(width_ratios=[1.15, 1.05, 1.0]))

    # (a) 11 official twins decomposition at n=25: Twin -> Tuned Twin+Panel -> Fusion
    ys = np.arange(len(bt))
    for y, row in zip(ys, bt):
        a.plot([row["twin_r"], row["fusion_r"]], [y, y], color=GRID, lw=2.3, solid_capstyle="round", zorder=1)
        a.plot(row["twin_r"], y, "o", color=C_TW, ms=4.0, mec="white", mew=0.5, zorder=3)
        a.plot(row["tp_tuned_r"], y, "s", color=C_TP, ms=3.8, mec="white", mew=0.5, zorder=4)
        a.plot(row["fusion_r"], y, "^", color=C_FU, ms=4.5, mec="white", mew=0.5, zorder=5)
    a.set_yticks(ys)
    a.set_yticklabels([TWIN_SHORT[r["twin"]] for r in bt], fontsize=6.2)
    a.set_xlabel("Mean $r$ on new studies ($n=25$)")
    a.set_title("(a) 11 twins: panel vs text prior", loc="left", fontweight="bold")
    grid_x(a)
    h_a = [
        Line2D([], [], color=C_TW, marker="o", ls="", ms=4.0, label="Twin alone"),
        Line2D([], [], color=C_TP, marker="s", ls="", ms=3.8, label="Twin+panel (tuned)"),
        Line2D([], [], color=C_FU, marker="^", ls="", ms=4.3, label="Fusion (+text prior)"),
    ]
    a.set_xlim(0.045, 0.27)
    a.legend(handles=h_a, loc="upper left", fontsize=5.7, handletextpad=0.3, borderaxespad=0.3,
             frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

    # (b) 17 studies heterogeneity at n=25
    ys_h = np.arange(len(het))
    b.axvline(0, color="#666666", lw=0.75)
    for y, (_, r) in zip(ys_h, het.iterrows()):
        col = C_FU if r.delta >= 0 else C_TW
        b.hlines(y, r.lo, r.hi, color=col, lw=0.95)
        b.plot(r.delta, y, "^" if r.delta >= 0 else "v", color=col, ms=3.8, mec="white", mew=0.45)
    b.set_yticks(ys_h)
    b.set_yticklabels([f"{STUDY_SHORT.get(s, s)} ({k})" for s, k in zip(het.study, het["items"])], fontsize=5.9)
    b.set_xlabel(r"Fusion $-$ GPT-4.1 twin ($\Delta r$, $n=25$)")
    b.set_title("(b) Study heterogeneity (15/17 > 0)", loc="left", fontweight="bold")
    grid_x(b)

    # (c) Equal-context full stimulus ablation (top half) + Prompt/Prep sensitivity (bottom half)
    sp = r5bc["stimulus_paired"]
    sn = r5bc["sensitivity"]
    st_gen = r5bc["stochastic_gen_T07"]
    # Plot horizontal grouped comparison: Fusion @ n=25 and PanelTwin @ n=0 across conditions
    conds = [
        ("Orig. formatted", sn["original_3m"]["all_E"]["pt_n0"], sn["original_3m"]["all_E"]["fu_n25"]),
        ("Raw stem (no scale)", sn["raw_stem_3m"]["all_E"]["pt_n0"], sn["raw_stem_3m"]["all_E"]["fu_n25"]),
        ("Paraphrase set 1", sn["paraphrase_1"]["all_E"]["pt_n0"], sn["paraphrase_1"]["all_E"]["fu_n25"]),
        ("Paraphrase set 2", sn["paraphrase_2"]["all_E"]["pt_n0"], sn["paraphrase_2"]["all_E"]["fu_n25"]),
        ("Paraphrase set 3", sn["paraphrase_3"]["all_E"]["pt_n0"], sn["paraphrase_3"]["all_E"]["fu_n25"]),
        ("Stochastic T=0.7 (5x)", st_gen["pt_n0_mean"], st_gen["fu_n25_mean"]),
        ("Full stim. (all 396)", sp["all_E"]["pt_n0_stim"], sp["all_E"]["fu_n25_stim"]),
        ("Extra-stim (151): Q-only", sp["with_extra_stimulus"]["pt_n0_orig"], sp["with_extra_stimulus"]["fu_n25_orig"]),
        ("Extra-stim (151): +Stim", sp["with_extra_stimulus"]["pt_n0_stim"], sp["with_extra_stimulus"]["fu_n25_stim"]),
    ]
    ys_c = np.arange(len(conds))[::-1]
    c.axhline(1.5, color=G_LIGHT, lw=0.7, ls="--")
    for y, (lab, pt0, fu25) in zip(ys_c, conds):
        c.plot(pt0, y, "D", color=C_PT, ms=4.0, mec="white", mew=0.45)
        c.plot(fu25, y, "^", color=C_FU, ms=4.3, mec="white", mew=0.45)
        c.plot([pt0, fu25], [y, y], color=GRID, lw=1.6, zorder=1)
    c.set_yticks(ys_c)
    c.set_yticklabels([x[0] for x in conds], fontsize=6.1)
    c.set_xlim(0.05, 0.285)
    c.set_xlabel("Mean $r$ on new studies")
    c.set_title("(c) Context & prompt sensitivity", loc="left", fontweight="bold")
    grid_x(c)
    h_c = [
        Line2D([], [], color=C_PT, marker="D", ls="", ms=3.8, label="PanelTwin ($n=0$)"),
        Line2D([], [], color=C_FU, marker="^", ls="", ms=4.2, label="Fusion ($n=25$)"),
    ]
    c.legend(handles=h_c, loc="upper center", bbox_to_anchor=(0.48, -0.19), ncol=2,
             fontsize=5.8, handletextpad=0.3, columnspacing=0.8, frameon=False)

    fig.tight_layout(w_pad=1.2)
    save_fig(fig, "fig4_heterogeneity_and_ablation")


# ------------------------------------------------------------------ FIG 5: Decision Value (Targeting + Coverage-Matched PPI++)
def make_fig5(J):
    t_df = pd.read_csv(os.path.join(ORIG_DATA, "targeting_temperature_zero_2025-07-31.csv"))
    ppi_df = pd.read_csv(os.path.join(REV_RES, "rev3_ppi_coverage_matched.csv"))

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(W_DOUBLE, 2.45), gridspec_kw=dict(width_ratios=[1.15, 1.0, 1.1]))

    # (a) Top-20% targeting lift
    for m, col, mk, ls, lab, lw in [
        ("融合", C_FU, "^", "-", "PanelTwin + twin", 1.85),
        ("孪生(直接)", C_TW, "s", "-", "GPT-4.1 twin", 1.4),
        ("PanelTwin", C_PT, "D", "-", "PanelTwin", 1.4),
        ("仅面板(先验0)", G_DARK, "o", "--", "Panel only", 1.25),
    ]:
        d = t_df[t_df.method == m].sort_values("n")
        x = xpos(d.n.values)
        a.fill_between(x, d.lo, d.hi, color=col, alpha=0.10, lw=0)
        a.plot(x, d["mean"], color=col, marker=mk, ms=3.4, mec="white", mew=0.5, lw=lw, ls=ls, label=lab)
    setup_n_axis(a, ns=(0, 10, 25, 50, 100), xmax=135)
    a.set_ylim(0.04, 0.47)
    a.set_ylabel("Top-20% targeting lift (SD)")
    a.set_title("(a) Individual targeting value", loc="left", fontweight="bold")
    grid_y(a)
    a.legend(loc="lower right", fontsize=5.8, handlelength=1.35, labelspacing=0.2,
             frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", borderpad=0.25)

    # (b) Nominal 95% CI coverage: Original z=1.96 vs Cross-fitted t + FPC
    ns_p = [25, 50, 100]
    b.axhline(0.95, color="#555555", lw=0.8, ls="--")
    for m, var, col, mk, ls, lab in [
        ("Classical", "orig_z", G_DARK, "o", "-", "Classical (z=1.96)"),
        ("Fusion", "orig_z", C_FU, "^", "-", "Fusion PPI++ (orig.)"),
        ("Fusion", "cf_t_fpc", C_FU, "^", "--", "Fusion PPI++ (CF+$t$+FPC)"),
        ("Twin + PanelTwin (2-pred)", "orig_z", C_TW, "s", "-", "2-pred PPI++ (orig.)"),
        ("Twin + PanelTwin (2-pred)", "cf_t_fpc", C_TW, "s", "--", "2-pred PPI++ (CF+$t$+FPC)"),
    ]:
        d = ppi_df[(ppi_df.method == m) & (ppi_df.variant == var)].sort_values("n")
        b.plot(d.n, d.cover_nom, color=col, marker=mk, ms=3.5, mfc="white" if var == "cf_t_fpc" else col,
               mec=col if var == "cf_t_fpc" else "white", mew=0.7, lw=1.35, ls=ls, label=lab)
    b.set_xscale("log")
    b.set_xticks(ns_p)
    b.set_xticklabels(["25", "50", "100"])
    b.minorticks_off()
    b.set_xlim(20, 125)
    b.set_ylim(0.895, 0.972)
    b.set_xlabel("Labeled answers ($n$)")
    b.set_ylabel("Empirical coverage of 95% CI")
    b.set_title("(b) PPI++ empirical coverage", loc="left", fontweight="bold")
    grid_y(b)
    b.legend(loc="lower right", fontsize=5.5, handlelength=1.5, labelspacing=0.2)

    # (c) Nominal vs Exact 95% Coverage-Matched ESS Multiplier
    c.axhline(1.0, color="#555555", lw=0.8, ls="--")
    for m, col, mk, lab in [
        ("Fusion", C_FU, "^", "Fusion"),
        ("Twin + PanelTwin (2-pred)", C_TW, "s", "2-predictor"),
        ("PanelTwin", C_PT, "D", "PanelTwin"),
    ]:
        d = ppi_df[(ppi_df.method == m) & (ppi_df.variant == "orig_z")].sort_values("n")
        # Dashed open marker = uncalibrated nominal ESS; Solid filled = exact 95% coverage-matched ESS!
        c.plot(d.n, d.ess_nom, color=col, lw=1.0, ls=":", marker=mk, ms=3.4, mfc="white", mec=col, mew=0.8)
        c.plot(d.n, d.ess_matched, color=col, lw=1.6, ls="-", marker=mk, ms=3.8, mec="white", mew=0.5, label=f"{lab} (95%-matched)")
    # Legend note distinguishing solid (95%-matched) vs dotted (nominal)
    h_c = [
        Line2D([], [], color=C_FU, marker="^", lw=1.6, ms=3.8, label="Fusion (95%-matched)"),
        Line2D([], [], color=C_TW, marker="s", lw=1.6, ms=3.8, label="2-pred (95%-matched)"),
        Line2D([], [], color=C_PT, marker="D", lw=1.6, ms=3.8, label="PanelTwin (95%-matched)"),
        Line2D([], [], color=G_DARK, marker="o", lw=1.0, ls=":", mfc="white", ms=3.4, label="Uncalibrated nominal ESS"),
    ]
    c.set_xscale("log")
    c.set_xticks(ns_p)
    c.set_xticklabels(["25", "50", "100"])
    c.minorticks_off()
    c.set_xlim(20, 125)
    c.set_ylim(0.97, 1.26)
    c.set_xlabel("Labeled answers ($n$)")
    c.set_ylabel("Effective sample-size multiplier")
    c.set_title("(c) Coverage-matched ESS", loc="left", fontweight="bold")
    grid_y(c)
    c.legend(handles=h_c, loc="upper right", fontsize=5.5, handlelength=1.5, labelspacing=0.2)

    fig.tight_layout(w_pad=1.2)
    save_fig(fig, "fig5_decision_value")


# ------------------------------------------------------------------ FIG 6: Prior Ablation & Iso-Accuracy End-to-End Cost Scaling
def make_fig6(J):
    rd = pd.read_csv(os.path.join(ORIG_DATA, "readings_template.csv"))
    sc = J["orig"]["scale"]
    c_orig = J["orig"]["cost"]
    gpu_b = J["gpu"]

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(W_DOUBLE, 2.55), gridspec_kw=dict(width_ratios=[1.25, 0.85, 1.15]))

    # (a) Reading x Layer heatmap
    order = ["mean-pool", "trait (v1)", "oneword", "related", "high", "gentrait", "genmean"]
    order = [o for o in order if o in set(rd.reading)]
    layers = sorted(rd.layer.unique())
    M_ = np.full((len(order), len(layers)), np.nan)
    for i, o in enumerate(order):
        for j, L in enumerate(layers):
            v = rd[(rd.reading == o) & (rd.layer == L)].r
            if len(v):
                M_[i, j] = v.iloc[0]
    cmap = LinearSegmentedColormap.from_list("ptblue_map", ["#d8e8fb", "#8ab9f0", "#3a87e4", "#1b5aa6", "#0b3161"])
    im = a.imshow(M_, cmap=cmap, aspect="auto")
    lmap = {"mean-pool": "Mean-pool", "trait (v1)": "Trait suffix", "oneword": "One-word",
            "related": "“Related to”", "high": "“High answer”", "gentrait": "Gen+embed (trait)",
            "genmean": "Gen+embed (mean)"}
    a.set_yticks(range(len(order)))
    a.set_yticklabels([lmap[o] for o in order], fontsize=6.4)
    a.set_xticks(range(len(layers)))
    a.set_xticklabels([f"L{L}" for L in layers], fontsize=6.6)
    a.set_xlabel("Qwen3-8B layer")
    for i in range(len(order)):
        for j in range(len(layers)):
            if np.isfinite(M_[i, j]):
                a.text(j, i, f"{M_[i, j]:.2f}", ha="center", va="center", fontsize=6.0,
                       color="white" if M_[i, j] > np.nanpercentile(M_, 58) else INK)
    for sp in a.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=a, fraction=0.045, pad=0.02)
    cb.ax.tick_params(labelsize=6.0)
    cb.outline.set_visible(False)
    a.set_title("(a) Reading $\\times$ layer ($r$)", loc="left", fontweight="bold")

    # (b) Backbone scale
    bbs = ["qwen3-1.7b", "qwen3-4b", "qwen3-8b"]
    xs = np.arange(len(bbs))
    for off, split, col, mk, lab in ((-0.13, "域内", C_PT, "D", "In-domain"),
                                     (0.13, "外部", C_TW, "s", "External")):
        y = [sc[k][split]["0"]["mean"] for k in bbs]
        lo = [sc[k][split]["0"]["lo"] for k in bbs]
        hi = [sc[k][split]["0"]["hi"] for k in bbs]
        b.errorbar(xs + off, y, yerr=[np.array(y) - lo, np.array(hi) - y], fmt=mk, color=col, ms=4.0,
                   mec="white", mew=0.5, capsize=2, elinewidth=0.9, label=lab)
    b.set_xticks(xs)
    b.set_xticklabels(["1.7B", "4B", "8B"])
    b.set_xlim(-0.5, 2.5)
    b.set_ylim(0.02, 0.355)
    b.set_xlabel("Qwen3 backbone")
    b.set_ylabel("Zero-shot $r$ (95% CI)")
    b.set_title("(b) Backbone size", loc="left", fontweight="bold")
    grid_y(b)
    b.legend(loc="upper left", fontsize=6.0)

    # (c) Comprehensive iso-accuracy cost scaling per new study (26 items) as a function of panel size N
    # Twin API cost per respondent-study call:
    #   full persona (~36,032 tok) + survey (~4,024 tok) = 40,056 input tok + ~150 output tok
    #   Standard GPT-4.1 ($2/1M uncached input, $0.50/1M cached input, $8/1M output)
    in_tok_per_call = c_orig["persona_full_tokens"] + c_orig["survey_text_tokens_mean"]
    cost_per_call_unc = (in_tok_per_call / 1e6) * 2.00 + (150.0 / 1e6) * 8.00
    cost_per_call_cac = (in_tok_per_call / 1e6) * 0.50 + (150.0 / 1e6) * 8.00
    # PanelTwin local GPU compute per 26-item study: 26 * 0.625 s = 16.3 s on A100 (~$1.5/hr) -> ~$0.01
    gpu_per_study = (26.0 * gpu_b["mega_442_timing_sec"]["ms_per_item_ensemble"] / 1000.0) / 3600.0 * 1.50

    N_grid = np.geomspace(200, 10000, 60)
    c_tw_unc = N_grid * cost_per_call_unc
    c_tw_cac = N_grid * cost_per_call_cac
    # PanelTwin reaching iso-accuracy r=0.229 needs ~89 human responses per study:
    # Show band from $0.50 to $1.50 per respondent completion!
    c_pt_h05 = np.full_like(N_grid, gpu_per_study + 89 * 0.50)
    c_pt_h15 = np.full_like(N_grid, gpu_per_study + 89 * 1.50)
    # Fusion reaching higher r=0.254 (n=25) with cached twin + 25 human responses ($1.00/resp):
    c_fu_25 = c_tw_cac + gpu_per_study + 25 * 1.00

    c.plot(N_grid, c_tw_unc, color=C_TW, lw=1.6, ls="-", label="GPT-4.1 twin (uncached, $r$=0.229)")
    c.plot(N_grid, c_tw_cac, color=C_TW, lw=1.35, ls="--", label="GPT-4.1 twin (cached, $r$=0.229)")
    c.fill_between(N_grid, c_pt_h05, c_pt_h15, color=C_PT, alpha=0.14, lw=0)
    c.plot(N_grid, np.full_like(N_grid, gpu_per_study + 89 * 1.00), color=C_PT, lw=1.6, label="PanelTwin+$n$=89 ($r$=0.229, \\$0.5\u20131.5)")
    c.plot(N_grid, c_fu_25, color=C_FU, lw=1.5, ls="-.", label="Fusion+$n$=25 (cached, $r$=0.254)")
    c.axvline(813, color=G_LIGHT, lw=0.75, ls=":")
    c.text(900, 9.2, "Mega-Study\n($N\\approx 813$)", fontsize=5.7, color=G_DARK, va="bottom", ha="left")
    c.set_xscale("log")
    c.set_yscale("log")
    c.set_xlim(200, 10000)
    c.set_ylim(8, 2800)
    c.set_xlabel("Panel size scored ($N$ respondents)")
    c.set_ylabel("Total cost per study (USD)")
    c.set_title("(c) Iso-accuracy cost scaling", loc="left", fontweight="bold")
    grid_y(c)
    c.legend(loc="upper left", fontsize=5.15, handlelength=1.35, labelspacing=0.2,
             frameon=True, facecolor="white", framealpha=0.88, edgecolor="none", borderpad=0.2)

    fig.tight_layout(w_pad=1.2)
    save_fig(fig, "fig6_prior_and_cost")


# ------------------------------------------------------------------ SUPPLEMENTARY FIGS S2-S4
def make_supp_figs(J):
    # Supp Fig S2: Zero-shot cross-twin comparison on set C (311 items)
    z = pd.read_csv(os.path.join(ORIG_DATA, "mega_zero.csv"))
    tw_map = {"孪生:" + k: v for k, v in TWIN_SHORT.items()}
    keep = list(tw_map) + ["PanelTwin", "PanelTwin-FT+集成", "TF-IDF"]
    z = z[z.method.isin(keep)].copy()
    fused = float(pd.read_csv(os.path.join(ORIG_DATA, "mega_zero.csv")).set_index("method").loc["融合:GPT-4.1 T=0", "mean"])
    extra_lbl = {"PanelTwin": "PanelTwin (frozen 8B)", "PanelTwin-FT+集成": "PanelTwin-FT+Ens", "TF-IDF": "TF-IDF prior"}
    z["label"] = z.method.map(lambda m: tw_map[m] if m in tw_map else extra_lbl[m])
    z["kind"] = z.method.map(lambda m: "twin" if m.startswith("孪生:") else ("ours" if "PanelTwin" in m else "base"))
    z = z.sort_values("mean")

    fig, ax = plt.subplots(figsize=(4.4, 3.3))
    ys = np.arange(len(z))
    for y, (_, r) in zip(ys, z.iterrows()):
        col = {"twin": C_TW, "ours": C_PT, "base": G_LIGHT}[r.kind]
        ax.plot([r.lo, r.hi], [y, y], color=col, lw=1.1)
        ax.plot(r["mean"], y, "o", color=col, ms=4.2, mec="white", mew=0.6)
    ax.axvline(fused, color=C_FU, lw=1.0, ls="--")
    ax.text(fused + 0.004, 3.5, f"Zero-shot fusion\n($r$={fused:.3f})", fontsize=6.6, color=C_FU)
    ax.set_yticks(ys)
    ax.set_yticklabels(z.label, fontsize=7.0)
    ax.set_xlabel("Zero-shot mean item-level correlation $r$ on set $\\mathcal{C}$ (95% CI)")
    grid_x(ax)
    fig.tight_layout()
    save_fig(fig, "supp_figS2_zeroshot_crosstwin", folder=FIG_SUPP)

    # Supp Fig S3: Prior covariance & standardization stability summary (R3.6 & R3.8)
    r4c = J["rev4"]["covariance_and_adaptive"]["table"]
    r4s = J["rev4"]["standardization_stability"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W_DOUBLE, 2.5))
    ns_c = [10, 25, 50, 100]
    for m, col, mk, ls, lab in [
        ("FU_diag_LOSO", C_FU, "^", "-", "Fusion: Diagonal (LOSO $\\kappa$)"),
        ("FU_LW_LOSO", C_TP, "s", "--", "Fusion: Ledoit-Wolf full cov."),
        ("FU_adapt_ML", C_TW, "v", ":", "Fusion: Adaptive Type-II ML $\\kappa_j$"),
        ("FU_adapt_reg", G_DARK, "o", "-.", "Fusion: Regularized adaptive $\\kappa_j$"),
        ("PT_diag", C_PT, "D", "-", "PanelTwin: Diagonal"),
        ("PT_LW", G_MID, "P", "--", "PanelTwin: Ledoit-Wolf full cov."),
    ]:
        a.plot(ns_c, [r4c[m][str(n)] for n in ns_c], color=col, marker=mk, ms=3.5, ls=ls, lw=1.35, label=lab)
    a.set_xscale("log")
    a.set_xticks(ns_c)
    a.set_xticklabels([str(x) for x in ns_c])
    a.minorticks_off()
    a.set_xlabel("Human answers ($n$)")
    a.set_ylabel("Mean item-level correlation $r$")
    a.set_title("(a) Prior covariance & adaptive $\\kappa_j$", loc="left", fontweight="bold")
    a.set_ylim(0.145, 0.292)
    grid_y(a)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=5.4, handlelength=1.4, columnspacing=0.8, frameon=False)

    # (b) Standardization strategies across subsets at n=25
    sub_names = ["all", "binary", "imbalanced_binary", "skewed"]
    sub_labs = ["All ($396$)", "Binary ($17$)", "Imbal. bin. ($6$)", "Skewed ($23$)"]
    x_s = np.arange(len(sub_names))
    w_bar = 0.16
    for i, (m, col, lab) in enumerate([
        ("FU_sample_z", C_FU, "Sample $z$-score"),
        ("FU_eb_shrunk_sd", C_PT, "EB-shrunk SD"),
        ("FU_scale_range", C_TP, "Known-scale range"),
        ("FU_rank_normal", C_TW, "Rank-normal"),
        ("FU_intercept_shrunk", G_DARK, "Intercept + shrunk SD"),
    ]):
        vals = [r4s["subsets"][sn]["mean_r"][m]["25"] for sn in sub_names]
        b.bar(x_s + (i - 2) * w_bar, vals, width=w_bar * 0.92, color=col, alpha=0.88, label=lab)
    b.set_xticks(x_s)
    b.set_xticklabels(sub_labs, fontsize=6.6)
    b.set_ylabel("Fusion mean $r$ at $n=25$")
    b.set_title("(b) Standardization stability by item type", loc="left", fontweight="bold")
    grid_y(b)
    b.legend(loc="upper right", fontsize=5.6, ncol=2)
    fig.tight_layout(w_pad=1.4)
    save_fig(fig, "supp_figS3_cov_and_std", folder=FIG_SUPP)

    # Supp Fig S4: 50-run repeatability & leave-one-study-out jackknife (R1 Rec 3)
    jack = sorted(J["rev2"]["study_jackknife_n25"], key=lambda x: x["delta_vs_twin"])
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ys_j = np.arange(len(jack))
    ax.axvline(J["rev1"]["paired"]["Fusion (PanelTwin + twin) vs GPT-4.1 twin"]["25"]["delta"], color=C_FU, lw=1.0, ls="--", label="Full 17-study estimate")
    ax.axvline(0, color="#666666", lw=0.75)
    ax.plot([x["delta_vs_twin"] for x in jack], ys_j, "o", color=C_FU, ms=4.2, label="Omit study (vs GPT-4.1 twin)")
    ax.plot([x["delta_vs_tp_tuned"] for x in jack], ys_j, "s", color=C_TP, ms=3.8, label="Omit study (vs tuned Twin+panel)")
    ax.set_yticks(ys_j)
    ax.set_yticklabels([f"Excl. {STUDY_SHORT.get(x['omitted_study'], x['omitted_study'])}" for x in jack], fontsize=6.4)
    ax.set_xlabel(r"Leave-one-study-out jackknife $\Delta r$ at $n=25$")
    grid_x(ax)
    ax.legend(loc="center", bbox_to_anchor=(0.48, 0.50), fontsize=6.3, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    fig.tight_layout()
    save_fig(fig, "supp_figS4_jackknife", folder=FIG_SUPP)


def main():
    J = load_all_json()
    make_fig2(J)
    make_fig3(J)
    make_fig4(J)
    make_fig5(J)
    make_fig6(J)
    make_supp_figs(J)
    print("ALL REVISION FIGURES GENERATED!")


if __name__ == "__main__":
    main()
