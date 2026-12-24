# PanelTwin: Anchoring Large Language Model Priors in Panel Data to Predict Individual Answers to New Survey Questions

Official analysis and reproduction code accompanying the manuscript *"PanelTwin: Anchoring large language model priors in panel data to predict individual answers to new survey questions"* (*Scientific Reports*, Revision 1).

## Overview

**PanelTwin** estimates individual-level responses to newly written survey questions for known panelists before (zero-shot) and while ($n$-shot) human responses arrive:

1. **Panel factor model**: Iterative rank-$d$ SVD imputation of the standardized historical response matrix $\mathbf{Y} \in \mathbb{R}^{N \times K}$ yields respondent factors $\mathbf{z}_i \in \mathbb{R}^d$ and past-item loadings $\mathbf{b}_k \in \mathbb{R}^d$.
2. **Frozen LLM question reading & text-to-loading map**: A frozen open-weight LLM (`Qwen/Qwen3-8B`) reads each new question text appended with respondent-centric elicitation suffixes; PCA-reduced hidden states are mapped via template-grouped cross-validated ridge regression to prior loadings $\mathbf{b}_j^0$.
3. **Empirical-Bayes posterior update & digital-twin fusion**: Optional human responses ($n \ge 0$) update item loadings in closed form via empirical Bayes, and optionally fuse with persona-prompted LLM digital twin predictions calibrated leave-one-study-out or chronologically.
4. **Downstream decision value**: Evaluates top-20% respondent targeting lift and coverage-calibrated prediction-powered inference (PPI++) for population means.

## Repository Structure

```text
PanelTwin/
├── README.md
├── LICENSE
├── requirements.txt
├── src/
│   ├── data_prep/
│   │   ├── build_items.py                  # Parse Twin-2K-500 waves 1-3 into standardized items
│   │   ├── build_mega.py                   # Parse Twin-2K-500 Mega-Study follow-up items
│   │   ├── load_official.py                # Align official Mega-Study digital twin predictions
│   │   └── prepare_revision_inputs.py      # Full-stimulus context & independent panels (Pew ATP W42, 16PF)
│   ├── embeddings/
│   │   ├── extract_qwen8b_and_emb4b.py     # GPU extraction (Qwen3-8B readings + Qwen3-Embedding-4B + timing)
│   │   └── lora_loadings.py                # Optional LoRA fine-tuning extension
│   ├── core/
│   │   ├── common.py                       # Iterative SVD imputation, ridge map, EB posterior, bootstrap
│   │   ├── exp_indomain.py                 # Track 1: 10-fold template/QID/block grouped CV on Twin-2K-500
│   │   ├── exp_mega.py                     # Track 2: External zero-shot & few-shot evaluation on Mega-Study
│   │   ├── exp_fusion.py                   # Leave-one-study-out fusion across all 11 official twins
│   │   └── exp_decision.py                 # Top-20% targeting lift & PPI++ population-mean estimation
│   └── revision_analyses/
│       ├── exp_fair_baselines.py           # Fair LOSO-tuned baselines, equal human-answer controls & dense n grid
│       ├── exp_subsets_and_chrono.py       # Unique alignment, semantic dedup, chronological validation, 50-run & jackknife
│       ├── exp_stats_and_ppi.py            # Two-way respondent x study bootstrap, disjoint 2-fold & coverage-matched PPI++
│       ├── exp_cov_and_std.py              # Alternative prior covariances, adaptive Type-II ML kappa & standardization stability
│       ├── exp_gems_kimlee_ablation.py     # Residual bipartite GNN (GEMS), Kim & Lee (2023), full stimulus & paraphrases
│       ├── exp_independent_panels.py       # Independent-panel validation on Pew ATP Wave 42 & OpenPsychometrics 16PF
│       └── exp_cost_benchmark.py           # CPU/GPU wall-clock timing, peak memory & iso-accuracy cost analysis
├── figures_and_tables/
│   ├── make_revision_figures.py            # Reproduces main Figs. 2-6 and Supplementary Figs. S2-S4
│   └── make_revision_tables.py             # Reproduces main Tables 1-2 and Supplementary Tables S1-S10
└── results_summary/                        # Aggregated item/study-level JSON & CSV summaries for figure/table reproduction
```

## Public Data Sources

All analyses rely exclusively on publicly available, de-identified datasets:
- **Twin-2K-500 panel**: Hugging Face `LLM-Digital-Twin/Twin-2K-500` (CC BY 4.0)
- **Twin-2K-500 Mega-Study & official twin predictions**: Hugging Face `LLM-Digital-Twin/Twin-2K-500-Mega-Study` (Apache-2.0)
- **Pew American Trends Panel Wave 42 (OpinionQA)**: Hugging Face `RiverDong/OpinionQA` (derived from `tatsu-lab/opinions_qa`)
- **OpenPsychometrics 16PF**: `http://openpsychometrics.org/_rawdata/16PF.zip` (public domain IPIP items)

## Installation & Reproduction

```bash
pip install -r requirements.txt
```

1. **Feature extraction (GPU recommended, e.g. NVIDIA A100/L4/RTX 4090, ~17.6 GB VRAM in bf16)**:
   Run `python src/embeddings/extract_qwen8b_and_emb4b.py` to download public item catalogs, extract all `Qwen/Qwen3-8B` and `Qwen/Qwen3-Embedding-4B` item representations, and record hardware timing/memory benchmarks.
2. **Core & revision experiments (CPU, ~16 cores / 16 GB RAM)**:
   Run scripts in `src/core/` followed by `src/revision_analyses/` to reproduce every evaluation track, controlled baseline, robustness check, and independent-panel benchmark.
3. **Figures & tables**:
   Run `python figures_and_tables/make_revision_figures.py` and `python figures_and_tables/make_revision_tables.py`.

## License

Released under the MIT License (see `LICENSE`).
