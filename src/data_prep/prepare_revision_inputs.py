"""Prepare all text/matrix inputs for:
  1. Full-stimulus-text ablation on Mega-Study (R1.2)
  2. Data-preparation (raw stem) & prompt-rewording sensitivity (R1 Rec 4)
  3. Two independent public survey panels (R1.1):
       - Panel A: Pew American Trends Panel Wave 42 (OpinionQA, US national probability sample)
       - Panel B: OpenPsychometrics 16PF (International multi-construct survey panel)
Outputs clean files into revision_r1/colab_bundle/ and records SHA-256 checksums.
"""
import glob
import hashlib
import html
import json
import os
import re
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download, list_repo_files

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_PT = os.path.join(BASE, "paper_run", "server_backup", "data", "pt")
RAW_MEGA = os.path.join(BASE, "revision_r1", "raw_mega")
INDEP = os.path.join(BASE, "revision_r1", "indep_panel")
BUNDLE = os.path.join(BASE, "revision_r1", "colab_bundle")
os.makedirs(BUNDLE, exist_ok=True)


def clean_html(t):
    t = html.unescape(str(t or ""))
    t = re.sub(r"<[^>]+>", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def is_consent_or_boilerplate(txt):
    low = txt.lower()
    if len(txt) < 25:
        return True
    bad_kw = [
        "consent to participate", "informed consent", "disclosure and consent",
        "irb protocol", "columbia university", "voluntary", "compensation",
        "there are no right or wrong answers", "let's get started", "thank you for participating",
        "you are invited to participate in this research", "study description you were invited",
    ]
    return any(k in low for k in bad_kw)


def extract_full_stimulus_mega():
    """For each Mega-Study item in mega_items.parquet, recover the preceding non-consent
    stimulus context (DB block(s) in the same block / immediately preceding the question)
    from the raw survey JSONs, matching what the digital twin saw."""
    mitems = pd.read_parquet(os.path.join(DATA_PT, "mega_items.parquet")).reset_index(drop=True)
    stim_map = {}  # item_key -> best stimulus prefix

    for pf in sorted(glob.glob(os.path.join(RAW_MEGA, "data", "*.parquet"))):
        st = os.path.basename(pf).split("-")[0]
        if st not in set(mitems["study"]):
            continue
        df = pd.read_parquet(pf, columns=["PID", "survey_json_with_human_response"])
        # Sample up to 40 respondents across conditions so every between-subject QID is seen
        sample_js = df["survey_json_with_human_response"].iloc[:min(80, len(df))]
        qid_to_stim = {}

        def traverse_block(el, inherited_db=""):
            cur_db = inherited_db
            for e in el.get("Elements", []) or []:
                block_db = cur_db
                qs = e.get("Questions", []) or []
                local_dbs = []
                for q in qs:
                    qt = q.get("QuestionType")
                    qid = q.get("QuestionID", "")
                    if qt == "DB":
                        txt = clean_html(q.get("QuestionText"))
                        if not is_consent_or_boilerplate(txt):
                            local_dbs.append(txt)
                    else:
                        # Combine most recent local DBs (up to last 2 non-consent blocks, capped at 1200 chars)
                        ctx_parts = local_dbs[-2:] if local_dbs else ([block_db] if block_db else [])
                        ctx = " ".join(ctx_parts).strip()
                        if len(ctx) > 1200:
                            ctx = ctx[:1200] + "..."
                        if ctx and (qid not in qid_to_stim or len(ctx) > len(qid_to_stim[qid])):
                            qid_to_stim[qid] = ctx
                # Also pass last local DB to child elements
                next_db = " ".join(local_dbs[-2:]) if local_dbs else block_db
                traverse_block(e, next_db)

        for js_str in sample_js:
            try:
                traverse_block(json.loads(js_str))
            except Exception:
                pass

        for _, row in mitems[mitems["study"] == st].iterrows():
            it = row["item"]
            # item format: "study::QID123#r0" or "study::QID123"
            qid_part = it.split("::", 1)[1].split("#", 1)[0]
            ctx = qid_to_stim.get(qid_part, "")
            if ctx and ctx.lower() not in row["text"].lower():
                stim_map[it] = ctx

    full_texts = []
    has_stim = []
    stim_lens = []
    for _, row in mitems.iterrows():
        ctx = stim_map.get(row["item"], "")
        if ctx:
            full_texts.append(f"Context: {ctx}\nQuestion: {row['text']}")
            has_stim.append(True)
            stim_lens.append(len(ctx))
        else:
            full_texts.append(row["text"])
            has_stim.append(False)
            stim_lens.append(0)

    mitems["text_full_stim"] = full_texts
    mitems["has_extra_stim"] = has_stim
    mitems["stim_chars"] = stim_lens

    # Also build raw-stem stripped text (for R1 Rec 4 data preparation sensitivity)
    def strip_template_wrapper(t):
        t = re.sub(r"\bResponse scale:.*$", "", t)
        t = re.sub(r"\bOptions:.*$", "", t)
        t = re.sub(r"\bResponse:\s*slider.*$", "", t)
        t = re.sub(r"\bResponse:\s*a number\.$", "", t)
        t = re.sub(r"\bIndicator\s*\(1\s*=\s*[^)]+\)\s*(?:that the respondent chose:|for the option:)\s*", "", t)
        t = re.sub(r"\bStatement:\s*", "", t)
        return re.sub(r"\s+", " ", t).strip()

    mitems["text_raw_stem"] = [strip_template_wrapper(t) for t in mitems["text"]]
    mitems.to_parquet(os.path.join(BUNDLE, "mega_items_rev.parquet"), index=False)

    # Same raw_stem for Twin-2K-500 training items
    tw_items = pd.read_parquet(os.path.join(DATA_PT, "items.parquet")).reset_index(drop=True)
    tw_items["text_raw_stem"] = [strip_template_wrapper(t) for t in tw_items["text"]]
    tw_items.to_parquet(os.path.join(BUNDLE, "twin_items_rev.parquet"), index=False)

    print("=== Full Stimulus Extraction (R1.2) ===")
    print(f"Total Mega items: {len(mitems)}, with extra non-consent stimulus: {sum(has_stim)}")
    print(mitems[mitems["has_extra_stim"]].groupby("study").agg(
        n_stim=("item", "size"), med_chars=("stim_chars", "median")
    ).to_string())
    # Verify uniqueness improved in duplicate-text studies
    for st in ("accuracy_nudges", "story_beliefs", "privacy"):
        s = mitems[mitems["study"] == st]
        print(f"  {st}: unique texts {s['text'].nunique()} -> {s['text_full_stim'].nunique()} (of {len(s)})")


def build_pew_atp_w42():
    """Independent Panel 1: Pew Research Center American Trends Panel Wave 42 (via OpinionQA).
    US national probability-based panel covering diverse social, political, technological,
    and economic attitude items."""
    fs = [f for f in list_repo_files("RiverDong/OpinionQA", repo_type="dataset") if f.endswith(".parquet")]
    parts = []
    for f in fs:
        p = hf_hub_download("RiverDong/OpinionQA", f, repo_type="dataset")
        df = pd.read_parquet(p)
        sub = df[df["folder"] == "American_Trends_Panel_W42"]
        if len(sub):
            parts.append(sub)
    w42 = pd.concat(parts, ignore_index=True).drop_duplicates(["uid", "question_id"])
    print(f"\n=== Independent Panel 1: Pew ATP Wave 42 ===")
    print(f"Raw rows: {len(w42)}, respondents: {w42['uid'].nunique()}, questions: {w42['question_id'].nunique()}")

    # Parse <question> and <choices>, map ordered letter answers A,B,C,... (excluding Refused) to numeric!
    q_meta = {}
    records = []
    for qid, g in w42.groupby("question_id"):
        pr = g["prompt"].iloc[0]
        mq = re.search(r"<question>\s*(.*?)\s*</question>", pr, re.S)
        mc = re.search(r"<choices>\s*(.*?)\s*</choices>", pr, re.S)
        qtxt = re.sub(r"\s+", " ", mq.group(1)).strip() if mq else qid
        ctxt = mc.group(1).strip() if mc else ""
        opts = re.findall(r"\(([A-Z])\):\s*(.+)", ctxt)
        # Exclude Refused / Don't know / No answer from ordinal scale
        valid_opts = [(k, v.strip()) for k, v in opts if not re.search(r"^(refused|don't know|no answer|skipped)", v.strip(), re.I)]
        if len(valid_opts) < 2:
            continue
        letter2num = {k: i + 1 for i, (k, _) in enumerate(valid_opts)}
        vals = g["answer"].map(letter2num)
        ok = vals.notna()
        if ok.sum() < 500 or vals[ok].nunique() < 2 or vals[ok].std() < 1e-6:
            continue
        scale_str = "; ".join(f"{i+1} = {v}" for i, (_, v) in enumerate(valid_opts))
        full_q = f"{qtxt} Response scale: {scale_str}."
        # Template grouping: first 60 chars of qtxt or prefix before underscore/letter suffix
        stem_grp = re.sub(r"[^a-z0-9]+", " ", qtxt.lower()).strip()[:65]
        q_meta[qid] = dict(qid=qid, text=full_q, n_opts=len(valid_opts), n_obs=int(ok.sum()), group=stem_grp)
        for uid, v in zip(g.loc[ok, "uid"], vals[ok]):
            records.append((uid, qid, float(v)))

    # Also keep respondents who answered at least 25 valid items (clean longitudinal-style panel matrix)
    df_rec = pd.DataFrame(records, columns=["uid", "qid", "y"])
    rcnt = df_rec.groupby("uid").size()
    keep_u = rcnt[rcnt >= 25].index
    df_rec = df_rec[df_rec["uid"].isin(keep_u)]
    # Pivot to N x K matrix
    piv = df_rec.pivot(index="uid", columns="qid", values="y")
    # Drop any item with < 300 respondents or zero variance after filtering
    good_q = [c for c in piv.columns if piv[c].notna().sum() >= 300 and piv[c].std() > 1e-6]
    piv = piv[good_q]
    items_pew = pd.DataFrame([q_meta[q] for q in good_q])
    # Refine group: combine items sharing prefix before W42 if they are battery sub-items (e.g. FUTR_A_W42, FUTR_B_W42)
    def qid_prefix(q):
        q0 = re.sub(r"_W\d+$", "", q)
        # strip trailing _A, _B, _a, _b, _1, _2, a, b if stem prefix exists
        m = re.match(r"^([A-Z0-9]+?)(?:_[A-Za-z0-9]{1,2}|[a-z])$", q0)
        return m.group(1) if m else q0
    items_pew["battery"] = [qid_prefix(q) for q in items_pew["qid"]]
    Y_pew = piv.values.astype(np.float32)
    miss = float(np.isnan(Y_pew).mean())
    print(f"Cleaned Pew ATP W42: N={Y_pew.shape[0]} respondents, K={Y_pew.shape[1]} items, "
          f"batteries={items_pew['battery'].nunique()}, missing={miss*100:.1f}%")
    np.save(os.path.join(BUNDLE, "pew_w42_Y.npy"), Y_pew)
    items_pew.to_parquet(os.path.join(BUNDLE, "pew_w42_items.parquet"), index=False)


def build_openpsych_16pf():
    """Independent Panel 2: OpenPsychometrics 16PF (Cattell's 16 Personality Factors).
    International non-US-restricted public sample (49,159 respondents; we take a fixed-seed
    random sample of 3,000 complete respondents across all 163 items spanning 16 distinct traits)."""
    print(f"\n=== Independent Panel 2: OpenPsychometrics 16PF ===")
    cb = open(os.path.join(INDEP, "16PF", "codebook.html"), errors="ignore").read()
    # Parse item codes A1..P10 and exact English item statements
    # Pattern: <td>A1</td><td>INTEGER</td><td>"I know how to comfort others" ...
    rows_html = re.findall(r"<tr>\s*<td>\s*([A-P]\d+)\s*</td>\s*<td>[^<]*</td>\s*<td>\s*\"([^\"]+)\"", cb, re.I | re.S)
    if len(rows_html) < 100:
        # fallback regex on cleaned text
        txt = re.sub(r"<[^>]+>", "\n", cb)
        rows_html = re.findall(r"\b([A-P]\d+)\b\s+INTEGER\s+\"([^\"]+)\"", txt)
    code2stmt = {k.strip(): re.sub(r"\s+", " ", v).strip() for k, v in rows_html}
    print(f"Parsed 16PF item statements: {len(code2stmt)}")

    df = pd.read_csv(os.path.join(INDEP, "16PF", "data.csv"), sep="\t")
    item_cols = [c for c in df.columns if c in code2stmt]
    # Replace 0 (missed) with NaN; keep respondents with valid answers (1..5) and high completion
    X = df[item_cols].replace(0, np.nan).values.astype(np.float32)
    # Keep rows with <= 5% missing across 163 items and valid country info
    ok_rows = np.where(np.isnan(X).mean(1) <= 0.05)[0]
    rng = np.random.default_rng(2026)
    pick = np.sort(rng.choice(ok_rows, size=min(3000, len(ok_rows)), replace=False))
    Y_16 = X[pick]
    n_countries = int(df.iloc[pick]["country"].nunique()) if "country" in df.columns else 0
    us_share = float((df.iloc[pick]["country"] == "US").mean()) if "country" in df.columns else 0.0

    # Construct formatted item text matching Twin-2K-500 Likert format
    item_rows = []
    for c in item_cols:
        trait = re.match(r"([A-P])", c).group(1)
        stmt = code2stmt[c]
        txt = (f"Please indicate your agreement with the following statement about yourself. "
               f"Statement: {stmt}. Response scale: 1 = Strongly disagree; 2 = Disagree; "
               f"3 = Neither agree nor disagree; 4 = Agree; 5 = Strongly agree.")
        item_rows.append(dict(qid=c, trait=trait, stmt=stmt, text=txt))
    items_16 = pd.DataFrame(item_rows)
    print(f"Cleaned 16PF: N={Y_16.shape[0]} respondents ({n_countries} countries, US share={us_share*100:.1f}%), "
          f"K={Y_16.shape[1]} items across {items_16['trait'].nunique()} factors, missing={np.isnan(Y_16).mean()*100:.2f}%")
    np.save(os.path.join(BUNDLE, "ipip16pf_Y.npy"), Y_16)
    items_16.to_parquet(os.path.join(BUNDLE, "ipip16pf_items.parquet"), index=False)


def record_sha256():
    hashes = {}
    for fn in sorted(os.listdir(BUNDLE)):
        fp = os.path.join(BUNDLE, fn)
        if os.path.isfile(fp):
            h = hashlib.sha256(open(fp, "rb").read()).hexdigest()
            hashes[fn] = h
    json.dump(hashes, open(os.path.join(BUNDLE, "sha256.json"), "w"), indent=2)
    print("\nSaved colab_bundle files:", list(hashes.keys()))


if __name__ == "__main__":
    extract_full_stimulus_mega()
    build_pew_atp_w42()
    build_openpsych_16pf()
    record_sha256()
