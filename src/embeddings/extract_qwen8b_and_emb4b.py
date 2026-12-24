"""Self-contained Colab Pro+ GPU script (zero local uploads required).
Downloads ONLY official public datasets directly on Colab:
  1. LLM-Digital-Twin/Twin-2K-500 (question_catalog.json + wave1_3_response.csv)
  2. LLM-Digital-Twin/Twin-2K-500-Mega-Study (data/*.parquet)
  3. RiverDong/OpinionQA (Pew ATP Wave 42)
  4. openpsychometrics.org/_rawdata/16PF.zip (International 16PF)
Reproduces exact item texts (saving exact item IDs for key-matched alignment locally),
extracts all Qwen3-8B & Qwen3-Embedding-4B representations + timing/VRAM benchmarks,
and zips ./colab_outputs/ into ./colab_outputs.zip.
"""
import gc
import glob
import html
import json
import os
import re
import time
import urllib.request
import zipfile
import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download, list_repo_files
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

OUT = "./colab_outputs"
RAW = "./colab_raw"
os.makedirs(OUT, exist_ok=True)
os.makedirs(RAW, exist_ok=True)

MODEL_8B = "Qwen/Qwen3-8B"
MODEL_EMB = "Qwen/Qwen3-Embedding-4B"

SUFFIX_ORIG = {
    "high": "\nA person who gives a HIGH answer to this survey item is likely to be someone who is",
    "related": "\nAnswers to this survey item are most strongly related to the respondent's",
    "trait": "\nThe psychological trait or ability that this survey item measures is:",
}
SUFFIX_PARAPHRASE = {
    "p1_high": "\nRespondents who strongly endorse or score high on this question tend to be individuals characterized by",
    "p2_high": "\nSomeone selecting the upper end of this survey item would most likely be described as",
    "p3_high": "\nGiving a high rating on this questionnaire item typically indicates a respondent who is",
    "p1_related": "\nIndividual variation in responses to this question is primarily driven by the participant's",
    "p2_related": "\nHow a panelist responds to this survey item depends most heavily on their",
    "p3_related": "\nResponses to this item reflect above all the survey taker's",
}
GEN_Q = (
    "Here is a survey item.\n\n{item}\n\nIn at most two sentences: what psychological "
    "construct, preference, or ability does this item measure, and how do people who "
    "give a high (or selected) answer differ from people who give a low (or "
    "unselected) answer?"
)
EMB_INSTRUCT = (
    "Instruct: Given a survey item, represent the psychological construct, preference, or ability it measures\n"
    "Query: "
)


def clean_ws(t):
    return re.sub(r"\s+", " ", str(t or "")).strip()


def clean_html(t):
    t = html.unescape(str(t or ""))
    t = re.sub(r"<[^>]+>", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def strip_wrapper(t):
    t = re.sub(r"\bResponse scale:.*$", "", t)
    t = re.sub(r"\bOptions:.*$", "", t)
    t = re.sub(r"\bResponse:\s*slider.*$", "", t)
    t = re.sub(r"\bResponse:\s*a number\.$", "", t)
    t = re.sub(r"\bIndicator\s*\(1\s*=\s*[^)]+\)\s*(?:that the respondent chose:|for the option:)\s*", "", t)
    t = re.sub(r"\bStatement:\s*", "", t)
    return re.sub(r"\s+", " ", t).strip()


def build_twin_items():
    print("[1/4] Fetching Twin-2K-500 catalog & wave1-3...", flush=True)
    p_cat = hf_hub_download("LLM-Digital-Twin/Twin-2K-500", "question_catalog_and_human_response_csv/question_catalog.json", repo_type="dataset")
    p_w = hf_hub_download("LLM-Digital-Twin/Twin-2K-500", "question_catalog_and_human_response_csv/wave1_3_response.csv", repo_type="dataset")
    cat = json.load(open(p_cat))
    w = pd.read_csv(p_w, low_memory=False)
    rows = []
    for q in cat:
        block = clean_ws(q["BlockName"])
        if block == "Product Preferences - Pricing" or q["QuestionType"] in ("TE", "DB"):
            continue
        qt, sel = q["QuestionType"], q.get("Settings", {}).get("Selector", "")
        stem = clean_ws(q["QuestionText"])
        answered = None
        if qt == "MC" and sel in ("MAVR", "MAHR"):
            present = [c for c in q["csv_columns"] if c in w.columns]
            answered = w[present].apply(pd.to_numeric, errors="coerce").notna().any(axis=1)
        scale = ""
        if q.get("Columns"):
            scale = " Response scale: " + "; ".join(f"{i+1} = {clean_ws(c)}" for i, c in enumerate(q["Columns"])) + "."
        elif q.get("Range"):
            r = q["Range"]
            scale = f" Response: slider from {r.get('Min')} to {r.get('Max')}."
        for ci, c in enumerate(q["csv_columns"]):
            if c not in w.columns:
                continue
            v = pd.to_numeric(w[c], errors="coerce")
            if answered is not None:
                v = v.notna().astype(float).where(answered)
            if v.notna().sum() < 200 or v.nunique() < 2:
                continue
            if qt == "Matrix":
                row = clean_ws(q["Rows"][ci]) if ci < len(q.get("Rows", [])) else ""
                if sel == "Bipolar" and ":" in row:
                    a, b = row.split(":", 1)
                    text = f"{stem} Choice between option 1: {a.strip()} and option 2: {b.strip()}."
                else:
                    text = f"{stem} Statement: {row}.{scale}"
            elif qt == "Slider":
                st = q.get("Statements") or [""]
                s = clean_ws(st[ci]) if ci < len(st) else ""
                text = f"{stem} {('Statement: ' + s + '.') if s else ''}{scale}"
            elif qt == "MC" and sel in ("MAVR", "MAHR"):
                opt = clean_ws(q["Options"][ci]) if ci < len(q.get("Options", [])) else ""
                text = f"{stem} Indicator (1 = selected, 0 = not selected) for the option: {opt}.".strip()
            elif qt == "MC":
                opts = [clean_ws(o) for o in q.get("Options", [])]
                if len(opts) >= 3:
                    mode = int(v.mode().iloc[0])
                    label = opts[mode - 1] if 1 <= mode <= len(opts) else str(mode)
                    text = f"{stem} Indicator (1 = yes, 0 = no) that the respondent chose: {label}."
                else:
                    text = f"{stem} Options: " + "; ".join(f"{i+1} = {o}" for i, o in enumerate(opts)) + "."
            else:
                continue
            t_clean = clean_ws(text)
            rows.append(dict(col=c, text=t_clean, text_raw=strip_wrapper(t_clean)))
    df = pd.DataFrame(rows)
    print(f"  Twin items built: {len(df)}", flush=True)
    return df


def is_consent(txt):
    low = txt.lower()
    if len(txt) < 25:
        return True
    bad = [
        "consent to participate", "informed consent", "disclosure and consent",
        "irb protocol", "columbia university", "voluntary", "compensation",
        "there are no right or wrong answers", "let's get started", "thank you for participating",
        "you are invited to participate in this research", "study description you were invited",
    ]
    return any(k in low for k in bad)


def build_mega_items():
    print("[2/4] Fetching Mega-Study parquet files & full stimuli...", flush=True)
    repo = "LLM-Digital-Twin/Twin-2K-500-Mega-Study"
    pfs = [f for f in list_repo_files(repo, repo_type="dataset") if f.startswith("data/") and f.endswith(".parquet")]

    def walk(el):
        out = []
        for e in el.get("Elements", []) or []:
            out += e.get("Questions", []) or []
            out += walk(e)
        return out

    def num_or_none(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return None

    def expand(q):
        qt, qid = q.get("QuestionType"), q["QuestionID"]
        stem = clean_html(q.get("QuestionText"))
        ans = q.get("Answers") or {}
        out = []
        if qt == "Matrix":
            rows, cols = q.get("Rows") or [""], [clean_html(c) for c in (q.get("Columns") or [])]
            sel = ans.get("SelectedByPosition")
            if not isinstance(sel, list):
                sel = [sel] * len(rows) if sel is not None else []
            scale = " Response scale: " + "; ".join(f"{i+1} = {c}" for i, c in enumerate(cols)) + "." if cols else ""
            for i, r in enumerate(rows):
                v = num_or_none(sel[i]) if i < len(sel) else None
                if v is not None:
                    out.append((f"{qid}#r{i}", f"{stem} Statement: {clean_html(r)}.{scale}", v))
        elif qt == "Slider":
            stm = q.get("Statements") or [""]
            vals = ans.get("Values") or ans.get("SelectedByPosition") or ans.get("Value")
            if not isinstance(vals, list):
                vals = [vals]
            rng = q.get("Range") or {}
            for i, s in enumerate(stm):
                v = num_or_none(vals[i]) if i < len(vals) else None
                if v is not None:
                    out.append((f"{qid}#s{i}", f"{stem} {('Statement: ' + clean_html(s) + '.') if s else ''} Response: slider from {rng.get('Min')} to {rng.get('Max')}.", v))
        elif qt == "MC":
            sel = ans.get("SelectedByPosition")
            if isinstance(sel, list) or sel is None:
                return out
            opts = [clean_html(o) for o in (q.get("Options") or [])]
            v = num_or_none(sel)
            if v is not None and len(opts) >= 2:
                out.append((qid, f"{stem} Options: " + "; ".join(f"{i+1} = {o}" for i, o in enumerate(opts)) + ".", v))
        elif qt == "TE":
            v = num_or_none(ans.get("Text") or ans.get("Value"))
            if v is not None:
                out.append((qid, f"{stem} Response: a number.", v))
        return out

    rows, meta, stim_by_st = [], {}, {}
    for f in sorted(pfs):
        st = os.path.basename(f).split("-")[0]
        p = hf_hub_download(repo, f, repo_type="dataset")
        d = pd.read_parquet(p, columns=["PID", "survey_json_with_human_response"])
        qid_to_stim = {}

        def trav(el, inh=""):
            for e in el.get("Elements", []) or []:
                loc = []
                for q in e.get("Questions", []) or []:
                    if q.get("QuestionType") == "DB":
                        tx = clean_html(q.get("QuestionText"))
                        if not is_consent(tx):
                            loc.append(tx)
                    else:
                        qid = q.get("QuestionID", "")
                        ctx = " ".join(loc[-2:] if loc else ([inh] if inh else [])).strip()
                        if len(ctx) > 1200:
                            ctx = ctx[:1200] + "..."
                        if ctx and (qid not in qid_to_stim or len(ctx) > len(qid_to_stim[qid])):
                            qid_to_stim[qid] = ctx
                trav(e, " ".join(loc[-2:]) if loc else inh)

        for idx, (pid_s, js_s) in enumerate(zip(d["PID"], d["survey_json_with_human_response"])):
            pid = int(str(pid_s).replace("pid_", ""))
            js = json.loads(js_s)
            if idx < 80:
                trav(js)
            for q in walk(js):
                for key, text, v in expand(q):
                    k = f"{st}::{key}"
                    rows.append((pid, k, v))
                    meta.setdefault(k, (st, text))
        stim_by_st[st] = qid_to_stim

    long = pd.DataFrame(rows, columns=["pid", "item", "y"]).drop_duplicates(["pid", "item"])
    stat = long.groupby("item")["y"].agg(["count", "nunique", "std"])
    keep = sorted(stat[(stat["count"] >= 100) & (stat["nunique"] >= 2) & (stat["std"] > 0)].index)
    out = []
    for k in keep:
        st, txt = meta[k]
        qid_p = k.split("::", 1)[1].split("#", 1)[0]
        ctx = stim_by_st.get(st, {}).get(qid_p, "")
        full_t = f"Context: {ctx}\nQuestion: {txt}" if (ctx and ctx.lower() not in txt.lower()) else txt
        out.append(dict(item=k, study=st, text=txt, text_full_stim=full_t, text_raw=strip_wrapper(txt)))
    df = pd.DataFrame(out)
    print(f"  Mega items built: {len(df)} (extra stim: {(df['text_full_stim']!=df['text']).sum()})", flush=True)
    return df


def build_indep_panels():
    print("[3/4] Fetching Pew ATP W42 (OpinionQA)...", flush=True)
    fs = [f for f in list_repo_files("RiverDong/OpinionQA", repo_type="dataset") if f.endswith(".parquet")]
    parts = []
    for f in fs:
        p = hf_hub_download("RiverDong/OpinionQA", f, repo_type="dataset")
        d = pd.read_parquet(p)
        sub = d[d["folder"] == "American_Trends_Panel_W42"]
        if len(sub):
            parts.append(sub)
    w42 = pd.concat(parts, ignore_index=True).drop_duplicates(["uid", "question_id"])
    pew_rows = []
    for qid, g in w42.groupby("question_id"):
        pr = g["prompt"].iloc[0]
        mq = re.search(r"<question>\s*(.*?)\s*</question>", pr, re.S)
        mc = re.search(r"<choices>\s*(.*?)\s*</choices>", pr, re.S)
        qtxt = re.sub(r"\s+", " ", mq.group(1)).strip() if mq else qid
        opts = re.findall(r"\(([A-Z])\):\s*(.+)", mc.group(1) if mc else "")
        valid = [(k, v.strip()) for k, v in opts if not re.search(r"^(refused|don't know|no answer|skipped)", v.strip(), re.I)]
        if len(valid) < 2:
            continue
        scale = "; ".join(f"{i+1} = {v}" for i, (_, v) in enumerate(valid))
        pew_rows.append(dict(qid=qid, text=f"{qtxt} Response scale: {scale}."))
    pew_df = pd.DataFrame(pew_rows).sort_values("qid").reset_index(drop=True)
    print(f"  Pew W42 items: {len(pew_df)}", flush=True)

    print("[4/4] Fetching OpenPsychometrics 16PF...", flush=True)
    zp = os.path.join(RAW, "16PF.zip")
    urllib.request.urlretrieve("http://openpsychometrics.org/_rawdata/16PF.zip", zp)
    with zipfile.ZipFile(zp) as zf:
        cb = zf.read("16PF/codebook.html").decode("utf-8", errors="ignore")
    matches = re.findall(r"<tr>\s*<td>\s*([A-P]\d+)\s*</td>\s*<td>[^<]*</td>\s*<td>\s*\"([^\"]+)\"", cb, re.I | re.S)
    if len(matches) < 100:
        txt = re.sub(r"<[^>]+>", "\n", cb)
        matches = re.findall(r"\b([A-P]\d+)\b\s+INTEGER\s+\"([^\"]+)\"", txt)
    ipip_rows = []
    for code, stmt in matches:
        s = clean_ws(stmt)
        t = (f"Please indicate your agreement with the following statement about yourself. "
             f"Statement: {s}. Response scale: 1 = Strongly disagree; 2 = Disagree; "
             f"3 = Neither agree nor disagree; 4 = Agree; 5 = Strongly agree.")
        ipip_rows.append(dict(qid=code.strip(), text=t))
    ipip_df = pd.DataFrame(ipip_rows).drop_duplicates("qid").reset_index(drop=True)
    print(f"  16PF items: {len(ipip_df)}", flush=True)
    return pew_df, ipip_df


def sync_time():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


@torch.no_grad()
def extract_qwen_states(tok, model, texts, suffix, pool, layers, max_len=2048):
    out = {L: [] for L in layers}
    t0 = sync_time()
    for t in texts:
        enc = tok(t + suffix, return_tensors="pt", truncation=True, max_length=max_len).to(model.device)
        hs = model(**enc, output_hidden_states=True).hidden_states
        for L in layers:
            h = hs[L][0].float()
            out[L].append((h.mean(0) if pool == "mean" else h[-1]).cpu().numpy().astype(np.float16))
    return {L: np.stack(v) for L, v in out.items()}, sync_time() - t0


@torch.no_grad()
def generate_analyses(tok, model, texts, bs=16, do_sample=False, temperature=0.7, seed=0, max_len=2048):
    tok.padding_side = "left"
    if do_sample:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    res = []
    t0 = sync_time()
    for i in range(0, len(texts), bs):
        ps = [
            tok.apply_chat_template(
                [{"role": "user", "content": GEN_Q.format(item=t)}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            for t in texts[i:i + bs]
        ]
        enc = tok(ps, return_tensors="pt", padding=True, truncation=True, max_length=max_len).to(model.device)
        kw = dict(max_new_tokens=96, do_sample=do_sample)
        if do_sample:
            kw.update(temperature=temperature, top_p=0.9)
        g = model.generate(**enc, **kw)
        res += [tok.decode(x[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip() for x in g]
    dt = sync_time() - t0
    tok.padding_side = "right"
    return res, dt


@torch.no_grad()
def encode_qwen_emb(tok, model, texts, bs=16, max_len=2048):
    tok.padding_side = "left"
    vecs = []
    t0 = sync_time()
    for i in range(0, len(texts), bs):
        batch = [EMB_INSTRUCT + t for t in texts[i:i + bs]]
        enc = tok(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(model.device)
        out = model(**enc).last_hidden_state
        v = torch.nn.functional.normalize(out[:, -1, :].float(), p=2, dim=-1)
        vecs.append(v.cpu().numpy().astype(np.float16))
    return np.vstack(vecs), sync_time() - t0


def main():
    t_all = sync_time()
    tw = build_twin_items()
    mg = build_mega_items()
    pew, ipip = build_indep_panels()

    # Save exact key orders so local script aligns 100% by ID key!
    key_meta = dict(
        twin_cols=tw["col"].tolist(),
        mega_items=mg["item"].tolist(),
        pew_qids=pew["qid"].tolist(),
        ipip_qids=ipip["qid"].tolist(),
    )
    json.dump(key_meta, open(os.path.join(OUT, "key_orders.json"), "w"))

    bench = {}
    has_cuda = torch.cuda.is_available()
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if has_cuda else 0.0
    use_bf16 = has_cuda and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16

    print("\n================ STAGE 1: Qwen3-8B ================\n", flush=True)
    if has_cuda:
        torch.cuda.reset_peak_memory_stats()
    t0 = sync_time()
    tok = AutoTokenizer.from_pretrained(MODEL_8B)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    quant_mode = "bf16" if use_bf16 else "fp16"
    gen_bs = 16
    if has_cuda and vram_gb < 19.5:
        from transformers import BitsAndBytesConfig
        model = AutoModelForCausalLM.from_pretrained(MODEL_8B, quantization_config=BitsAndBytesConfig(load_in_8bit=True), device_map="auto").eval()
        quant_mode = "int8_bnb"
        gen_bs = 8
    else:
        model = AutoModelForCausalLM.from_pretrained(MODEL_8B, torch_dtype=dtype, device_map="auto").eval()

    bench["gpu_name"] = torch.cuda.get_device_name(0) if has_cuda else "CPU"
    bench["gpu_total_vram_gb"] = round(vram_gb, 2)
    bench["precision_mode"] = quant_mode
    bench["qwen3_8b_load_sec"] = round(sync_time() - t0, 2)
    print(f"Loaded {MODEL_8B} on {bench['gpu_name']} ({vram_gb:.1f}GB, {quant_mode}) in {bench['qwen3_8b_load_sec']}s", flush=True)

    tw_txt, tw_raw = tw["text"].tolist(), tw["text_raw"].tolist()
    mg_txt, mg_stim, mg_raw = mg["text"].tolist(), mg["text_full_stim"].tolist(), mg["text_raw"].tolist()
    pew_txt, ipip_txt = pew["text"].tolist(), ipip["text"].tolist()

    # 1A Core
    st_tw_h, dt_tw_h = extract_qwen_states(tok, model, tw_txt, SUFFIX_ORIG["high"], "last", [24, 30])
    st_mg_h, dt_mg_h = extract_qwen_states(tok, model, mg_txt, SUFFIX_ORIG["high"], "last", [24, 30])
    st_tw_r, dt_tw_r = extract_qwen_states(tok, model, tw_txt, SUFFIX_ORIG["related"], "last", [24, 30])
    st_mg_r, dt_mg_r = extract_qwen_states(tok, model, mg_txt, SUFFIX_ORIG["related"], "last", [24, 30])
    st_tw_t, _ = extract_qwen_states(tok, model, tw_txt, SUFFIX_ORIG["trait"], "last", [24, 30])
    st_mg_t, _ = extract_qwen_states(tok, model, mg_txt, SUFFIX_ORIG["trait"], "last", [24, 30])
    st_tw_p, _ = extract_qwen_states(tok, model, tw_txt, "", "mean", [24, 36])
    st_mg_p, _ = extract_qwen_states(tok, model, mg_txt, "", "mean", [24, 36])

    ann_tw, dt_gen_tw = generate_analyses(tok, model, tw_txt, bs=gen_bs, do_sample=False)
    ann_mg, dt_gen_mg = generate_analyses(tok, model, mg_txt, bs=gen_bs, do_sample=False)
    st_tw_gt, dt_tw_gt = extract_qwen_states(tok, model, [f"{t}\nAnalysis: {a}" for t, a in zip(tw_txt, ann_tw)], SUFFIX_ORIG["trait"], "last", [24, 30])
    st_mg_gt, dt_mg_gt = extract_qwen_states(tok, model, [f"{t}\nAnalysis: {a}" for t, a in zip(mg_txt, ann_mg)], SUFFIX_ORIG["trait"], "last", [24, 30])

    tot_inf = dt_mg_h + dt_mg_r + dt_gen_mg + dt_mg_gt
    bench["mega_442_timing_sec"] = dict(
        high_fwd_L24_L30=round(dt_mg_h, 2), related_fwd_L24_L30=round(dt_mg_r, 2),
        gen_analysis_greedy=round(dt_gen_mg, 2), gentrait_fwd_L24=round(dt_mg_gt, 2),
        total_ensemble_inference_442_items=round(tot_inf, 2),
        ms_per_item_ensemble=round(1000.0 * tot_inf / len(mg_txt), 2),
        ms_per_item_single_high_L30=round(1000.0 * dt_mg_h / len(mg_txt), 2),
        twin_658_prep_4readings_sec=round(dt_tw_h + dt_tw_r + dt_gen_tw + dt_tw_gt, 2),
    )
    if has_cuda:
        bench["qwen3_8b_peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    print("1A Core done:", bench["mega_442_timing_sec"], flush=True)

    np.savez_compressed(
        os.path.join(OUT, "qwen8b_core_twin_mega.npz"),
        tw_high_L24=st_tw_h[24], tw_high_L30=st_tw_h[30],
        tw_related_L24=st_tw_r[24], tw_related_L30=st_tw_r[30],
        tw_trait_L24=st_tw_t[24], tw_trait_L30=st_tw_t[30],
        tw_plain_L24=st_tw_p[24], tw_plain_L36=st_tw_p[36],
        tw_gentrait_L24=st_tw_gt[24], tw_gentrait_L30=st_tw_gt[30],
        mg_high_L24=st_mg_h[24], mg_high_L30=st_mg_h[30],
        mg_related_L24=st_mg_r[24], mg_related_L30=st_mg_r[30],
        mg_trait_L24=st_mg_t[24], mg_trait_L30=st_mg_t[30],
        mg_plain_L24=st_mg_p[24], mg_plain_L36=st_mg_p[36],
        mg_gentrait_L24=st_mg_gt[24], mg_gentrait_L30=st_mg_gt[30],
    )

    # 1B Full stimulus
    print("1B Full stimulus...", flush=True)
    stim_h, _ = extract_qwen_states(tok, model, mg_stim, SUFFIX_ORIG["high"], "last", [24, 30])
    stim_r, _ = extract_qwen_states(tok, model, mg_stim, SUFFIX_ORIG["related"], "last", [24])
    ann_stim, _ = generate_analyses(tok, model, mg_stim, bs=max(4, gen_bs // 2), do_sample=False)
    stim_gt, _ = extract_qwen_states(tok, model, [f"{t}\nAnalysis: {a}" for t, a in zip(mg_stim, ann_stim)], SUFFIX_ORIG["trait"], "last", [24])
    np.savez_compressed(
        os.path.join(OUT, "qwen8b_mega_full_stimulus.npz"),
        mg_stim_high_L24=stim_h[24], mg_stim_high_L30=stim_h[30],
        mg_stim_related_L24=stim_r[24], mg_stim_gentrait_L24=stim_gt[24],
    )

    # 1C Sensitivity: raw stem + 3 paraphrases
    print("1C Raw stem & 3 paraphrases...", flush=True)
    sens = {}
    rh_tw, _ = extract_qwen_states(tok, model, tw_raw, SUFFIX_ORIG["high"], "last", [24, 30])
    rh_mg, _ = extract_qwen_states(tok, model, mg_raw, SUFFIX_ORIG["high"], "last", [24, 30])
    rr_tw, _ = extract_qwen_states(tok, model, tw_raw, SUFFIX_ORIG["related"], "last", [24])
    rr_mg, _ = extract_qwen_states(tok, model, mg_raw, SUFFIX_ORIG["related"], "last", [24])
    sens.update(tw_raw_high_L24=rh_tw[24], tw_raw_high_L30=rh_tw[30], tw_raw_related_L24=rr_tw[24],
                mg_raw_high_L24=rh_mg[24], mg_raw_high_L30=rh_mg[30], mg_raw_related_L24=rr_mg[24])
    for k, suf in SUFFIX_PARAPHRASE.items():
        layers = [24, 30] if "high" in k else [24]
        e_tw, _ = extract_qwen_states(tok, model, tw_txt, suf, "last", layers)
        e_mg, _ = extract_qwen_states(tok, model, mg_txt, suf, "last", layers)
        for L in layers:
            sens[f"tw_{k}_L{L}"] = e_tw[L]
            sens[f"mg_{k}_L{L}"] = e_mg[L]
    np.savez_compressed(os.path.join(OUT, "qwen8b_sensitivity_prep_paraphrase.npz"), **sens)

    # 1D Stochastic generation 5 seeds (T=0.7)
    print("1D Stochastic gen 5 seeds...", flush=True)
    stoch = {}
    for s in range(5):
        ann_s, _ = generate_analyses(tok, model, mg_txt, bs=gen_bs, do_sample=True, temperature=0.7, seed=100 + s)
        es, _ = extract_qwen_states(tok, model, [f"{t}\nAnalysis: {a}" for t, a in zip(mg_txt, ann_s)], SUFFIX_ORIG["trait"], "last", [24])
        stoch[f"mg_gentrait_T07_s{s}_L24"] = es[24]
    np.savez_compressed(os.path.join(OUT, "qwen8b_stochastic_gen_runs.npz"), **stoch)

    # 1E Independent panels
    print("1E Independent panels...", flush=True)
    for tag, txts in [("pew_w42", pew_txt), ("ipip16pf", ipip_txt)]:
        ih, _ = extract_qwen_states(tok, model, txts, SUFFIX_ORIG["high"], "last", [24, 30])
        ir, _ = extract_qwen_states(tok, model, txts, SUFFIX_ORIG["related"], "last", [24, 30])
        it, _ = extract_qwen_states(tok, model, txts, SUFFIX_ORIG["trait"], "last", [24, 30])
        ip, _ = extract_qwen_states(tok, model, txts, "", "mean", [24, 36])
        ann_i, _ = generate_analyses(tok, model, txts, bs=gen_bs, do_sample=False)
        igt, _ = extract_qwen_states(tok, model, [f"{t}\nAnalysis: {a}" for t, a in zip(txts, ann_i)], SUFFIX_ORIG["trait"], "last", [24, 30])
        np.savez_compressed(
            os.path.join(OUT, f"qwen8b_indep_{tag}.npz"),
            high_L24=ih[24], high_L30=ih[30], related_L24=ir[24], related_L30=ir[30],
            trait_L24=it[24], trait_L30=it[30], plain_L24=ip[24], plain_L36=ip[36],
            gentrait_L24=igt[24], gentrait_L30=igt[30],
        )

    del model, tok
    gc.collect()
    if has_cuda:
        torch.cuda.empty_cache()

    print("\n================ STAGE 2: Qwen3-Embedding-4B ================\n", flush=True)
    if has_cuda:
        torch.cuda.reset_peak_memory_stats()
    tok = AutoTokenizer.from_pretrained(MODEL_EMB)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModel.from_pretrained(MODEL_EMB, torch_dtype=dtype, device_map="auto").eval()
    e_tw, dt1 = encode_qwen_emb(tok, model, tw_txt)
    e_mg, dt2 = encode_qwen_emb(tok, model, mg_txt)
    e_ms, dt3 = encode_qwen_emb(tok, model, mg_stim, bs=8)
    e_pw, dt4 = encode_qwen_emb(tok, model, pew_txt)
    e_ip, dt5 = encode_qwen_emb(tok, model, ipip_txt)
    bench["qwen3_emb4b_timing_sec"] = dict(twin=round(dt1, 2), mega=round(dt2, 2), mega_stim=round(dt3, 2), pew=round(dt4, 2), ipip=round(dt5, 2))
    if has_cuda:
        bench["qwen3_emb4b_peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    np.savez_compressed(os.path.join(OUT, "qwen_emb4b_all.npz"), twin=e_tw, mega=e_mg, mega_stim=e_ms, pew_w42=e_pw, ipip16pf=e_ip)

    bench["total_gpu_wall_sec"] = round(sync_time() - t_all, 2)
    json.dump(bench, open(os.path.join(OUT, "gpu_benchmark.json"), "w"), indent=2)
    with zipfile.ZipFile("colab_outputs.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(glob.glob(os.path.join(OUT, "*"))):
            zf.write(f, os.path.basename(f))
    print("\nALL GPU EXTRACTION COMPLETE! Zip size MB:", round(os.path.getsize("colab_outputs.zip") / 1e6, 2))
    print(json.dumps(bench, indent=2))


if __name__ == "__main__":
    main()
