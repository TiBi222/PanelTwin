"""Mega-Study 外部验证集：把 19 个研究的每个人的作答展开成“人 × 新题目”长表。

“题目”的定义：同一 QuestionID（组间实验中，不同条件的同一道题 QID 不同，
因此天然按“条件 × 题目”区分）+ 矩阵行 / 滑块条目。
保留：有序/数值作答（矩阵行、滑块、单选题的序号、二选一），且至少 MIN_N 人作答、
      至少 2 种取值；单选 >=3 选项一律按选项序号（Mega-Study 绝大多数是有序量表），
      并记录选项文本以供题目文本使用。
排除：DB 说明、开放文本、多选。
输出 data/pt/mega_items.parquet（题目元数据与文本）、data/pt/mega_long.parquet（作答）。
"""
import glob
import json
import os
import re

import numpy as np
import pandas as pd

ROOT = "./data/structtwin"
SRC = f"{ROOT}/data_raw/megastudy/data"
MIN_N = 100


def clean(t):
    t = re.sub(r"<[^>]+>", " ", str(t or ""))
    return re.sub(r"\s+", " ", t).strip()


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
    """一道题 -> [(子题键, 题目文本, 作答数值)]。"""
    qt, qid = q.get("QuestionType"), q["QuestionID"]
    stem = clean(q.get("QuestionText"))
    ans = q.get("Answers") or {}
    out = []
    if qt == "Matrix":
        rows, cols = q.get("Rows") or [""], [clean(c) for c in (q.get("Columns") or [])]
        sel = ans.get("SelectedByPosition")
        if not isinstance(sel, list):
            sel = [sel] * len(rows) if sel is not None else []
        scale = " Response scale: " + "; ".join(f"{i + 1} = {c}" for i, c in enumerate(cols)) + "." if cols else ""
        for i, r in enumerate(rows):
            v = num_or_none(sel[i]) if i < len(sel) else None
            if v is not None:
                out.append((f"{qid}#r{i}", f"{stem} Statement: {clean(r)}.{scale}", v))
    elif qt == "Slider":
        stm = q.get("Statements") or [""]
        vals = ans.get("Values") or ans.get("SelectedByPosition") or ans.get("Value")
        if not isinstance(vals, list):
            vals = [vals]
        rng = q.get("Range") or {}
        for i, s in enumerate(stm):
            v = num_or_none(vals[i]) if i < len(vals) else None
            if v is not None:
                out.append((f"{qid}#s{i}", f"{stem} {('Statement: ' + clean(s) + '.') if s else ''}"
                            f" Response: slider from {rng.get('Min')} to {rng.get('Max')}.", v))
    elif qt == "MC":
        sel = ans.get("SelectedByPosition")
        if isinstance(sel, list) or sel is None:
            return out                         # 多选或未作答
        opts = [clean(o) for o in (q.get("Options") or [])]
        v = num_or_none(sel)
        if v is not None and len(opts) >= 2:
            out.append((qid, f"{stem} Options: " + "; ".join(f"{i + 1} = {o}" for i, o in enumerate(opts)) + ".", v))
    elif qt == "TE":
        v = num_or_none(ans.get("Text") or ans.get("Value"))
        if v is not None:
            out.append((qid, f"{stem} Response: a number.", v))
    return out


def main():
    rows, meta = [], {}
    for f in sorted(glob.glob(f"{SRC}/*.parquet")):
        study = os.path.basename(f).split("-")[0]
        d = pd.read_parquet(f)
        for pid_s, js in zip(d["PID"], d["survey_json_with_human_response"]):
            pid = int(str(pid_s).replace("pid_", ""))
            for q in walk(json.loads(js)):
                for key, text, v in expand(q):
                    k = f"{study}::{key}"
                    rows.append((pid, k, v))
                    meta.setdefault(k, (study, text))
    long = pd.DataFrame(rows, columns=["pid", "item", "y"]).drop_duplicates(["pid", "item"])
    stat = long.groupby("item")["y"].agg(["count", "nunique", "std"])
    keep = stat[(stat["count"] >= MIN_N) & (stat["nunique"] >= 2) & (stat["std"] > 0)].index
    long = long[long["item"].isin(keep)]
    items = pd.DataFrame([(k, *meta[k]) for k in keep], columns=["item", "study", "text"])
    items = items.merge(stat, left_on="item", right_index=True)

    os.makedirs(f"{ROOT}/data/pt", exist_ok=True)
    items.to_parquet(f"{ROOT}/data/pt/mega_items.parquet")
    long.to_parquet(f"{ROOT}/data/pt/mega_long.parquet")
    print(f"新题目 {len(items)} 个，来自 {items.study.nunique()} 个研究；作答 {len(long)} 条，"
          f"{long.pid.nunique()} 人")
    print(items.groupby("study").agg(题数=("item", "size"), 中位作答人数=("count", "median")).to_string())
    for t in items.sample(3, random_state=0)["text"]:
        print("  示例:", t[:240])


if __name__ == "__main__":
    main()
