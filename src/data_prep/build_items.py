"""PanelTwin 数据准备：把 wave1-3 作答整理成“人 × 题目”矩阵，并为每一列生成题目文本。

处理规则：
  - 有序题（Matrix 行、Slider、二选一、多选的每个选项指示）：原值，之后按列标准化
  - 单选且 >=3 个选项（地区、认知题选项等，编码无序）：转为“是否选了众数选项”
    的 0/1 指示，题目文本中写明该选项
  - 排除：定价题（属于 StructTwin 的结局变量）、开放文本题、取值不足 2 种的列
输出：
  data/pt/Y.npy          (人数, 题数) float32，NaN 表示该人未作答（如组间实验）
  data/pt/items.parquet  每题一行：col, qid, block, qtype, text
  data/pt/pids.npy
"""
import json
import os
import re

import numpy as np
import pandas as pd

ROOT = "./data/structtwin"
QCSV = f"{ROOT}/data_raw/twin2k500/question_catalog_and_human_response_csv"
OUT = f"{ROOT}/data/pt"
MIN_OBS = 200          # 至少 200 人作答，才进入题库


def clean(t):
    return re.sub(r"\s+", " ", str(t or "")).strip()


def scale_desc(q):
    if q.get("Columns"):
        cols = [clean(c) for c in q["Columns"]]
        return " Response scale: " + "; ".join(f"{i + 1} = {c}" for i, c in enumerate(cols)) + "."
    if q.get("Range"):
        r = q["Range"]
        return f" Response: slider from {r.get('Min')} to {r.get('Max')}."
    return ""


def main():
    os.makedirs(OUT, exist_ok=True)
    cat = json.load(open(f"{QCSV}/question_catalog.json"))
    w = pd.read_csv(f"{QCSV}/wave1_3_response.csv", low_memory=False)
    pids = w["pid"].values

    cols, Y, n_mode = [], [], 0
    for q in cat:
        block = clean(q["BlockName"])
        if block == "Product Preferences - Pricing" or q["QuestionType"] in ("TE", "DB"):
            continue
        qt, sel = q["QuestionType"], q.get("Settings", {}).get("Selector", "")
        stem = clean(q["QuestionText"])
        # 多选题：未选的选项在 CSV 中是缺失，只要该人作答了本题任一选项，就把缺失视为 0
        answered = None
        if qt == "MC" and sel in ("MAVR", "MAHR"):
            present = [c for c in q["csv_columns"] if c in w.columns]
            answered = w[present].apply(pd.to_numeric, errors="coerce").notna().any(axis=1)
        for ci, c in enumerate(q["csv_columns"]):
            if c not in w.columns:
                continue
            v = pd.to_numeric(w[c], errors="coerce")
            if answered is not None:
                v = v.notna().astype(float).where(answered)
            if v.notna().sum() < MIN_OBS or v.nunique() < 2:
                continue

            if qt == "Matrix":
                row = clean(q["Rows"][ci]) if ci < len(q.get("Rows", [])) else ""
                if sel == "Bipolar" and ":" in row:
                    a, b = row.split(":", 1)
                    text = f"{stem} Choice between option 1: {a.strip()} and option 2: {b.strip()}."
                else:
                    text = f"{stem} Statement: {row}.{scale_desc(q)}"
            elif qt == "Slider":
                st = q.get("Statements") or [""]
                s = clean(st[ci]) if ci < len(st) else ""
                text = f"{stem} {('Statement: ' + s + '.') if s else ''}{scale_desc(q)}"
            elif qt == "MC" and sel in ("MAVR", "MAHR"):
                opt = clean(q["Options"][ci]) if ci < len(q.get("Options", [])) else ""
                text = (f"{stem} Indicator (1 = selected, 0 = not selected) for the option: "
                        f"{opt}.").strip()
            elif qt == "MC":
                opts = [clean(o) for o in q.get("Options", [])]
                if len(opts) >= 3:
                    mode = int(v.mode().iloc[0])
                    label = opts[mode - 1] if 1 <= mode <= len(opts) else str(mode)
                    v = (v == mode).astype(float).where(v.notna())
                    text = (f"{stem} Indicator (1 = yes, 0 = no) that the respondent chose: "
                            f"{label}.")
                    n_mode += 1
                else:
                    text = f"{stem} Options: " + "; ".join(
                        f"{i + 1} = {o}" for i, o in enumerate(opts)) + "."
            else:
                continue

            cols.append(dict(col=c, qid=q["QuestionID"], block=block, qtype=f"{qt}/{sel}",
                             text=clean(text), n_obs=int(v.notna().sum())))
            Y.append(v.values.astype(np.float32))

    items = pd.DataFrame(cols)
    Y = np.stack(Y, axis=1)
    np.save(f"{OUT}/Y.npy", Y)
    np.save(f"{OUT}/pids.npy", pids)
    items.to_parquet(f"{OUT}/items.parquet")

    print(f"题目 {len(items)} 个，来自 {items.qid.nunique()} 道题（QuestionID），"
          f"{items.block.nunique()} 个分块；人数 {Y.shape[0]}")
    print(f"其中“众数选项”二值化 {n_mode} 题；缺失率 {np.isnan(Y).mean():.3f}")
    print("题型分布:", items.qtype.value_counts().to_dict())
    print("各 QuestionID 子题数（前 10）:", items.qid.value_counts().head(10).to_dict())
    for t in items.sample(4, random_state=1).text:
        print("  示例:", t[:260])


if __name__ == "__main__":
    main()
