"""读取官方孪生预测，并与 mega_long 的 (pid, item) 对齐。

官方 CSV 与原始 JSON 里同一道题的 QuestionID 不一定相同（例如 QID11_1 vs QID1217928562），
因此不靠 ID，而是用“人类真实作答”做匹配：
  对官方的每一列 c，取 consolidated_original_answers_values.csv 里该列的人类作答向量，
  在同一研究的我的题目中找与之逐人完全一致、且重叠人数最多的题目 item(c)。
只接受一致率 >= 0.99 且重叠人数 >= 50 的匹配；未匹配的题目在对比中跳过并计数。
"""
import json
import os

import numpy as np
import pandas as pd

ROOT = "./data/structtwin"
RES = f"{ROOT}/data_raw/megastudy/results_x/results"


def read_table(path):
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


def match_columns(study, cfg, mega_long):
    """返回 {官方列: 我的题目}，以及匹配统计。"""
    d = f"{RES}/{study}/{cfg}"
    pid, human = read_table(f"{d}/consolidated_original_answers_values.csv")
    mine = mega_long[mega_long["item"].str.startswith(study + "::")]
    piv = mine.pivot(index="pid", columns="item", values="y")
    piv = piv.reindex(pid)
    mapping = {}
    for c, hv in human.items():
        ok = ~np.isnan(hv)
        if ok.sum() < 50:
            continue
        best, best_n = None, 0
        for it in piv.columns:
            mv = piv[it].values
            both = ok & ~np.isnan(mv)
            if both.sum() < 50:
                continue
            agree = (mv[both] == hv[both]).mean()
            if agree >= 0.99 and both.sum() > best_n:
                best, best_n = it, both.sum()
        if best is not None:
            mapping[c] = best
    return pid, mapping


def load_predictions(study, cfg, mega_long, cache):
    """返回长表 (pid, item, pred)；列匹配在同一研究的各配置间缓存复用。"""
    d = f"{RES}/{study}/{cfg}"
    if not os.path.exists(f"{d}/consolidated_llm_values.csv"):
        return None
    if study not in cache:
        cache[study] = match_columns(study, cfg, mega_long)
    _, mapping = cache[study]
    pid, llm = read_table(f"{d}/consolidated_llm_values.csv")
    out = []
    for c, it in mapping.items():
        if c in llm:
            out.append(pd.DataFrame({"pid": pid, "item": it, "pred": llm[c]}))
    if not out:
        return None
    return pd.concat(out).dropna()
