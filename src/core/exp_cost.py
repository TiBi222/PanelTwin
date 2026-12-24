"""E5 成本：官方孪生与 PanelTwin 在 Mega-Study 上的调用次数与输入 token 数。
token 数用 Qwen3 分词器近似（与 GPT 分词器相差通常在 ±15% 内，论文中注明）。
孪生：每位受访者在每个研究中一次调用，输入 = 画像（完整画像或画像摘要）+ 该研究问卷文本。
PanelTwin：每道新题对冻结的 Qwen3-8B 做若干次前向（集成成员数），与受访者人数无关。
"""
import glob
import json

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

ROOT = "./data/structtwin"
tok = AutoTokenizer.from_pretrained("./data/models/Qwen3-8B")


def ntok(s):
    return len(tok(s, add_special_tokens=False)["input_ids"])


def main():
    fp = pd.concat([pd.read_parquet(f, columns=["pid", "persona_text", "persona_summary"])
                    for f in sorted(glob.glob(f"{ROOT}/data_raw/twin2k500/full_persona/chunks/*.parquet"))])
    fp = fp.drop_duplicates("pid").set_index("pid")
    rng = np.random.default_rng(0)
    sample = rng.choice(fp.index.values, 200, replace=False)
    full_tok = np.mean([ntok(fp.loc[p, "persona_text"]) for p in sample])
    summ_tok = np.mean([ntok(fp.loc[p, "persona_summary"]) for p in sample])

    calls, q_tok = 0, []
    per_study = {}
    for f in sorted(glob.glob(f"{ROOT}/data_raw/megastudy/data/*.parquet")):
        st = f.split("/")[-1].split("-")[0]
        d = pd.read_parquet(f, columns=["PID", "survey_text"])
        calls += len(d)
        qt = [ntok(s) for s in d["survey_text"].sample(min(30, len(d)), random_state=0)]
        q_tok += [np.mean(qt)] * len(d)
        per_study[st] = (len(d), float(np.mean(qt)))
    q_mean = float(np.mean(q_tok))

    items = pd.read_parquet(f"{ROOT}/data/pt/mega_items.parquet")
    item_tok = float(np.mean([ntok(t) for t in items["text"]]))
    P = np.load(f"{ROOT}/results/final/mega_priors.npz", allow_pickle=True)
    n_members = len(set(P["chosen"].tolist()))
    out = dict(
        n_calls_twin=int(calls), n_new_items=int(len(items)),
        persona_full_tokens=float(full_tok), persona_summary_tokens=float(summ_tok),
        survey_text_tokens_mean=q_mean,
        twin_full_input_tokens_total=float(calls * (full_tok + q_mean)),
        twin_summary_input_tokens_total=float(calls * (summ_tok + q_mean)),
        paneltwin_forward_passes=int(len(items) * n_members),
        paneltwin_input_tokens_total=float(len(items) * n_members * (item_tok + 20)),
        item_text_tokens_mean=item_tok, ensemble_distinct_members=n_members,
        per_study={k: dict(calls=v[0], survey_tokens=v[1]) for k, v in per_study.items()},
    )
    json.dump(out, open(f"{ROOT}/results/final/cost.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "per_study"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
