"""PanelTwin-FT：LoRA 微调 Qwen3-8B，端到端学习“题目文本 -> 因子载荷”。

结构：Qwen3-8B 前 30 层（只用到第 30 层表示，后 6 层删去以省算力）
      + 末 token（"HIGH" 读法引导语之后）第 30 层隐状态
      + 固定标准化 + 线性头 -> 32 维载荷
初始化：LoRA B=0（起点即冻结模型）；线性头 = 冻结特征上的岭回归解。
        因此训练起点 = 冻结基线，按内部验证集早停，不劣于起点。
协议：与 diag4 相同的 10 折（按题干模板分组）；个体因子 Z 只用训练题计算；
      早停验证集 = 训练题内再留出 15% 的模板组。
      --fold mega：在全部 658 题上训练，预测 Mega-Study 的 442 道新题。
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, get_peft_model
from sklearn.model_selection import GroupKFold
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, "./data/structtwin/src/pt")
from diag2 import corr, item_loadings, make_groups, soft_impute

ROOT = "./data/structtwin/data/pt"
MODEL = "./data/models/Qwen3-8B"
SUFFIX = "\nA person who gives a HIGH answer to this survey item is likely to be someone who is"
LAYER = 30          # 使用第 30 层输出（hidden_states[30]）
D = 32


def load_backbone(device):
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"                     # 左填充：末 token 位置统一为 -1
    model = AutoModel.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation="sdpa")
    model.layers = model.layers[:LAYER]           # 保留前 30 层
    model.config.num_hidden_layers = LAYER
    model.to(device)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    return tok, model


class Capture:
    """在第 30 层（layers[29]）输出处挂钩，拿到未经最终 norm 的隐状态，
    与冻结特征抽取时的 hidden_states[30] 一致。"""

    def __init__(self, layer):
        self.h = None
        layer.register_forward_hook(self.hook)

    def hook(self, mod, inp, out):
        self.h = out[0] if isinstance(out, tuple) else out


def encode(tok, model, cap, texts, device, bs=16, grad=False):
    feats = []
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx:
        for i in range(0, len(texts), bs):
            enc = tok([t + SUFFIX for t in texts[i:i + bs]], return_tensors="pt",
                      padding=True, truncation=True, max_length=1024).to(device)
            model(**enc)
            feats.append(cap.h[:, -1, :].float())
    return torch.cat(feats)


def ridge_init(X, Y, alpha):
    """对偶形式岭回归：W = X^T (XX^T + αI)^-1 Y。"""
    K = X @ X.T
    A = torch.linalg.solve(K + alpha * torch.eye(len(K), device=X.device), Y)
    return X.T @ A


def run(fold, args, device):
    items = pd.read_parquet(f"{ROOT}/items.parquet")
    Y = np.load(f"{ROOT}/Y.npy").astype(np.float64)
    M = ~np.isnan(Y)
    Ys = np.where(M, (Y - np.nanmean(Y, 0)) / np.nanstd(Y, 0), 0.0)
    groups = make_groups(items, "template")
    texts = items["text"].tolist()

    if fold == "mega":
        tr = np.arange(len(items))
        mitems = pd.read_parquet(f"{ROOT}/mega_items.parquet")
        te_texts = mitems["text"].tolist()
        te = None
    else:
        splits = list(GroupKFold(n_splits=10).split(Ys.T, groups=groups))
        tr, te = splits[int(fold)]
        te_texts = [texts[i] for i in te]

    Z = soft_impute(Ys[:, tr], M[:, tr], D)
    Btr, _ = item_loadings(Z, Ys[:, tr], M[:, tr])

    # 内部验证集：训练题中 15% 的模板组
    g_tr = groups[tr]
    ug = np.unique(g_tr)
    rs = np.random.default_rng(100 + (99 if fold == "mega" else int(fold)))
    va_g = set(rs.choice(ug, max(1, int(0.15 * len(ug))), replace=False))
    is_va = np.array([g in va_g for g in g_tr])
    fit_i, va_i = np.where(~is_va)[0], np.where(is_va)[0]

    tok, model = load_backbone(device)
    cap = Capture(model.layers[LAYER - 1])
    tr_texts = [texts[i] for i in tr]

    # 冻结特征 -> 标准化常数 + 岭回归初始化（alpha 用内部验证集选）
    model.eval()
    F0 = encode(tok, model, cap, tr_texts, device)
    mu, sd = F0[fit_i].mean(0), F0[fit_i].std(0) + 1e-4
    X0 = (F0 - mu) / sd
    Bt = torch.tensor(Btr, dtype=torch.float32, device=device)
    best_a, best_e = None, np.inf
    for a in (1e2, 3e2, 1e3, 3e3, 1e4, 3e4, 1e5):
        W = ridge_init(X0[fit_i], Bt[fit_i], a)
        e = ((X0[va_i] @ W - Bt[va_i]) ** 2).mean().item()
        if e < best_e:
            best_a, best_e = a, e
    head = torch.nn.Linear(X0.shape[1], D, bias=False).to(device)
    head.weight.data = ridge_init(X0[fit_i], Bt[fit_i], best_a).T.contiguous()
    head_init = head.weight.detach().clone()
    if args.lr_head <= 0:
        head.weight.requires_grad_(False)
    print(f"[fold {fold}] 训练 {len(fit_i)} / 验证 {len(va_i)} 题；岭回归 α={best_a:g}，"
          f"冻结起点验证 MSE {best_e:.5f}", flush=True)

    # LoRA
    cfg = LoraConfig(r=args.r, lora_alpha=2 * args.r, lora_dropout=0.05,
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                     "gate_proj", "up_proj", "down_proj"],
                     layers_to_transform=list(range(args.from_layer, LAYER)),
                     layers_pattern="layers")
    model = get_peft_model(model, cfg)
    groups_opt = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": args.lr}]
    if args.lr_head > 0:
        groups_opt.append({"params": head.parameters(), "lr": args.lr_head})
    opt = torch.optim.AdamW(groups_opt, weight_decay=0.01)
    mu_d, sd_d = mu.detach(), sd.detach()

    def val_mse():
        model.eval()
        with torch.no_grad():
            Xv = (encode(tok, model, cap, [tr_texts[i] for i in va_i], device) - mu_d) / sd_d
            return ((head(Xv) - Bt[va_i]) ** 2).mean().item()

    best, best_state, bad = best_e, None, 0
    rng = np.random.default_rng(args.seed)
    for ep in range(args.epochs):
        model.train()
        perm = rng.permutation(fit_i)
        tot = 0.0
        for s in range(0, len(perm), args.bs):
            idx = perm[s:s + args.bs]
            X = (encode(tok, model, cap, [tr_texts[i] for i in idx], device,
                        bs=args.bs, grad=True) - mu_d) / sd_d
            loss = ((head(X) - Bt[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(head.parameters()) +
                                           [p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            tot += loss.item() * len(idx)
            step = s // args.bs + 1
            if args.eval_every and step % args.eval_every == 0 and s + args.bs < len(perm):
                v = val_mse()
                if v < best - 1e-6:
                    best, bad = v, 0
                    best_state = ({k: t.detach().clone() for k, t in model.state_dict().items()
                                   if "lora" in k}, head.weight.detach().clone())
                    print(f"    [fold {fold}] epoch {ep + 1} step {step} 验证 MSE {v:.5f}  *", flush=True)
                model.train()
        v = val_mse()
        improved = v < best - 1e-6
        if improved:
            best, bad = v, 0
            best_state = ({k: t.detach().clone() for k, t in model.state_dict().items() if "lora" in k},
                          head.weight.detach().clone())
        else:
            bad += 1
        print(f"  [fold {fold}] epoch {ep + 1} 训练 MSE {tot / len(perm):.5f}  验证 MSE {v:.5f}"
              f"{'  *' if improved else ''}", flush=True)
        if bad >= args.patience:
            break

    if best_state is not None:
        sd_now = model.state_dict()
        for k, t in best_state[0].items():
            sd_now[k].copy_(t)
        head.weight.data = best_state[1]
    else:
        print(f"  [fold {fold}] 微调未改进验证集，保留冻结起点", flush=True)
        model.disable_adapter_layers()
        head.weight.data = head_init          # 线性头也恢复为岭回归初始解

    model.eval()
    with torch.no_grad():
        Xte = (encode(tok, model, cap, te_texts, device) - mu_d) / sd_d
        B_ft = head(Xte).cpu().numpy()
    # 冻结起点在留出题上的预测（同一线性头初始值），供配对比较
    with torch.no_grad():
        if best_state is not None:
            model.disable_adapter_layers()
        Xte0 = (encode(tok, model, cap, te_texts, device) - mu_d) / sd_d
        W0 = ridge_init(X0[fit_i], Bt[fit_i], best_a)
        B_frozen = (Xte0 @ W0).cpu().numpy()

    out = f"{ROOT}/lora_pred_{args.tag}{fold}.npz"
    np.savez(out, te=np.array([]) if te is None else te, B_ft=B_ft, B_frozen=B_frozen,
             best_val=best, frozen_val=best_e)
    if te is not None:
        r_ft = np.mean([corr(Z[M[:, j]] @ B_ft[k], Ys[M[:, j], j]) for k, j in enumerate(te)])
        r_fr = np.mean([corr(Z[M[:, j]] @ B_frozen[k], Ys[M[:, j], j]) for k, j in enumerate(te)])
        print(f"[fold {fold}] 留出题零样本 r：冻结 {r_fr:.3f} -> 微调 {r_ft:.3f}", flush=True)
    print(f"已保存 {out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0")
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--from_layer", type=int, default=14)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr_head", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--eval_every", type=int, default=20)
    ap.add_argument("--tag", default="")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    device = "cuda:0"
    torch.manual_seed(args.seed)
    for f in args.folds.split(","):
        run(f, args, device)


if __name__ == "__main__":
    main()
