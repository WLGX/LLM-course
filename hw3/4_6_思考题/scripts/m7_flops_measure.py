# -*- coding: utf-8 -*-
"""
4.6 M7 账本补完：FLOPs 公式 vs 实测（FlopCounterMode 逐 op 计数）。

账本 §1 的训练 FLOPs 行用的是 6·N·D 主项近似，并注明"忽略注意力、重计算、优化器
操作"。本节把这条估算落到实测：在真实卡上用 torch 的 FlopCounterMode 逐 op 计数
一次前向+反向的浮点运算量，与两个公式对照：
  A. 6·N·D（主项，N 含嵌入参数）——预期实测 < 公式，因为嵌入查表是访存不是乘加；
  B. 6·N_linear·tokens + 注意力项 12·B·L·H·T²·hd（fwd+bwd：QK^T 与 AV 各 2T²hd 前向
     + 4T²hd 反向）——预期与实测接近，验证公式常数在硬件上成立。
同时给出注意力项占比的实测标度（seq 128 / 256），并外推 7B 模型在 s=8192（H=32
假设）下的注意力占比。

用法：python m7_flops_measure.py
输出：results/m7_flops.json
"""
import json
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "4_5"))
from long_range_probe import ProbeBert, CharVocab, D, N_HEAD, SEQ  # noqa: E402

DATA_44 = os.path.join(HERE, "..", "..", "4_4", "data")
OUT_RES = os.path.join(HERE, "results")
os.makedirs(OUT_RES, exist_ok=True)

N_LAYER = 4


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, flush=True)
    vocab = CharVocab(os.path.join(DATA_44, "train.jsonl"))
    V = len(vocab)
    model = ProbeBert(V, D, N_HEAD, [None] * N_LAYER).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    n_emb = V * D
    n_linear = n_params - n_emb
    print(f"vocab={V} n_params={n_params} n_emb={n_emb} n_linear={n_linear}", flush=True)

    out = {"vocab": V, "n_params": n_params, "n_emb": n_emb, "n_linear": n_linear,
           "D": D, "L": N_LAYER, "H": N_HEAD, "hd": D // N_HEAD, "rows": []}

    from torch.utils.flop_counter import FlopCounterMode
    for seq, bsz in [(128, 32), (256, 32)]:
        ids = torch.randint(0, V, (bsz, seq), device=device)
        labs = torch.randint(0, V, (bsz, seq), device=device)
        for _ in range(2):  # 预热（分配器/CUDA 图稳定）
            logits = model.head(model(ids))
            loss = F.cross_entropy(logits.view(-1, V), labs.view(-1), ignore_index=-100)
            loss.backward()
            model.zero_grad()
        fcm = FlopCounterMode(display=False)
        with fcm:
            logits = model.head(model(ids))
            loss = F.cross_entropy(logits.view(-1, V), labs.view(-1), ignore_index=-100)
            loss.backward()
            model.zero_grad()
        meas = fcm.get_total_flops()
        tokens = bsz * seq
        flops_6nd = 6 * n_params * tokens
        flops_linear = 6 * n_linear * tokens
        flops_attn = 12 * bsz * N_LAYER * N_HEAD * seq * seq * (D // N_HEAD)
        row = {
            "seq": seq, "batch": bsz, "tokens": tokens,
            "measured_flops": int(meas),
            "formula_6ND": int(flops_6nd),
            "formula_linear_plus_attn": int(flops_linear + flops_attn),
            "attn_share_of_measured": round(flops_attn / meas, 4),
            "measured_over_6ND": round(meas / flops_6nd, 4),
            "measured_over_linear_plus_attn": round(meas / (flops_linear + flops_attn), 4),
        }
        out["rows"].append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    # 外推 7B 模型（M7 账本配置）：每 token 训练 FLOPs 注意力占比
    # 注意力（fwd+bwd）= 12·B·L·H·T²·hd → 每 token 12·L·H·T·hd；主项每 token 6·N
    N7, L7, H7, hd7, s7 = 7e9, 32, 32, 128, 8192  # H=32 为假设（账本未给 Q 头数）
    share7 = 12 * L7 * H7 * s7 * hd7 / (6 * N7)
    out["extrap_7B"] = {
        "assumption": "Q 头数 H=32（账本未给出，取 d=4096/hd=128 的典型值）",
        "N": N7, "L": L7, "H": H7, "hd": hd7, "s": s7,
        "attn_share_per_token": round(share7, 4),
    }
    print("7B@8192 attn share (H=32):", round(share7, 4), flush=True)

    res_path = os.path.join(OUT_RES, "m7_flops.json")
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("saved", res_path, flush=True)


if __name__ == "__main__":
    main()
