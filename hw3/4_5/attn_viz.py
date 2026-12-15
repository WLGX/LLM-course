# -*- coding: utf-8 -*-
"""
4.5 长程探针 · 注意力可视化证据：把"逐跳接力 vs 一跳直达 vs 半径锁死"直接画出来。

复用主实验/训练范围对照的确定性微调（同种子重跑 train_probe_ft，权重逐位一致），
对四个典型样本提取目标位置（句末内容字）在 4 层上的注意力分布（按头平均）。
FT 权重按 (ckpt, 训练范围) 缓存于 results/figs_ft/，同一配置不重复微调。

四个案例（预期与实测形态，docstring 与 results/attn_viz.json 一致）：

  LOCAL32  d=64  （FT 8–64，准确 1.0）  —— 半径内接力：四层注意力全程限制在窗口
                 [31,95] 内；L4 在窗口左缘 30–36 出现接力载体亮点（这些位置的 L1
                 窗口覆盖提示词），目标不直达提示词，靠半径内载体中转；
  LOCAL32  d=160 （FT 8–64，随机）      —— 半径锁死：四层注意力被窗口锁在
                 [127,160]，句首与中段全无权重，任何层都够不到提示词，预测随即
                 错误（pred=0 vs gold=1）；
  LOCAL-G32 d=160（FT 8–128，准确 1.0）—— 末层全局一跳：L1–L3 与 LOCAL32 同样
                 受限，但 L4（全局）在句首区出现注意力峰值（top5 含位置 0）——
                 一跳成立，落点是句首聚合区（CLS 的窗口含提示词、已聚合提示
                 信息），不是提示字本身；
  BASE     d=160 （FT 8–128，准确 1.0） —— 全注意力：无窗口限制，L1 注意力即铺到
                 135–147 的中远距离位置（LOCAL32 同距离只能看到 127+），信息经
                 全注意力广播后在深层向目标邻域收敛（L2–L4 集中 155–160）——
                 可达域从第 1 层起就是全序列。

绘图字体：优先注册 /mnt/c/Windows/Fonts/simhei.ttf（WSL 挂载 Windows 字体，零安装）。
输出：results/figs/attn_*.png + results/attn_viz.json
用法：python attn_viz.py
"""
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mini_ablation import apply_rope
from long_range_probe import (D, N_HEAD, SEQ, OUT_RES, DATA_44,
                              PROBE_TRAIN_N, CharVocab, build_pool, make_samples,
                              ProbeBert, train_probe_ft, seed_all)

FIG_DIR = os.path.join(OUT_RES, "figs")
CACHE_DIR = os.path.join(OUT_RES, "figs_ft")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)


@torch.no_grad()
def forward_with_attn(model, ids):
    """复刻 ProbeBert.forward，逐层返回目标注意力权重（按头平均后的 (L,T,T)）。"""
    B, T = ids.shape
    x = model.emb(ids)
    ar = torch.arange(T, device=ids.device)
    cos = model.cos[:T]
    sin = model.sin[:T]
    full = torch.ones(T, T, dtype=torch.bool, device=ids.device)
    attns = []
    for i, blk in enumerate(model.blocks):
        w = model.local_wins[i]
        m = full if w is None else (ar[:, None] - ar[None, :]).abs() <= w
        xn = blk.ln1(x)
        q, k, v = blk.attn.qkv(xn).chunk(3, dim=-1)
        q = q.view(B, T, blk.attn.n_head, blk.attn.hd).transpose(1, 2)
        k = k.view(B, T, blk.attn.n_head, blk.attn.hd).transpose(1, 2)
        v = v.view(B, T, blk.attn.n_head, blk.attn.hd).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        att = q @ k.transpose(-2, -1) / math.sqrt(blk.attn.hd)
        att = att.masked_fill(~m[None, None], float("-inf"))
        att = F.softmax(att, dim=-1)
        attns.append(att.mean(1).cpu())          # 按头平均 (B,T,T)
        y = blk.attn.o((att @ v).transpose(1, 2).reshape(B, T, blk.attn.d))
        x = x + y
        x = x + blk.ffn(blk.ln2(x))
    return model.final_norm(x), attns


def make_one_sample(vocab, pool, rng, d, question=True):
    """构造单样本：[CLS] + 提示词 + 填充 + [SEP]（位置 d），返回 ids。"""
    cue = "难道" if question else "显然"
    ids = [vocab.c2i["[CLS]"]] + [vocab.c2i.get(c, 4) for c in cue]
    fill = [vocab.c2i[pool[j]] for j in rng.randint(len(pool), size=d - 1 - len(cue))]
    ids += fill + [vocab.c2i["[SEP]"]]
    ids += [vocab.c2i["[PAD]"]] * (SEQ - len(ids))
    return torch.tensor([ids], dtype=torch.long)


def plot_case(name, d, attns, cue_len, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for fp in ("/mnt/c/Windows/Fonts/simhei.ttf", "/mnt/c/Windows/Fonts/msyh.ttc"):
        if os.path.exists(fp):
            font_manager.fontManager.addfont(fp)
    plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    T = attns[0].shape[-1]
    show = min(d + 4, T)
    fig, axes = plt.subplots(4, 1, figsize=(9, 5.2), sharex=True)
    for li, att in enumerate(attns):
        row = att[0, d - 1, :show].numpy()          # 目标位置 d-1 的注意力
        im = axes[li].imshow(row[None, :], aspect="auto", cmap="magma",
                             vmin=0, vmax=max(0.3, float(row.max()) * 0.9))
        axes[li].set_ylabel(f"L{li + 1}", rotation=0, labelpad=16)
        axes[li].set_yticks([])
        axes[li].axvspan(1 - 0.5, 1 + cue_len - 0.5, color="lime", alpha=0.25)
        axes[li].axvline(d - 1, color="cyan", lw=1.0, ls="--")
    axes[0].set_title(f"{name}  d={d}（目标位置 d-1 的注意力；绿=提示词区，青虚线=目标）")
    axes[-1].set_xlabel("位置")
    fig.colorbar(im, ax=axes, fraction=0.02)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def run_case(name, ckpt_name, wins, train_lo_hi, d, device):
    seed_all(42)
    torch.cuda.empty_cache()
    vocab = CharVocab(os.path.join(DATA_44, "train.jsonl"))
    pool = build_pool(vocab)
    model = ProbeBert(len(vocab), D, N_HEAD, wins).to(device)
    model.load_state_dict(torch.load(os.path.join(OUT_RES, f"ckpt_{ckpt_name}.pt"),
                                     map_location=device))
    # FT 权重按 (ckpt, 训练范围) 缓存：同一配置的多个距离共享一次微调
    ft_key = f"{ckpt_name}_{train_lo_hi[0]}-{train_lo_hi[1]}"
    ck = os.path.join(CACHE_DIR, f"ft_{ft_key}_model.pt")
    hk = os.path.join(CACHE_DIR, f"ft_{ft_key}_head.pt")
    if os.path.exists(ck) and os.path.exists(hk):
        model.load_state_dict(torch.load(ck, map_location=device))
        head = nn.Linear(D, 2).to(device)
        head.load_state_dict(torch.load(hk, map_location=device))
        ft_sec = None
    else:
        ids_tr, dists, labels = make_samples(vocab, pool, np.random.RandomState(3),
                                             PROBE_TRAIN_N, *train_lo_hi)
        t0 = time.time()
        head = train_probe_ft(model, ids_tr, labels, dists, device)
        ft_sec = time.time() - t0
        torch.save(model.state_dict(), ck)
        torch.save(head.state_dict(), hk)
    samp = make_one_sample(vocab, pool, np.random.RandomState(11), d, question=True)
    with torch.no_grad():
        h, attns = forward_with_attn(model, samp.to(device))
        feat = h[0, d - 1]
        pred = int(head(feat).argmax().item())
    top = [[int(j) for j in att[0, d - 1].argsort(descending=True)[:5].numpy()]
           for att in attns]
    rec = {"name": name, "d": d, "pred_label": pred, "gold_label": 1,
           "ft_sec": None if ft_sec is None else round(ft_sec, 1),
           "top5_by_layer": top}
    plot_case(name, d, attns, 2, os.path.join(FIG_DIR, f"attn_{name}_d{d}.png"))
    return rec


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, flush=True)
    cases = [
        ("LOCAL32",   "LOCAL32",   [32, 32, 32, 32],   (8, 64),   64),
        ("LOCAL32",   "LOCAL32",   [32, 32, 32, 32],   (8, 64),   160),
        ("LOCAL-G32", "LOCAL-G32", [32, 32, 32, None], (8, 128),  160),
        ("BASE",      "BASE",      [None] * 4,         (8, 128),  160),
    ]
    out = {}
    for name, ckpt, wins, lo_hi, d in cases:
        key = f"{name}-d{d}"
        print(f"=== {key} ===", flush=True)
        out[key] = run_case(name, ckpt, wins, lo_hi, d, device)
        print(json.dumps(out[key], ensure_ascii=False), flush=True)
    res_path = os.path.join(OUT_RES, "attn_viz.json")
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("saved", res_path, flush=True)


if __name__ == "__main__":
    main()
