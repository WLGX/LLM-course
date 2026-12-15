# -*- coding: utf-8 -*-
"""
4.5 长程探针 · RoPE 外推修复（θ/NTK 扫描）：已知修复技术能否修好我们发现的坍塌点？

主实验 + 训练范围对照定位了 BASE/LOCAL-G32 在 96→128 的坍塌 = RoPE 相对偏移对齐
的外推极限（≈1.25–1.5× 训练偏移）。本实验检验修复手段：把 RoPE 基频 θ 放大
（θ 扫描与 NTK 缩放同构），其余全部不变——复用主实验预训练权重（θ=1e4 下训练，
已覆盖 0–255 全相对偏移），FT 仍在短距离 8–64 上进行，测试扫到 248。

机制预期：预训练已在 θ=1e4 下覆盖全序列偏移；FT 在 θ'=θ·λ 下学习"目标位置→提示
词"的布线，测试偏移 Δ 对应的 θ 视角有效偏移 ≈ Δ/λ 被压回预训练/训练覆盖范围，
坍塌点应外移约 λ 倍。窗口掩码不受 θ 影响，故 LOCAL32（窗口半径约束）不应被修复
——若 BASE/LOCAL-G32 修复而 LOCAL32 不修复，即是对"坍塌=RoPE 外推"诊断的闭环确认。

变体（均复用主实验 ckpt，FT 训练 8–64、3,000 样本、300 步、同种子）：
  BASE-1e5        θ=1e5（≈λ=10）
  BASE-NTK4       θ=4e4（λ=4）
  LOCAL32-NTK4    θ=4e4 —— 预期不修复（窗口半径是硬约束）
  LOCAL-G32-NTK4  θ=4e4 —— 预期修复（末层全局 + 偏移压回）
对照（主实验已有，不重跑）：BASE/LOCAL32/LOCAL-G32 在 θ=1e4 下的 FT 曲线。

用法：python long_range_probe_ropefix.py
输出：results/long_range_probe_ropefix.json（支持断点续跑）
"""
import json
import os
import time

import numpy as np
import torch

from mini_ablation import precompute_rope
from long_range_probe import (D, N_HEAD, SEQ, OUT_RES, DATA_44, TRAIN_DIST,
                              PROBE_TRAIN_N, CharVocab, build_pool, make_samples,
                              ProbeBert, train_probe_ft, test_probe, seed_all)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, flush=True)
    vocab = CharVocab(os.path.join(DATA_44, "train.jsonl"))
    pool = build_pool(vocab)
    print("vocab:", len(vocab), "pool:", len(pool), flush=True)

    variants = {
        "BASE-1e5":       ("BASE",      [None, None, None, None], 1e5),
        "BASE-NTK4":      ("BASE",      [None, None, None, None], 4e4),
        "LOCAL32-NTK4":   ("LOCAL32",   [32, 32, 32, 32],         4e4),
        "LOCAL-G32-NTK4": ("LOCAL-G32", [32, 32, 32, None],       4e4),
    }
    res_path = os.path.join(OUT_RES, "long_range_probe_ropefix.json")
    out = {}
    if os.path.exists(res_path):
        with open(res_path, encoding="utf-8") as f:
            out = json.load(f)
        print("resume: already have", list(out), flush=True)

    ids, dists, labels = make_samples(vocab, pool, np.random.RandomState(3),
                                      PROBE_TRAIN_N, *TRAIN_DIST)
    for name, (ckpt_name, wins, theta) in variants.items():
        if name in out:
            print(f"=== {name} === (skip, done)", flush=True)
            continue
        print(f"=== {name} === theta={theta}", flush=True)
        seed_all(42)
        torch.cuda.empty_cache()
        model = ProbeBert(len(vocab), D, N_HEAD, wins).to(device)
        ckpt_path = os.path.join(OUT_RES, f"ckpt_{ckpt_name}.pt")
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        # 只替换 RoPE 缓冲：θ'=θ·λ 缩放（与 NTK 同构），权重不动
        cos_new, sin_new = precompute_rope(D // N_HEAD, SEQ, theta=theta)
        model.cos.copy_(cos_new.to(device))
        model.sin.copy_(sin_new.to(device))
        t0 = time.time()
        head_ft = train_probe_ft(model, ids, labels, dists, device)
        curve = test_probe(model, head_ft, vocab, pool, device,
                           np.random.RandomState(4))
        out[name] = {"name": name, "ckpt": ckpt_name, "theta": theta,
                     "train_dist": list(TRAIN_DIST),
                     "ft_acc_by_dist": curve, "ft_sec": round(time.time() - t0, 1)}
        with open(res_path, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
        print(f"  [{name}] {json.dumps(curve, ensure_ascii=False)}", flush=True)
    print("saved", res_path, flush=True)


if __name__ == "__main__":
    main()
