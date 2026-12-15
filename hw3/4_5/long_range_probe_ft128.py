# -*- coding: utf-8 -*-
"""
4.5 长程探针 · 训练范围扩展对照（8–128）：分离"窗口半径"与"RoPE 外推"两个坍塌机制。

主实验（long_range_probe.py）发现：BASE/LOCAL-G32（理论可达 256）与 LOCAL32（128）
在 96→128 同一位置坍塌。若坍塌只由窗口半径决定，LOCAL-G32 不应坍塌；若坍塌跟随
训练范围（主实验 FT 只在 8–64 训练，目标到提示词的相对偏移 ≤61），则把 FT 训练
范围扩到 8–128 后，全注意力/含全局层变体的坍塌点应后移、全局部变体应仍受窗口限制。

本对照只改 TRAIN_DIST：样本数（3,000）、步数（300 × 等效 batch 256）、随机种子、
预训练权重（复用 ckpt_*.pt，不重训）、测试集全部不变。

用法：python long_range_probe_ft128.py
输出：results/long_range_probe_ft128.json（支持断点续跑）
"""
import json
import os
import time

import numpy as np
import torch

from long_range_probe import (D, N_HEAD, SEQ, OUT_RES, DATA_44, CharVocab,
                              build_pool, make_samples, ProbeBert, train_probe_ft,
                              test_probe, seed_all)

TRAIN_DIST_EXT = (8, 128)
TRAIN_N = 3000


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, flush=True)
    vocab = CharVocab(os.path.join(DATA_44, "train.jsonl"))
    pool = build_pool(vocab)
    print("vocab:", len(vocab), "pool:", len(pool), flush=True)

    variants = {
        "BASE":      [None, None, None, None],
        "LOCAL16":   [16, 16, 16, 16],
        "LOCAL32":   [32, 32, 32, 32],
        "LOCAL-G32": [32, 32, 32, None],
    }
    res_path = os.path.join(OUT_RES, "long_range_probe_ft128.json")
    out = {}
    if os.path.exists(res_path):
        with open(res_path, encoding="utf-8") as f:
            out = json.load(f)
        print("resume: already have", list(out), flush=True)

    ids, dists, labels = make_samples(vocab, pool, np.random.RandomState(3),
                                      TRAIN_N, *TRAIN_DIST_EXT)
    for name, wins in variants.items():
        if name in out:
            print(f"=== {name} === (skip, done)", flush=True)
            continue
        print(f"=== {name} ===", flush=True)
        seed_all(42)
        torch.cuda.empty_cache()
        model = ProbeBert(len(vocab), D, N_HEAD, wins).to(device)
        ckpt_path = os.path.join(OUT_RES, f"ckpt_{name}.pt")
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        t0 = time.time()
        head_ft = train_probe_ft(model, ids, labels, dists, device)
        curve = test_probe(model, head_ft, vocab, pool, device,
                           np.random.RandomState(4))
        out[name] = {"name": name, "train_dist": list(TRAIN_DIST_EXT),
                     "ft_acc_by_dist": curve, "ft_sec": round(time.time() - t0, 1)}
        with open(res_path, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
        print(f"  [{name}] {json.dumps(curve, ensure_ascii=False)}", flush=True)
    print("saved", res_path, flush=True)


if __name__ == "__main__":
    main()
