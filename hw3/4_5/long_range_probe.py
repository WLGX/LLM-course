# -*- coding: utf-8 -*-
"""
4.5 长程依赖探针实验（真实运行）：证据距离—准确率曲线。

设计文档（下一代BERT设计.md §3.2）的证据协议要求"只降 MLM 损失不改善应用 → 不保留"，
并选择了"局部窗口 + 每 3 层 1 全局层"。本实验直接检验：局部窗口模型是否真能处理
长程关系？全局层是否补上这块短板？

探针任务（2 类）：
  句首提示词决定句末标点：疑问提示（难道/是否/究竟/…）→ ？；陈述提示（显然/无疑/…）→ 。
  预测位置是句末最后一个内容字（该位置输入是中性填充字，无局部线索），
  唯一的判别证据在距离 d 之外 → 测的是"信息跨越 d 个位置"的能力。
  （若直接预测句末标点字本身，答案是局部可见的，任务退化为查表，故不可用。）

变体（同预算 1200 步 MLM、等效 batch 128 = 微批 32 × 4 累积、SEQ=256、D=256、4 层、8 头、RoPE）：
  BASE       全注意力（理论上限）
  LOCAL16    4 层全局部、窗口 16 —— 理论可达 L×w = 64
  LOCAL32    4 层全局部、窗口 32 —— 理论可达 128
  LOCAL-G32  前 3 层局部窗口 32 + 末层全局 —— 理论可达 256（一跳）

训练探针头只在短距离(8–64)进行，测试距离扫到 248：
  预期 LOCAL16/LOCAL32 的准确率在各自可达半径外坍塌到随机水平，
  LOCAL-G32 与 BASE 全程保持 —— 直接验证"每 3 层 1 全局层"的设计取舍。

探针两阶段（§5 失败与修正记录）：
  ① frozen —— 冻结编码器 + 线性 2 类头（首版设计，实测全注意力也≈随机，作基线保留）；
  ② FT —— 解冻编码器（MLM 头除外）联合微调（修正，lr 3e-4/1e-3，微批 32×8 累积）。

用法：python long_range_probe.py
输出：results/long_range_probe.json（支持断点续跑）
"""
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mini_ablation import (CharVocab, MLMData, load_label_vocab, load_corpus,
                           precompute_rope, apply_rope, RMSNorm, Attention, FFN)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_44 = os.path.join(os.path.dirname(HERE), "4_4", "data")
OUT_RES = os.path.join(HERE, "results")
os.makedirs(OUT_RES, exist_ok=True)

D = 256
N_HEAD = 8
HEAD_DIM = D // N_HEAD
N_LAYER = 4
SEQ = 256
MASK_RATE = 0.30
PRETRAIN_STEPS = 1200
PRETRAIN_BATCH = 128          # 等效批（4GB 卡实测 batch 128 直接 OOM：5.13GB）
PRETRAIN_MICRO = 32           # 微批：4 次累积 == 等效 batch 128，同 token 预算
PRETRAIN_ACCUM = PRETRAIN_BATCH // PRETRAIN_MICRO
PROBE_STEPS = 300
PROBE_BATCH = 256
PROBE_TRAIN_N = 3000
PROBE_TEST_N = 400
TRAIN_DIST = (8, 64)
TEST_DISTS = [16, 32, 48, 64, 96, 128, 160, 192, 224, 248]

CUES_Q = ["难道", "是否", "究竟", "岂能", "何尝"]   # → ？
CUES_S = ["显然", "无疑", "诚然", "固然", "由此"]   # → 。


def seed_all(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ProbeBlock(nn.Module):
    def __init__(self, d, n_head, bias, ln):
        super().__init__()
        self.attn = Attention(d, n_head, rope=True, bias=bias)
        self.ffn = FFN(d, geglu=False, bias=bias)
        self.ln1 = ln(d)
        self.ln2 = ln(d)

    def forward(self, x, mask, cos, sin):
        x = x + self.attn(self.ln1(x), mask, cos, sin)
        x = x + self.ffn(self.ln2(x))
        return x


class ProbeBert(nn.Module):
    """RoPE 编码器；local_wins[i] 为第 i 层窗口（None=全局）。"""

    def __init__(self, vocab_size, d, n_head, local_wins, bias=True, rms=False):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d)
        ln = (lambda dd: RMSNorm(dd)) if rms else (lambda dd: nn.LayerNorm(dd))
        self.blocks = nn.ModuleList(
            [ProbeBlock(d, n_head, bias, ln) for _ in range(len(local_wins))])
        self.local_wins = local_wins
        self.final_norm = ln(d)
        cos, sin = precompute_rope(d // n_head, SEQ)
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)
        self.head = nn.Linear(d, vocab_size, bias=False)

    def forward(self, ids):
        B, T = ids.shape
        x = self.emb(ids)
        ar = torch.arange(T, device=ids.device)
        cos = self.cos[:T]
        sin = self.sin[:T]
        full = torch.ones(T, T, dtype=torch.bool, device=ids.device)
        for i, blk in enumerate(self.blocks):
            w = self.local_wins[i]
            if w is None:
                m = full
            else:
                m = (ar[:, None] - ar[None, :]).abs() <= w
            x = blk(x, m, cos, sin)
        return self.final_norm(x)


def build_pool(vocab):
    """高频非标点、不含提示字的中性填充字池。"""
    cue_chars = set("".join(CUES_Q + CUES_S))
    punct = set("，。、？！：；\u201c\u201d\u2018\u2019…")
    pool = []
    for i in range(5, len(vocab.c2i)):
        c = vocab.i2c[i]
        if c not in cue_chars and c not in punct:
            pool.append(c)
        if len(pool) >= 300:
            break
    return pool


def make_samples(vocab, pool, rng, n, lo, hi):
    """(ids, dist, label)：[CLS] + cue + filler，末位为预测位置。"""
    ids = np.zeros((n, SEQ), dtype=np.int64)
    dists = np.zeros(n, dtype=np.int64)
    labels = np.zeros(n, dtype=np.int64)
    cue_ids = {c: [vocab.c2i.get(ch, 4) for ch in c]
               for c in CUES_Q + CUES_S}
    for i in range(n):
        d = rng.randint(lo, hi + 1)
        if rng.rand() < 0.5:
            cue = CUES_Q[rng.randint(len(CUES_Q))]
            lab = 1  # ？
        else:
            cue = CUES_S[rng.randint(len(CUES_S))]
            lab = 0  # 。
        ids[i, 0] = vocab.c2i["[CLS]"]
        k = len(cue)
        ids[i, 1:1 + k] = cue_ids[cue]
        fill = [vocab.c2i[pool[j]] for j in rng.randint(len(pool), size=d - 1 - k)]
        ids[i, 1 + k:d] = fill
        ids[i, d] = vocab.c2i["[SEP]"]
        dists[i] = d - 1          # 预测位置（末位内容字）到提示词末尾的距离
        labels[i] = lab
    return ids, dists, labels


@torch.no_grad()
def enc_forward(model, ids, device, chunk=128):
    h = []
    for s in range(0, ids.size(0), chunk):
        h.append(model(ids[s:s + chunk].to(device)))
    return torch.cat(h, 0)


def train_probe(model, ids, labels, dists, device):
    """冻结编码器，线性 2 类头，只在短距离上训练。"""
    head = nn.Linear(D, 2).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.01)
    model.eval()
    pos = torch.tensor(dists, device=device)          # 每样本的预测位置
    labs = torch.tensor(labels, device=device)
    n = ids.shape[0]
    rng = np.random.RandomState(7)
    for step in range(PROBE_STEPS):
        idx = rng.randint(n, size=PROBE_BATCH)
        h = enc_forward(model, torch.tensor(ids[idx]), device)
        feat = h[torch.arange(len(idx), device=device), pos[idx]]
        logits = head(feat)
        loss = F.cross_entropy(logits, labs[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return head


def train_probe_ft(model, ids, labels, dists, device):
    """修正版：解冻编码器（MLM 头除外）与 2 类头联合微调，仍只在短距离上训练。

    冻结版失败的原因：1200 步 MLM 不会自发把句首提示词的信息路由到句末填充字
    的表示里（MLM 只教预测本位置的字），冻结特征中没有长程证据可分离——全注意力
    变体同样贴随机水平。探针任务自身的梯度才能教模型"布线"：全注意力/含全局层
    一跳可达，全局部只能窗口内逐层接力——这正是要测的信息可达半径本身。
    微批 32 × 8 累积（等效 batch 256，同 token 预算）。"""
    model.train()
    head = nn.Linear(D, 2).to(device)
    enc = [p for n, p in model.named_parameters() if not n.startswith("head.")]
    opt = torch.optim.AdamW([
        {"params": enc, "lr": 3e-4, "weight_decay": 0.01},
        {"params": head.parameters(), "lr": 1e-3, "weight_decay": 0.01},
    ])
    ids_t = torch.tensor(ids, device=device)
    pos = torch.tensor(dists, device=device)
    labs = torch.tensor(labels, device=device)
    n = ids.shape[0]
    rng = np.random.RandomState(7)
    MICRO, ACCUM = 32, 8
    for step in range(PROBE_STEPS):
        for _ in range(ACCUM):
            idx = rng.randint(n, size=MICRO)
            h = model(ids_t[idx])
            feat = h[torch.arange(MICRO, device=device), pos[idx]]
            loss = F.cross_entropy(head(feat), labs[idx]) / ACCUM
            loss.backward()
        torch.nn.utils.clip_grad_norm_(enc + list(head.parameters()), 1.0)
        opt.step()
        opt.zero_grad()
    model.eval()
    return head


@torch.no_grad()
def test_probe(model, head, vocab, pool, device, rng):
    """逐距离准确率。"""
    out = {}
    for d in TEST_DISTS:
        ids, dists, labels = make_samples(vocab, pool, rng, PROBE_TEST_N, d, d)
        h = enc_forward(model, torch.tensor(ids), device)
        feat = h[torch.arange(len(dists), device=device), torch.tensor(dists, device=device)]
        pred = head(feat).argmax(-1).cpu().numpy()
        out[d] = round(float((pred == labels).mean()), 4)
    return out


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def run_variant(name, wins, vocab, pool, mlm_data, device, rng):
    seed_all(42)
    torch.cuda.empty_cache()
    model = ProbeBert(len(vocab), D, N_HEAD, wins).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    ckpt_path = os.path.join(OUT_RES, f"ckpt_{name}.pt")
    log = []
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        pretrain_sec = 0
        print(f"  [{name}] reuse ckpt {ckpt_path}", flush=True)
    else:
        t0 = time.time()
        for step in range(PRETRAIN_STEPS):
            acc_loss = 0.0
            for _ in range(PRETRAIN_ACCUM):
                ids, labs = mlm_data.batch(PRETRAIN_MICRO, rng)
                logits = model.head(model(torch.tensor(ids, device=device)))
                loss = F.cross_entropy(logits.view(-1, len(vocab)),
                                       torch.tensor(labs, device=device).view(-1),
                                       ignore_index=-100) / PRETRAIN_ACCUM
                loss.backward()
                acc_loss += float(loss) * PRETRAIN_ACCUM
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
            if step % 200 == 0 or step == PRETRAIN_STEPS - 1:
                log.append({"step": step, "train_loss": round(acc_loss, 3)})
                print(f"  [{name}] step {step}/{PRETRAIN_STEPS} loss {acc_loss:.3f} "
                      f"({time.time()-t0:.0f}s)", flush=True)
        pretrain_sec = round(time.time() - t0, 1)
        torch.save(model.state_dict(), ckpt_path)

    t0 = time.time()
    ids, dists, labels = make_samples(vocab, pool, np.random.RandomState(3),
                                      PROBE_TRAIN_N, *TRAIN_DIST)
    head = train_probe(model, ids, labels, dists, device)
    curve = test_probe(model, head, vocab, pool, device, np.random.RandomState(4))
    probe_sec = round(time.time() - t0, 1)

    t0 = time.time()
    head_ft = train_probe_ft(model, ids, labels, dists, device)
    curve_ft = test_probe(model, head_ft, vocab, pool, device, np.random.RandomState(4))
    ft_sec = round(time.time() - t0, 1)

    reach_theory = SEQ if any(w is None for w in wins) else N_LAYER * max(wins)
    rec = {"name": name, "local_wins": wins, "params": count_params(model),
           "pretrain_steps": PRETRAIN_STEPS, "pretrain_sec": pretrain_sec,
           "train_loss_log": log, "reach_theory": reach_theory,
           "acc_by_dist": curve, "acc_at_64": curve.get(64), "acc_at_248": curve.get(248),
           "probe_sec": probe_sec,
           "ft_acc_by_dist": curve_ft, "ft_acc_at_64": curve_ft.get(64),
           "ft_acc_at_248": curve_ft.get(248), "ft_sec": ft_sec}
    print(f"  [{name}] frozen {json.dumps(curve, ensure_ascii=False)}", flush=True)
    print(f"  [{name}] FT     {json.dumps(curve_ft, ensure_ascii=False)}", flush=True)
    return rec


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, flush=True)
    vocab = CharVocab(os.path.join(DATA_44, "train.jsonl"))
    pool = build_pool(vocab)
    print("vocab:", len(vocab), "pool:", len(pool), flush=True)
    texts = load_corpus(os.path.join(DATA_44, "train.jsonl"), 2_000_000)
    mlm_data = MLMData(texts, vocab, seq=SEQ)
    print("mlm stream chars:", mlm_data.n + SEQ, flush=True)

    variants = {
        "BASE":      [None, None, None, None],
        "LOCAL16":   [16, 16, 16, 16],
        "LOCAL32":   [32, 32, 32, 32],
        "LOCAL-G32": [32, 32, 32, None],
    }
    res_path = os.path.join(OUT_RES, "long_range_probe.json")
    out = {}
    if os.path.exists(res_path):
        with open(res_path, encoding="utf-8") as f:
            out = json.load(f)
        print("resume: already have", list(out), flush=True)
    for name, wins in variants.items():
        if name in out and out[name].get("ft_acc_by_dist") is not None:
            print(f"=== {name} === (skip, done)", flush=True)
            continue
        print(f"=== {name} ===", flush=True)
        out[name] = run_variant(name, wins, vocab, pool, mlm_data, device,
                                np.random.RandomState(42))  # 各变体同数据流，只改结构
        with open(res_path, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
    print("saved", res_path, flush=True)


if __name__ == "__main__":
    main()
