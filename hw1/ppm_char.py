# -*- coding: utf-8 -*-
"""
字符级 PPM（Prediction by Partial Matching）实验：与词级 n-gram 的"颗粒度"对照。

动机（L1 第 115 页的分叉）：
  词 n-gram 词表大、有 OOV，靠 <unk> 回退；字符 n-gram 词表小、无 OOV，
  用 PPM 的"逃逸(escape)"逐级回退。两者到底差多少？本脚本在同一份人民日报
  语料上训练一个纯 Python/NumPy 的字符 PPM（Method C，Witten-Bell 逃逸），
  给出可复算的 bits/char、逃逸层级分布与续写样本；词级结果直接复用
  results/ppl.json（KenLM KN，5 阶）。

实现要点：
  - 字符表 A=6000（本语料 5575 个字符，留余量），BOS=0、EOS=1；
  - 每句左侧补 max_order 个 BOS，右侧补 EOS；统计 1..max_order+1 阶字符
    n-gram，丢弃"目标是 BOS"的窗口（BOS 只作上下文，不被预测）；
  - 用 int64 把 n-gram 编码成整数，排序后二分查区间，避免 Python dict 的
    巨大内存开销；
  - PPM Method C：P(s|h)=c/(N+D)（见过），逃逸概率 D/(N+D)，D 为不同后继数；
    逐级逃逸到 order 0 的均匀分布 1/V。无排除(exclusion)、无更新排除，
    这是标准 PPM 的最简可归一化版本。

用法：
  python ppm_char.py --max-order 4
输出：
  results/ppm_char.json
  results/ppm_char_report.md
"""
import os
import re
import json
import math
import time
import random
import argparse
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
RESULTS = os.path.join(HERE, "results")

BOS, EOS, UNK = 0, 1, 2
BASE = 6000


def build_stream(path, max_order, c2i=None):
    """把每行转成 id 序列：max_order 个 BOS + 字符 + EOS。

    传入 c2i 时复用训练词表，未见字符映射到 UNK；否则从本文件建立词表。
    """
    raw = open(path, encoding="utf-8").read().splitlines()
    raw = [ln for ln in raw if ln.strip()]
    if c2i is None:
        chars = sorted({ch for ln in raw for ch in ln})
        # 预留 BOS/EOS/UNK，字符从 3 开始
        c2i = {ch: i + 3 for i, ch in enumerate(chars)}
        if len(c2i) + 3 >= BASE:
            raise SystemExit(f"alphabet {len(c2i)+3} exceeds BASE={BASE}")
    else:
        chars = sorted(c2i, key=c2i.get)
    seqs = []
    for ln in raw:
        ids = [c2i.get(ch, UNK) for ch in ln]
        seqs.append([BOS] * max_order + ids + [EOS])
    flat = np.fromiter((x for s in seqs for x in s), dtype=np.int64)
    # 每个位置是否是可预测目标（非 BOS）
    target_ok = flat != BOS
    # 句子边界（scoring 只从每句第 max_order 个位置开始，到 EOS 为止）
    starts = np.cumsum([0] + [len(s) for s in seqs])[:-1]
    return flat, target_ok, starts, seqs, chars, c2i


def count_orders(flat, target_ok, max_order):
    """统计 1..max_order+1 阶字符 n-gram 的唯一编码与频次。"""
    tables = {}
    L = len(flat)
    for n in range(1, max_order + 2):
        t0 = time.time()
        m = L - n + 1
        codes = np.zeros(m, dtype=np.int64)
        for off in range(n):
            codes *= BASE
            codes += flat[off:off + m]
        mask = target_ok[n - 1:n - 1 + m]
        codes = codes[mask]
        # 原地排序 + 手工 unique，比 np.unique 省一份排序副本（低内存机器关键）
        codes.sort()
        is_new = np.empty(len(codes), dtype=bool)
        is_new[0] = True
        np.not_equal(codes[1:], codes[:-1], out=is_new[1:])
        idx = np.flatnonzero(is_new)
        uniq = codes[idx]
        counts = np.diff(np.append(idx, len(codes))).astype(np.int64)
        del codes, is_new, idx
        pref = np.concatenate(([0], np.cumsum(counts, dtype=np.int64)))
        tables[n] = (uniq, counts, pref)
        print(f"[count] order {n}: distinct={len(uniq):,} "
              f"({time.time()-t0:.1f}s)", flush=True)
    return tables


def encode_last(history):
    """把长度 1..4 的 history 编成整数（只取末尾 4 个）。"""
    h = history[-4:]
    c = 0
    for x in h:
        c = c * BASE + int(x)
    return c, len(h)


def ppm_score(tables, flat, starts, seqs, max_order, V, chars=None):
    """逐字符 PPM 评分，返回 bits/char、逃逸分布等。"""
    powA = [1]
    for _ in range(max_order + 1):
        powA.append(powA[-1] * BASE)
    resolved = Counter()
    resolved_nonspace = Counter()
    escape_at = Counter()
    total_bits = 0.0
    n_scored = 0
    n_unseen_symbol = 0
    bits_nonspace = 0.0
    n_nonspace = 0
    bits_space = 0.0
    n_space = 0
    bits_eos = 0.0
    n_eos = 0
    n_nonspace_scored = 0
    t0 = time.time()

    for s in seqs:
        for i in range(max_order, len(s)):
            sym = s[i]
            hist = s[i - max_order:i]
            c4, _ = encode_last(hist)
            mult = 1.0
            p = None
            res_order = 0
            for k in range(max_order, 0, -1):
                ctx = c4 % powA[k]
                n = k + 1
                uniq, counts, pref = tables[n]
                lo = int(np.searchsorted(uniq, ctx * BASE, side="left"))
                hi = int(np.searchsorted(uniq, (ctx + 1) * BASE, side="left"))
                if hi <= lo:
                    escape_at[k] += 1          # 上下文没见过，必然逃逸
                    continue
                N = int(pref[hi] - pref[lo])
                D = hi - lo
                code = ctx * BASE + sym
                idx = int(np.searchsorted(uniq, code, side="left"))
                c = int(counts[idx]) if idx < hi and int(uniq[idx]) == code else 0
                if c > 0:
                    p = mult * c / (N + D)
                    resolved[k] += 1
                    res_order = k
                    break
                escape_at[k] += 1
                mult *= D / (N + D)
            if p is None:
                p = mult / V
                resolved[0] += 1
                n_unseen_symbol += 1
            b = -math.log2(p)
            total_bits += b
            n_scored += 1
            if sym == EOS:
                bits_eos += b
                n_eos += 1
            elif chars is not None and sym != UNK and chars[sym - 3] == " ":
                bits_space += b
                n_space += 1
            else:
                bits_nonspace += b
                n_nonspace += 1
                n_nonspace_scored += 1
                resolved_nonspace[res_order] += 1

    secs = time.time() - t0
    bpc = total_bits / n_scored
    return {
        "n_scored": n_scored,
        "bits": total_bits,
        "bits_per_char": bpc,
        "ppl_char": 2 ** bpc,
        "resolved": dict(sorted(resolved.items(), reverse=True)),
        "resolved_nonspace": dict(sorted(resolved_nonspace.items(), reverse=True)),
        "n_nonspace_scored": n_nonspace_scored,
        "resolved_nonspace_pct": {str(k): v / max(1, n_nonspace_scored)
                                   for k, v in sorted(resolved_nonspace.items(), reverse=True)},
        "escape_at": dict(sorted(escape_at.items(), reverse=True)),
        "unseen_symbol": n_unseen_symbol,
        "bits_nonspace": bits_nonspace,
        "n_nonspace": n_nonspace,
        "bits_per_nonspace_char": bits_nonspace / max(1, n_nonspace),
        "bits_space": bits_space,
        "n_space": n_space,
        "bits_eos": bits_eos,
        "n_eos": n_eos,
        "eval_seconds": round(secs, 1),
    }


def ppm_dist(tables, hist, max_order, V):
    """返回 PPM 分布：{symbol: prob}，未列出的符号共享剩余均匀质量。"""
    c4, _ = encode_last(hist)
    powA = [1]
    for _ in range(max_order + 1):
        powA.append(powA[-1] * BASE)
    dist = {}
    mult = 1.0
    for k in range(min(max_order, len(hist)), 0, -1):
        ctx = c4 % powA[k]
        n = k + 1
        uniq, counts, pref = tables[n]
        lo = int(np.searchsorted(uniq, ctx * BASE, side="left"))
        hi = int(np.searchsorted(uniq, (ctx + 1) * BASE, side="left"))
        if hi <= lo:
            continue
        N = int(pref[hi] - pref[lo])
        D = hi - lo
        for j in range(lo, hi):
            sym = int(uniq[j]) - ctx * BASE
            dist[sym] = dist.get(sym, 0.0) + mult * int(counts[j]) / (N + D)
        mult *= D / (N + D)
        if mult < 1e-12:
            break
    return dist, mult, V


def ppm_generate(tables, c2i, chars, prompt, max_order, n_chars=100, seed=42,
                 top_k=0, min_chars=0):
    """从 PPM 分布采样续写。

    top_k>0 时只在概率最高的 k 个后继中采样（避免极低概率字符把句子带偏）；
    min_chars 之前禁止 EOS，便于观察局部搭配。top_k=0 为原始全分布采样。
    """
    rng = random.Random(seed)
    ids = [c2i.get(ch, UNK) for ch in prompt]
    hist = [BOS] * max_order + ids
    out = []
    for step in range(n_chars):
        dist, residual, V = ppm_dist(tables, hist, max_order, V=len(chars) + 2)
        items = list(dist.items())
        if top_k > 0:
            items.sort(key=lambda kv: -kv[1])
            items = items[:top_k]
        if step < min_chars:
            items = [(s, p) for s, p in items if s != EOS]
        tot = sum(p for _, p in items)
        if tot <= 0:
            break
        r = rng.random() * tot
        acc = 0.0
        sym = items[-1][0]
        for s, p in items:
            acc += p
            if acc >= r:
                sym = s
                break
        if sym == EOS:
            break
        # id -> char
        if sym == UNK:
            ch = "?"
        elif 3 <= sym < len(chars) + 3:
            ch = chars[sym - 3]
        else:
            ch = "?"
        out.append(ch)
        hist.append(sym)
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=os.path.join(DATA, "train.txt"))
    ap.add_argument("--test", default=os.path.join(DATA, "test.txt"))
    ap.add_argument("--max-order", type=int, default=4)
    ap.add_argument("--gen-chars", type=int, default=100)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--min-chars", type=int, default=40)
    ap.add_argument("--out", default=os.path.join(RESULTS, "ppm_char.json"))
    args = ap.parse_args()

    t0 = time.time()
    print("[load] train ...", flush=True)
    flat, target_ok, starts, seqs, chars, c2i = build_stream(args.train, args.max_order)
    print(f"  chars={len(chars):,} positions={len(flat):,} "
          f"sentences={len(seqs):,}", flush=True)
    tables = count_orders(flat, target_ok, args.max_order)

    print("[load] test ...", flush=True)
    _, _, _, test_seqs, test_chars, _ = build_stream(args.test, args.max_order, c2i)
    # 测试集字符若不在训练表，仍可被 order-0 均匀分布覆盖；不扩充 V
    res = ppm_score(tables, flat, starts, test_seqs, args.max_order,
                    V=len(chars) + 2, chars=chars)

    prompt = "在阳光明媚的五月，我们学校胜利召开了"
    sample = ppm_generate(tables, c2i, chars, prompt, args.max_order,
                          n_chars=args.gen_chars, seed=42,
                          top_k=args.top_k, min_chars=args.min_chars)

    # 词级对照：读取现有 KenLM PPL（5 阶），把 bits/token 折算到测试文本
    word = {}
    ppl_path = os.path.join(RESULTS, "ppl.json")
    if os.path.exists(ppl_path):
        pj = json.load(open(ppl_path, encoding="utf-8"))
        for r in pj.get("orders", []):
            if r.get("order") == 5:
                word = {
                    "ppl": r["ppl"],
                    "bits_per_token": math.log2(r["ppl"]),
                    "n_tokens_with_eos": pj["N_with_eos"],
                    "total_bits": math.log2(r["ppl"]) * pj["N_with_eos"],
                }
    n_chars_test = sum(len(s) - (args.max_order + 1) for s in test_seqs)
    n_nonspace = sum(1 for s in test_seqs for x in s
                     if x not in (BOS, EOS) and
                     (x == UNK or chars[x - 3] != " "))

    out = {
        "config": {"max_order": args.max_order, "base": BASE,
                   "alphabet": len(chars), "method": "PPM Method C (Witten-Bell escape)"},
        "train": {"positions": int(len(flat)), "sentences": len(seqs),
                  "seconds": round(time.time() - t0, 1)},
        "test": {"scored_symbols": res["n_scored"],
                 "chars_no_space": n_nonspace,
                 "chars_incl_space": n_chars_test},
        "ppm": res,
        "word_5gram_kenlm": word,
        "sample": {"prompt": prompt, "continuation": sample},
    }
    os.makedirs(RESULTS, exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    # 人读报告
    lines = []
    lines.append("# 字符级 PPM 实验结果（自动生成）\n")
    lines.append(f"- 训练：{len(seqs):,} 句 / {len(flat):,} 字符位置；"
                 f"字符表 {len(chars):,}；PPM 阶数 {args.max_order}；"
                 f"Method C（Witten-Bell 逃逸）")
    lines.append(f"- 测试：{res['n_scored']:,} 个预测位置；"
                 f"bits/char = **{res['bits_per_char']:.3f}**；"
                 f"字符 PPL = **{res['ppl_char']:.2f}**")
    lines.append(f"- 总比特数：{res['bits']:.0f}")
    if word:
        lines.append(f"- 词级 KenLM 5 阶：PPL {word['ppl']:.1f}，"
                     f"{word['bits_per_token']:.3f} bits/token，"
                     f"总比特 {word['total_bits']:.0f}")
        lines.append(f"- 折算到字符：词模型 {word['total_bits']/max(1,n_nonspace):.3f} "
                     f"bits/汉字（不含空格）；字符 PPM 仅汉字部分 "
                     f"{res['bits_per_nonspace_char']:.3f} bits/汉字；"
                     f"空间符号 {res['bits_space']/max(1,res['n_space']):.3f} bits/空格")
    lines.append("\n## 逃逸层级分布\n")
    lines.append("| 在几阶命中 | 次数 | 占比 |")
    lines.append("|---|---:|---:|")
    tot = sum(res["resolved"].values())
    for k in sorted(res["resolved"], reverse=True):
        v = res["resolved"][k]
        name = f"order {k}" if k > 0 else "order 0（均匀）"
        lines.append(f"| {name} | {v:,} | {v/tot*100:.2f}% |")
    lines.append(f"\n## 续写样本（T=1.0, top-k={args.top_k}, 前 {args.min_chars} 字符禁止 EOS, seed=42）\n")
    lines.append(f"> {prompt}**{sample}**")
    open(os.path.join(RESULTS, "ppm_char_report.md"), "w",
         encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("saved ->", args.out)


if __name__ == "__main__":
    main()
