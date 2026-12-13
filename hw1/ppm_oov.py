# -*- coding: utf-8 -*-
"""
OOV 的"隐藏比特"实验：词级 KenLM 把未登录词记成 <unk>，字符 PPM 则必须
把词拼出来。两者对同一批 OOV token 的码长差，就是 <unk> 省掉的"词身份比特"。

做法：
  1. 复用 ppm_char.py 的字符 PPM（训练集上建表）；
  2. 对测试集逐句、逐词跑 KenLM 5 阶 BaseScore，记录 OOV 词的 -log2 p(<unk>|h)；
  3. 对同一个词的字符，累加字符 PPM 的 -log2 p(char|char history)；
  4. 汇总差值，并折算成"若把这部分比特加回词级 PPL"的影响。

用法：
  python ppm_oov.py --kenlm E:/LLM-course/hw1/models/kenlm/order5.bin
"""
import os
import json
import math
import argparse
import sqlite3

import kenlm

from ppm_char import (build_stream, count_orders, ppm_score, BOS, EOS, UNK,
                      HERE, DATA, RESULTS)


def char_bits_for_line(tables, ids, max_order, V):
    """返回该行每个字符（含 EOS）的 -log2 PPM 概率，位置与 ids 对齐。

    只对 ids[max_order:] 评分；前面 max_order 个 BOS 返回 0。
    """
    import numpy as np
    powA = [1]
    for _ in range(max_order + 1):
        powA.append(powA[-1] * 6000)
    bits = [0.0] * max_order
    for i in range(max_order, len(ids)):
        sym = ids[i]
        c4 = 0
        for x in ids[i - max_order:i]:
            c4 = c4 * 6000 + int(x)
        mult = 1.0
        p = None
        for k in range(max_order, 0, -1):
            ctx = c4 % powA[k]
            n = k + 1
            uniq, counts, pref = tables[n]
            lo = int(np.searchsorted(uniq, ctx * 6000, side="left"))
            hi = int(np.searchsorted(uniq, (ctx + 1) * 6000, side="left"))
            if hi <= lo:
                continue
            N = int(pref[hi] - pref[lo])
            D = hi - lo
            code = ctx * 6000 + sym
            idx = int(np.searchsorted(uniq, code, side="left"))
            c = int(counts[idx]) if idx < hi and int(uniq[idx]) == code else 0
            if c > 0:
                p = mult * c / (N + D)
                break
            mult *= D / (N + D)
        if p is None:
            p = mult / V
        bits.append(-math.log2(p))
    # 补齐（理论上不会）
    while len(bits) < len(ids):
        bits.append(0.0)
    return bits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=os.path.join(DATA, "train.txt"))
    ap.add_argument("--test", default=os.path.join(DATA, "test.txt"))
    ap.add_argument("--kenlm", default=os.path.join(
        HERE, "models", "kenlm", "order5.bin"))
    ap.add_argument("--db", default=os.path.join(HERE, "models", "ngrams.db"))
    ap.add_argument("--max-order", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(RESULTS, "ppm_oov.json"))
    args = ap.parse_args()

    print("[load] train char tables ...", flush=True)
    flat, target_ok, _, seqs, chars, c2i = build_stream(args.train, args.max_order)
    tables = count_orders(flat, target_ok, args.max_order)
    V = len(chars) + 2

    print("[load] train word vocab ...", flush=True)
    con = sqlite3.connect(args.db)
    vocab = {r[0] for r in con.execute("SELECT w1 FROM n1")}
    con.close()

    print("[load] kenlm ...", flush=True)
    model = kenlm.Model(args.kenlm)

    lines = [ln for ln in open(args.test, encoding="utf-8").read().splitlines()
             if ln.strip()]
    n_tok = 0
    n_oov = 0
    word_bits = 0.0
    char_bits = 0.0
    examples = []
    t0 = __import__("time").time()

    for ln in lines:
        toks = ln.split()
        ids = [BOS] * args.max_order + [c2i.get(ch, UNK) for ch in ln] + [EOS]
        cbits = char_bits_for_line(tables, ids, args.max_order, V)
        # 词到字符的起点：按空格切分，token 之间恰好一个空格
        starts = []
        pos = args.max_order
        for t in toks:
            starts.append(pos)
            pos += len(t) + 1
        st = kenlm.State()          # null context，与 eval_ppl 的 bos=False 一致
        out = kenlm.State()
        for j, t in enumerate(toks):
            lp10 = model.BaseScore(st, t, out)
            st, out = out, st
            n_tok += 1
            if t not in vocab:
                n_oov += 1
                wb = -lp10 * math.log2(10)
                cb = sum(cbits[starts[j]:starts[j] + len(t)])
                word_bits += wb
                char_bits += cb
                if len(examples) < 20:
                    examples.append({"word": t, "word_bits": round(wb, 2),
                                     "char_bits": round(cb, 2),
                                     "delta": round(cb - wb, 2)})

    hidden = char_bits - word_bits
    N = n_tok + len(lines)
    res = {
        "n_tokens": n_tok,
        "n_sentences": len(lines),
        "n_oov": n_oov,
        "oov_rate": n_oov / n_tok,
        "oov_word_bits_total": word_bits,
        "oov_char_bits_total": char_bits,
        "hidden_bits_total": hidden,
        "hidden_bits_per_token": hidden / N,
        "ppl_inflation_if_added": 2 ** (hidden / N),
        "mean_word_bits": word_bits / max(1, n_oov),
        "mean_char_bits": char_bits / max(1, n_oov),
        "examples": examples,
        "seconds": round(__import__("time").time() - t0, 1),
    }
    json.dump(res, open(args.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    lines_out = [
        "# OOV 的隐藏比特（自动生成）\n",
        f"- 测试 token：{n_tok:,}；OOV：{n_oov:,}（{n_oov/n_tok*100:.2f}%）",
        f"- KenLM 5 阶对这些 OOV 记 `<unk>` 的总码长：**{word_bits:.0f} bits**"
        f"（平均 {word_bits/max(1,n_oov):.2f} bits/词）",
        f"- 字符 PPM 把同一批词逐个拼出的总码长：**{char_bits:.0f} bits**"
        f"（平均 {char_bits/max(1,n_oov):.2f} bits/词）",
        f"- 差值（`<unk>` 省掉的词身份比特）：**{hidden:.0f} bits**，"
        f"摊到全部 {N:,} 个预测位置 = **{hidden/N:.4f} bits/token**",
        f"- 若把这部分比特加回词级 PPL，PPL 会从 250.8 变为约 "
        f"**{250.8 * 2**(hidden/N):.1f}**（乘数 {2**(hidden/N):.3f}）",
        "\n## 示例\n",
        "| OOV 词 | 词级 `<unk>` bits | 字符 PPM bits | 差值 |",
        "|---|---:|---:|---:|",
    ]
    for e in examples:
        lines_out.append(f"| {e['word']} | {e['word_bits']:.2f} | "
                         f"{e['char_bits']:.2f} | {e['delta']:.2f} |")
    open(os.path.join(RESULTS, "ppm_oov_report.md"), "w",
         encoding="utf-8").write("\n".join(lines_out) + "\n")
    print("\n".join(lines_out))
    print("saved ->", args.out)


if __name__ == "__main__":
    main()
