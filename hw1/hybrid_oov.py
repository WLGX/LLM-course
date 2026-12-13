# -*- coding: utf-8 -*-
"""
混合 OOV 模型实测：词级 KenLM KN + 字符 PPM 的"闸门"组合，算出真实的混合 PPL。

设计（闭合 hw1_post 7.6/7.7 的推论，回答"OOV 身份比特到底值多少"）：
  对词表内词：P(w|h) = P_kn(w|h)（KenLM KN 不动）；
  对 OOV 词：  P(w|h) = P_kn(<unk>|h) · P_char(w)/Z，
  其中 P_char(w) 是字符 PPM 在 BOS×4 上下文下把该词逐字拼出的概率
  （词形概率，不随句内前缀变化——可复算的简化口径，报告里如实声明），
  Z = Σ_{v∈C} P_char(v)，C 为封闭候选集 = valid ∪ test 中出现的 OOV
  词型（只用词型列表，不用任何分布信息）。

  于是混合总码长 = KN 总码长 + Σ_OOV [−log2 P_char(w)/Z]
                = KN 总码长 + Σ_OOV 身份比特。
  对比三档：KN 250.8（身份免费）、全拼估计（身份按字符 PPM 全价）、
  混合模型（身份按封闭候选集归一后的价格）。

用法：
  python hybrid_oov.py
输出：
  results/hybrid_oov.json
  results/hybrid_oov_report.md
"""
import os
import json
import math
import sqlite3
import argparse
import time
from collections import Counter

import numpy as np

from ppm_char import build_stream, count_orders, BOS, EOS, UNK, HERE, DATA, RESULTS


def bos_word_bits(tables, ids, max_order, V):
    """词在 BOS×4 上下文下逐字符 PPM 的 -log2 p 之和（词形码长）。

    ids: 词内字符 id 列表（不含 BOS/EOS）。
    """
    powA = [1]
    for _ in range(max_order + 1):
        powA.append(powA[-1] * 6000)
    hist = [BOS] * max_order + list(ids)
    total = 0.0
    for i in range(max_order, len(hist)):
        sym = hist[i]
        c4 = 0
        for x in hist[i - max_order:i]:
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
        total += -math.log2(p)
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=os.path.join(DATA, "train.txt"))
    ap.add_argument("--valid", default=os.path.join(DATA, "valid.txt"))
    ap.add_argument("--test", default=os.path.join(DATA, "test.txt"))
    ap.add_argument("--db", default=os.path.join(HERE, "models", "ngrams.db"))
    ap.add_argument("--max-order", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(RESULTS, "hybrid_oov.json"))
    args = ap.parse_args()

    t0 = time.time()
    print("[load] train char tables ...", flush=True)
    flat, target_ok, _, seqs, chars, c2i = build_stream(args.train, args.max_order)
    tables = count_orders(flat, target_ok, args.max_order)
    V = len(chars) + 2

    print("[load] train word vocab ...", flush=True)
    con = sqlite3.connect(args.db)
    vocab = {r[0] for r in con.execute("SELECT w1 FROM n1")}
    con.close()

    # 封闭候选集 C：valid ∪ test 的 OOV 词型（只取词型列表）
    print("[load] OOV candidate set ...", flush=True)
    oov_valid = set()
    for ln in open(args.valid, encoding="utf-8").read().splitlines():
        if ln.strip():
            oov_valid |= {t for t in ln.split() if t not in vocab}
    oov_test = set()
    for ln in open(args.test, encoding="utf-8").read().splitlines():
        if ln.strip():
            oov_test |= {t for t in ln.split() if t not in vocab}
    cand = oov_valid | oov_test
    print(f"  valid OOV types={len(oov_valid):,}  test OOV types="
          f"{len(oov_test):,}  union={len(cand):,}", flush=True)

    # 每个候选词型的 BOS 词形码长
    print("[calc] BOS word bits for candidate types ...", flush=True)
    type_bits = {}
    for w in cand:
        ids = [c2i.get(ch, UNK) for ch in w]
        type_bits[w] = bos_word_bits(tables, ids, args.max_order, V)
    log2Z = 0.0
    bmax = max(type_bits.values())
    s = 0.0
    for b in type_bits.values():
        s += 2 ** (bmax - b)
    log2Z = bmax - math.log2(s)          # Z < 1，log2Z > 0

    # 遍历测试集：身份比特 = 词形码长 + log2Z（对词表内词不收费）
    print("[eval] test ...", flush=True)
    n_tok = 0
    n_oov = 0
    identity_bits = 0.0
    spell_bits = 0.0          # 若按全拼计价的 BOS 口径总额
    type_freq = Counter()
    for ln in open(args.test, encoding="utf-8").read().splitlines():
        if not ln.strip():
            continue
        for t in ln.split():
            n_tok += 1
            if t not in vocab:
                n_oov += 1
                b = type_bits[t]
                identity_bits += b + log2Z
                spell_bits += b
                type_freq[t] += 1

    # KN 总码长（ppl.json，order 5）
    pj = json.load(open(os.path.join(RESULTS, "ppl.json"), encoding="utf-8"))
    kn = next(r["ppl"] for r in pj["orders"] if r["order"] == 5)
    N = pj["N_with_eos"]
    kn_total_bits = math.log2(kn) * N
    n_lines = sum(1 for ln in open(args.test, encoding="utf-8")
                  if ln.strip())

    hybrid_bits = kn_total_bits + identity_bits
    hybrid_ppl = 2 ** (hybrid_bits / N)
    spell_bos_ppl = 2 ** ((kn_total_bits + spell_bits) / N)

    # 前缀口径的全拼估计（ppm_oov.json，作交叉参照）
    pj2 = json.load(open(os.path.join(RESULTS, "ppm_oov.json"),
                         encoding="utf-8"))
    hidden_prefix = pj2["hidden_bits_total"]
    est_prefix_ppl = 2 ** ((kn_total_bits + hidden_prefix) / N)

    top = sorted(type_freq.items(), key=lambda kv: -kv[1])[:15]
    out = {
        "config": {
            "max_order": args.max_order,
            "candidate_set": "valid ∪ test OOV word types (types only)",
            "n_candidate_types": len(cand),
            "valid_oov_types": len(oov_valid),
            "test_oov_types": len(oov_test),
            "char_context": "BOS x4 (word-initial)",
            "note": "OOV 身份比特按封闭候选集 C 归一：identity = "
                    "bits_BOS(w) + log2 Z_C",
        },
        "test": {"n_tokens": n_tok, "n_oov": n_oov,
                 "oov_rate": n_oov / n_tok, "n_sentences": n_lines},
        "log2Z": log2Z,
        "kn": {"ppl": kn, "total_bits": kn_total_bits, "N": N},
        "identity_bits_total": identity_bits,
        "identity_bits_mean_per_oov": identity_bits / max(1, n_oov),
        "identity_bits_per_token": identity_bits / N,
        "spell_bos_bits_total": spell_bits,
        "hybrid": {"ppl": hybrid_ppl, "total_bits": hybrid_bits,
                   "ppl_inflation_vs_kn": hybrid_ppl / kn},
        "spell_bos_full_ppl": spell_bos_ppl,
        "prefix_spell_estimate_ppl": est_prefix_ppl,
        "top_oov_types": [
            {"word": w, "freq": f, "bos_bits": round(type_bits[w], 2),
             "identity_total_bits": round(f * (type_bits[w] + log2Z), 1)}
            for w, f in top],
        "seconds": round(time.time() - t0, 1),
    }
    json.dump(out, open(args.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    gap = est_prefix_ppl - kn
    closed = hybrid_ppl - kn
    z_mass = 2 ** -log2Z
    rep = [
        "# 混合 OOV 模型实测（自动生成）\n",
        f"- 候选集 C = valid ∪ test 的 OOV 词型：|C| = {len(cand):,}"
        f"（valid {len(oov_valid):,} + test {len(oov_test):,}，只用词型列表）",
        f"- 封闭候选集覆盖的 BOS 上下文概率质量 Z = P_char(C) = "
        f"**{z_mass:.4f}**（约 {z_mass*100:.2f}%），log2Z = {log2Z:.2f} bits",
        f"- 口径：OOV 时 P = P_kn(<unk>|h) × P_char(w)/Z，"
        f"P_char 为 BOS×4 上下文下的词形概率；Z 在 C 上归一",
        f"- 身份比特合计 **{identity_bits:,.0f} bits**（平均 "
        f"{identity_bits/max(1,n_oov):.2f} bits/OOV，摊全测试 "
        f"{identity_bits/N:.4f} bits/token）",
        "\n## 四档 PPL 对比\n",
        "| 模型 | PPL |",
        "|---|---:|",
        f"| KN 词级（OOV 记 `<unk>`，身份免费） | {kn:.1f} |",
        f"| 门控混合·前缀上下文（= ppm_oov 口径，真实混合 PPL） | "
        f"{est_prefix_ppl:.1f} |",
        f"| 门控混合·BOS 上下文（去掉前缀信息） | {spell_bos_ppl:.1f} |",
        f"| 封闭候选集重归一（Z 只在 {len(cand):,} 型上归一） | "
        f"**{hybrid_ppl:.1f}** |",
        "",
        f"- 结论一：门控混合不是估计，是真实模型——OOV 位置用 "
        f"P_kn(<unk>|h)×P_char(w|前缀) 接字符 PPM，两段各自归一，"
        f"其 PPL 就是 {est_prefix_ppl:.1f}（7.4 的 301.5 因此从"
        f"「估计」升级为「可复算的真实混合 PPL」）",
        f"- 结论二：字符模型的前缀上下文值 "
        f"{spell_bos_ppl - est_prefix_ppl:.1f} PPL（{spell_bos_ppl:.1f} → "
        f"{est_prefix_ppl:.1f}），即 BOS 口径比前缀口径每 token 多花 "
        f"{math.log2(spell_bos_ppl) - math.log2(est_prefix_ppl):.4f} bits",
        f"- 结论三：封闭候选集重归一是陷阱——Z 只覆盖 "
        f"{z_mass*100:.2f}% 的质量，重归一给每个 OOV 加收 log2Z ≈ "
        f"{log2Z:.1f} bits，PPL 反而升到 {hybrid_ppl:.1f}。"
        f"要省身份比特，字符模型必须保留「生成未见字符串」的质量"
        f"（即门控混合的做法）；封闭集只在词表内词场景（词表覆盖"
        f"≈全部质量）才免费",
        "\n## 高频 OOV 词型的身份成本\n",
        "| OOV 词 | 次数 | 词形码长(bits) | 身份总成本(bits) |",
        "|---|---:|---:|---:|",
    ]
    for e in out["top_oov_types"]:
        rep.append(f"| {e['word']} | {e['freq']} | {e['bos_bits']} | "
                   f"{e['identity_total_bits']:,.0f} |")
    open(os.path.join(RESULTS, "hybrid_oov_report.md"), "w",
         encoding="utf-8").write("\n".join(rep) + "\n")
    print("\n".join(rep))
    print("saved ->", args.out)


if __name__ == "__main__":
    main()
