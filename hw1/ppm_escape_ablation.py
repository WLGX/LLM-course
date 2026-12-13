# -*- coding: utf-8 -*-
"""
PPM 逃逸估计器消融：同一批字符 n-gram 计数，四种逃逸概率口径 A/C/D/X，
看 bits/char 差多少。

四种口径（均无 exclusion，底座统一 order-0 均匀 1/V）：
  A  PPM-A（Cleary & Witten 1984）：P(s)=c/(N+1)，逃逸 1/(N+1)
  C  PPM-C / Witten-Bell：P(s)=c/(N+D)，逃逸 D/(N+D)（本作业 7.1 用的）
  D  PPM-D（Howard 1993，PPMd 的估计器）：P(s)=(2c-1)/(2N)，逃逸 D/(2N)
  X  Witten & Bell 1991（Mahoney《Data Compression Explained》记为
     Method X）：逃逸 n1/N（n1=上下文中频次为 1 的后继数）；n1=0 时
     按 XC 回退到 C（该书：XC 实测优于 C）

C 的口径必须与 ppm_char.py 的 bits/char 完全一致（回归校验）。

用法：
  python ppm_escape_ablation.py --max-order 4
输出：
  results/ppm_escape_ablation.json
  results/ppm_escape_ablation_report.md
"""
import os
import json
import math
import time
import argparse

import numpy as np

from ppm_char import build_stream, count_orders, HERE, DATA, RESULTS

METHODS = ["A", "C", "D", "X"]


def score_method(tables, test_seqs, max_order, V, method):
    """按给定逃逸口径对测试集逐字符评分，返回 bits/char 等。"""
    powA = [1]
    for _ in range(max_order + 1):
        powA.append(powA[-1] * 6000)
    n1_cache = {}
    total_bits = 0.0
    n_scored = 0
    for s in test_seqs:
        for i in range(max_order, len(s)):
            sym = s[i]
            c4 = 0
            for x in s[i - max_order:i]:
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
                if method == "X":
                    n1 = n1_cache.get((n, ctx))
                    if n1 is None:
                        n1 = int((counts[lo:hi] == 1).sum())
                        n1_cache[(n, ctx)] = n1
                    xc = (n1 == 0 or n1 == N)   # X 退化（全单例/无单例）→ XC 回退 C
                if c > 0:
                    if method == "A":
                        p = mult * c / (N + 1)
                    elif method == "C":
                        p = mult * c / (N + D)
                    elif method == "D":
                        p = mult * (2 * c - 1) / (2 * N)
                    else:  # X（XC：n1=0 或 n1=N 时回退 C）
                        p = (mult * c * (N - n1) / (N * N) if not xc
                             else mult * c / (N + D))
                    break
                # 逃逸
                if method == "A":
                    mult *= 1.0 / (N + 1)
                elif method == "C":
                    mult *= D / (N + D)
                elif method == "D":
                    mult *= D / (2 * N)
                else:
                    mult *= (n1 / N if not xc else D / (N + D))
            if p is None:
                p = mult / V
            total_bits += -math.log2(p)
            n_scored += 1
    bpc = total_bits / n_scored
    return {"n_scored": n_scored, "bits": total_bits,
            "bits_per_char": bpc, "ppl_char": 2 ** bpc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=os.path.join(DATA, "train.txt"))
    ap.add_argument("--test", default=os.path.join(DATA, "test.txt"))
    ap.add_argument("--max-order", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(
        RESULTS, "ppm_escape_ablation.json"))
    args = ap.parse_args()

    t0 = time.time()
    print("[load] train char tables ...", flush=True)
    flat, target_ok, _, seqs, chars, c2i = build_stream(args.train, args.max_order)
    tables = count_orders(flat, target_ok, args.max_order)
    V = len(chars) + 2
    _, _, _, test_seqs, _, _ = build_stream(args.test, args.max_order, c2i)

    res = {}
    for m in METHODS:
        t1 = time.time()
        r = score_method(tables, test_seqs, args.max_order, V, m)
        r["seconds"] = round(time.time() - t1, 1)
        res[m] = r
        print(f"[{m}] bits/char = {r['bits_per_char']:.4f}  "
              f"ppl = {r['ppl_char']:.2f}  ({r['seconds']}s)", flush=True)

    # 回归校验：C 必须与 ppm_char.json 一致
    ref = json.load(open(os.path.join(RESULTS, "ppm_char.json"),
                         encoding="utf-8"))
    ref_bpc = ref["ppm"]["bits_per_char"]
    c_bpc = res["C"]["bits_per_char"]
    assert abs(c_bpc - ref_bpc) < 1e-6, \
        f"C 口径与 ppm_char 不一致：{c_bpc} vs {ref_bpc}"
    print(f"[check] C reproduces ppm_char bits/char {ref_bpc:.4f} OK",
          flush=True)

    out = {
        "config": {"max_order": args.max_order,
                   "base": "order-0 uniform 1/V, no exclusion",
                   "methods": {
                       "A": "P(s)=c/(N+1), esc=1/(N+1) (Cleary & Witten 1984)",
                       "C": "P(s)=c/(N+D), esc=D/(N+D) (Witten-Bell)",
                       "D": "P(s)=(2c-1)/(2N), esc=D/(2N) (PPMd, Howard 1993)",
                       "X": "esc=n1/N, n1=0 或 n1=N 时回退 C (Witten & Bell 1991, XC)",
                   }},
        "results": res,
        "total_seconds": round(time.time() - t0, 1),
    }
    json.dump(out, open(args.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    rep = [
        "# PPM 逃逸估计器消融（自动生成）\n",
        "- 同一批字符 n-gram 计数、同样的无 exclusion 评分循环，"
        "只换逃逸概率口径；底座统一 order-0 均匀 1/V",
        "\n## bits/char 对比\n",
        "| 方法 | 逃逸概率 | 命中概率 | bits/char | 字符 PPL |",
        "|---|---|---|---:|---:|",
        "| A | 1/(N+1) | c/(N+1) |"
        f" **{res['A']['bits_per_char']:.4f}** | {res['A']['ppl_char']:.2f} |",
        "| C（本作业） | D/(N+D) | c/(N+D) |"
        f" **{res['C']['bits_per_char']:.4f}** | {res['C']['ppl_char']:.2f} |",
        "| D | D/(2N) | (2c−1)/(2N) |"
        f" **{res['D']['bits_per_char']:.4f}** | {res['D']['ppl_char']:.2f} |",
        "| X（XC 回退） | n1/N | c(N−n1)/N² |"
        f" **{res['X']['bits_per_char']:.4f}** | {res['X']['ppl_char']:.2f} |",
        "",
        f"- C 口径与 ppm_char.py 完全一致（回归校验通过，"
        f"bits/char = {c_bpc:.4f}）",
    ]
    open(os.path.join(RESULTS, "ppm_escape_ablation_report.md"), "w",
         encoding="utf-8").write("\n".join(rep) + "\n")
    print("\n".join(rep))
    print("saved ->", args.out)


if __name__ == "__main__":
    main()
