# -*- coding: utf-8 -*-
"""
词级 KenLM 的"隐式逃逸"分布：每个测试 token 实际在最高哪一阶被 KN 命中？

PPM 的逃逸是显式的（逐级乘逃逸概率）；KN 的 backoff/interpolation 是隐式的。
本脚本用"测试 n-gram 是否在训练 n 阶表中出现"近似"最高命中阶"，得到
与字符 PPM 的 resolved 分布可直接对照的词级分布。

用法：
  python word_resolution.py --db E:/LLM-course/hw1/models/ngrams.db
"""
import os
import sqlite3
import json
import argparse
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
RESULTS = os.path.join(HERE, "results")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=os.path.join(HERE, "models", "ngrams.db"))
    ap.add_argument("--test", default=os.path.join(DATA, "test.txt"))
    ap.add_argument("--max-order", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(RESULTS, "word_resolution.json"))
    args = ap.parse_args()

    lines = [ln.split() for ln in open(args.test, encoding="utf-8").read().splitlines()
             if ln.strip()]
    con = sqlite3.connect(args.db)
    seen = {}
    for n in range(2, args.max_order + 1):
        t0 = time.time()
        grams = set()
        for toks in lines:
            for i in range(n - 1, len(toks)):
                grams.add(tuple(toks[i - n + 1:i + 1]))
        cur = con.cursor()
        cur.execute("CREATE TEMP TABLE tmp ("
                    + ", ".join(f"w{i} TEXT" for i in range(1, n + 1)) + ")")
        cur.executemany("INSERT INTO tmp VALUES (" + ", ".join("?" * n) + ")",
                        grams)
        cols = ", ".join(f"tmp.w{i}" for i in range(1, n + 1))
        cond = " AND ".join(f"n{n}.w{i}=tmp.w{i}" for i in range(1, n + 1))
        rows = cur.execute(f"SELECT {cols} FROM tmp JOIN n{n} ON {cond}").fetchall()
        seen[n] = {tuple(r) for r in rows}
        cur.execute("DROP TABLE tmp")
        print(f"[order {n}] test n-grams {len(grams):,}, seen {len(seen[n]):,} "
              f"({time.time()-t0:.1f}s)", flush=True)

    res = Counter()
    res_full = Counter()
    n_tok = 0
    n_full = 0
    for toks in lines:
        for i in range(len(toks)):
            n_tok += 1
            top = min(args.max_order, i + 1)
            hit = None
            for n in range(top, 1, -1):
                if tuple(toks[i - n + 1:i + 1]) in seen[n]:
                    hit = n
                    break
            if hit is None:
                res[1] += 1
                if i >= args.max_order - 1:
                    res_full[1] += 1
            else:
                res[hit] += 1
                if i >= args.max_order - 1:
                    res_full[hit] += 1
            if i >= args.max_order - 1:
                n_full += 1

    out = {"n_tokens": n_tok,
           "resolution": dict(sorted(res.items(), reverse=True)),
           "resolution_pct": {str(k): v / n_tok for k, v in sorted(res.items(), reverse=True)},
           "n_tokens_full_context": n_full,
           "resolution_full_context": dict(sorted(res_full.items(), reverse=True)),
           "resolution_full_context_pct": {str(k): v / max(1, n_full)
                                           for k, v in sorted(res_full.items(), reverse=True)},
           "note": "n 阶命中 = 测试 n-gram 在训练 n 阶表中出现；未命中任何 n>=2 记 order 1；"
                   "full_context 仅统计前文至少 max_order-1 个词的 token"}
    json.dump(out, open(args.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    print("\n词级 resolved 分布（近似）")
    for k in sorted(res, reverse=True):
        name = f"order {k}" if k > 1 else "order 1（一元/未命中）"
        print(f"  {name}: {res[k]:,} ({res[k]/n_tok*100:.2f}%)")
    print(f"\n仅 full-context（前文 >= {args.max_order-1} 词，n={n_full:,}）")
    for k in sorted(res_full, reverse=True):
        name = f"order {k}" if k > 1 else "order 1（一元/未命中）"
        print(f"  {name}: {res_full[k]:,} ({res_full[k]/n_full*100:.2f}%)")
    print("saved ->", args.out)


if __name__ == "__main__":
    main()
