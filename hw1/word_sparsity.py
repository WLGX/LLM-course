# -*- coding: utf-8 -*-
"""
词级 n-gram 的"回退需求"统计：测试集中，给定 n-1 个词的历史，
目标词在训练集 n 阶表中没出现过的比例。

用途：和字符 PPM 的"逃逸率"对照。字符 PPM 在 order 4 的逃逸率
（目标字符未在 4 字符上下文出现过）是 22.7%；这里给出词级同口径数字。

用法：
  python word_sparsity.py --db E:/LLM-course/hw1/models/ngrams.db
"""
import os
import sqlite3
import json
import argparse
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
RESULTS = os.path.join(HERE, "results")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=os.path.join(HERE, "models", "ngrams.db"))
    ap.add_argument("--test", default=os.path.join(DATA, "test.txt"))
    ap.add_argument("--orders", type=int, nargs="+", default=[2, 3, 4, 5])
    ap.add_argument("--out", default=os.path.join(RESULTS, "word_sparsity.json"))
    args = ap.parse_args()

    lines = [ln.split() for ln in open(args.test, encoding="utf-8").read().splitlines()
             if ln.strip()]
    con = sqlite3.connect(args.db)
    out = {"test_tokens": sum(len(t) for t in lines), "orders": []}

    for n in args.orders:
        t0 = time.time()
        # 收集所有"有完整 n-1 词历史"的 n-gram（去重后插入临时表）
        grams = set()
        n_pos = 0
        for toks in lines:
            for i in range(n - 1, len(toks)):
                grams.add(tuple(toks[i - n + 1:i + 1]))
                n_pos += 1
        cur = con.cursor()
        cur.execute("CREATE TEMP TABLE tmp ("
                    + ", ".join(f"w{i} TEXT" for i in range(1, n + 1)) + ")")
        cur.executemany("INSERT INTO tmp VALUES ("
                        + ", ".join("?" * n) + ")", grams)
        cols = ", ".join(f"w{i}" for i in range(1, n + 1))
        cond = " AND ".join(f"n{n}.w{i}=tmp.w{i}" for i in range(1, n + 1))
        n_seen = cur.execute(
            f"SELECT COUNT(*) FROM tmp JOIN n{n} ON {cond}").fetchone()[0]
        n_test = len(grams)
        cur.execute("DROP TABLE tmp")
        # token 加权：需要知道每个 n-gram 在测试中出现的次数
        from collections import Counter
        cnt = Counter()
        for toks in lines:
            for i in range(n - 1, len(toks)):
                cnt[tuple(toks[i - n + 1:i + 1])] += 1
        seen_set = set()
        # 再查一次，拿到命中的 n-gram 列表（数量不大，按批 IN 查询）
        # 为避免 SQL 变量上限，直接在 Python 里用临时表结果
        cur.execute("CREATE TEMP TABLE tmp2 ("
                    + ", ".join(f"w{i} TEXT" for i in range(1, n + 1)) + ")")
        cur.executemany("INSERT INTO tmp2 VALUES ("
                        + ", ".join("?" * n) + ")", cnt.keys())
        cond2 = " AND ".join(f"n{n}.w{i}=tmp2.w{i}" for i in range(1, n + 1))
        rows = cur.execute(f"SELECT {', '.join('tmp2.w%d' % i for i in range(1, n+1))} "
                           f"FROM tmp2 JOIN n{n} ON {cond2}").fetchall()
        for r in rows:
            seen_set.add(tuple(r))
        cur.execute("DROP TABLE tmp2")
        n_seen_tok = sum(c for g, c in cnt.items() if g in seen_set)
        out["orders"].append({
            "order": n,
            "context_len": n - 1,
            "n_positions": n_pos,
            "n_distinct_ngrams": n_test,
            "distinct_seen_rate": n_seen / max(1, n_test),
            "token_seen_rate": n_seen_tok / max(1, n_pos),
            "token_backoff_rate": 1 - n_seen_tok / max(1, n_pos),
            "seconds": round(time.time() - t0, 1),
        })
        print(f"order {n}: token backoff {(1-n_seen_tok/max(1,n_pos))*100:.2f}% "
              f"({n_seen_tok:,}/{n_pos:,}), distinct {n_seen}/{n_test}", flush=True)

    json.dump(out, open(args.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("saved ->", args.out)


if __name__ == "__main__":
    main()
