# -*- coding: utf-8 -*-
"""
词级 PPM（Method C / Witten-Bell 逃逸）实测：与 KenLM KN 的 PPL 直接对比。

把 7.6 的推论做成实验：同样的词 n-gram 计数（ngrams.db 的 n1..n5），
换成 PPM 的显式逃逸规则 P(w|h)=c/(N+D)、逃逸 D/(N+D)，逐级回退到
一元底座（add-one 平滑，OOV 记为 <unk> 词型），看 PPL 与 KN 差多少。

口径与 eval_ppl.py 对齐：bos=False（句首词只走一元底座），每句末尾
预测一次 </s>，N = 词数 + 句数。

用法：
  python word_ppm.py --db E:/LLM-course/hw1/models/ngrams.db
"""
import os
import json
import math
import time
import sqlite3
import argparse
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
RESULTS = os.path.join(HERE, "results")
MAX_CTX = 4   # 最高用 5-gram 证据（4 词上下文）


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=os.path.join(HERE, "models", "ngrams.db"))
    ap.add_argument("--test", default=os.path.join(DATA, "test.txt"))
    ap.add_argument("--out", default=os.path.join(RESULTS, "word_ppm.json"))
    args = ap.parse_args()

    con = sqlite3.connect(args.db)
    q = {
        1: "SELECT w2, c FROM n2 WHERE w1=?",
        2: "SELECT w3, c FROM n3 WHERE w1=? AND w2=?",
        3: "SELECT w4, c FROM n4 WHERE w1=? AND w2=? AND w3=?",
        4: "SELECT w5, c FROM n5 WHERE w1=? AND w2=? AND w3=? AND w4=?",
    }

    print("[load] unigram ...", flush=True)
    uni = dict(con.execute("SELECT w1, c FROM n1").fetchall())
    N1 = sum(uni.values())
    V = len(uni)
    base_denom = N1 + V + 1          # add-one + 一个 <unk> 词型

    lines = [ln.split() for ln in open(args.test, encoding="utf-8").read().splitlines()
             if ln.strip()]
    cache = {k: {} for k in range(1, MAX_CTX + 1)}

    def get_ctx(k, ctx):
        d = cache[k].get(ctx)
        if d is None:
            rows = con.execute(q[k], ctx).fetchall()
            d = dict(rows)
            cache[k][ctx] = d
        return d

    hits = Counter()
    esc = Counter()
    n_pos = 0
    total_logp = 0.0
    t0 = time.time()

    def score(w, hist):
        """返回 -log2 p 并统计命中/逃逸层级。"""
        nonlocal total_logp
        mult = 1.0
        p = None
        for k in range(min(MAX_CTX, len(hist)), 0, -1):
            d = get_ctx(k, tuple(hist[-k:]))
            if not d:
                esc[k] += 1                 # 上下文没见过，必然逃逸
                continue
            N = sum(d.values())
            D = len(d)
            c = d.get(w, 0)
            if c > 0:
                p = mult * c / (N + D)
                hits[k] += 1
                return -math.log2(p)
            esc[k] += 1
            mult *= D / (N + D)
        c0 = uni.get(w, 0)
        p = mult * (c0 + 1) / base_denom if w in uni else mult * 1.0 / base_denom
        hits[0] += 1
        return -math.log2(p)

    for toks in lines:
        for i, w in enumerate(toks):
            total_logp += score(w, toks[:i])
            n_pos += 1
        total_logp += score("</s>", toks)
        n_pos += 1
    con.close()

    ppl = 2 ** (total_logp / n_pos)
    tot_hit = sum(hits.values())
    out = {
        "n_positions": n_pos,
        "log2p_sum": total_logp,
        "ppl": ppl,
        "hits": dict(sorted(hits.items(), reverse=True)),
        "hits_pct": {str(k): v / n_pos for k, v in sorted(hits.items(), reverse=True)},
        "escape": dict(sorted(esc.items(), reverse=True)),
        "effective_order": sum(int(k) * v for k, v in hits.items()) / n_pos,
        "base": {"N1": N1, "V": V, "smoothing": "add-one unigram + <unk> type"},
        "method": "PPM Method C (Witten-Bell escape), no exclusion",
        "seconds": round(time.time() - t0, 1),
    }
    json.dump(out, open(args.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    # 与 KenLM KN 对照
    kn = None
    pj = json.load(open(os.path.join(RESULTS, "ppl.json"), encoding="utf-8"))
    for r in pj.get("orders", []):
        if r.get("order") == 5:
            kn = r["ppl"]

    rep = [
        "# 词级 PPM 实测（自动生成）\n",
        f"- 方法：PPM Method C（Witten-Bell 逃逸），最高 4 词上下文；"
        f"底座 add-one 一元 + `<unk>`；无 exclusion",
        f"- 测试：{n_pos:,} 个预测位置；PPL = **{ppl:.1f}**；"
        f"KenLM KN 5 阶 = {kn:.1f}",
        "\n## 命中/逃逸层级\n",
        "| 层级 | 次数 | 占比 |",
        "|---|---:|---:|",
    ]
    for k in sorted(hits, reverse=True):
        name = f"order {k}" if k > 0 else "order 0（一元底座）"
        rep.append(f"| {name} | {hits[k]:,} | {hits[k]/n_pos*100:.2f}% |")
    rep.append(f"\n加权有效阶数 = **{out['effective_order']:.2f}**；"
               f"训练/评测耗时 {out['seconds']}s")
    open(os.path.join(RESULTS, "word_ppm_report.md"), "w",
         encoding="utf-8").write("\n".join(rep) + "\n")
    print("\n".join(rep))
    print("saved ->", args.out)


if __name__ == "__main__":
    main()
