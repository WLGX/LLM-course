# -*- coding: utf-8 -*-
"""
OOV 分桶分析：10,447 个 OOV token 按启发式规则分类（数字/拉丁/符号/
疑似地名/疑似机构/短中文词/其他），看每一类被 `<unk>` 省掉多少身份比特。

复用 ppm_oov.py 的逐 token 词级与字符级码长。规则是显式的字符串匹配，
分类是"疑似"，仅用于回答"哪些 OOV 最贵"，不做任何语言学断言。

用法：
  python oov_buckets.py
输出：
  results/oov_buckets.json
  results/oov_buckets_report.md
"""
import os
import json
import math
import sqlite3
import argparse
import time
from collections import defaultdict, Counter

import kenlm

from ppm_char import (build_stream, count_orders, BOS, EOS, UNK,
                      HERE, DATA, RESULTS)
from ppm_oov import char_bits_for_line

DIGITS = set("0123456789０１２３４５６７８９０")
LATIN = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
SYMBOLS = set("·—–…《》〈〉（）()、。，；：？！％‰°′″±×÷%&+~＊＃′″■□▲△●○◆◇【】〔〕〖〗")
PLACE_SUFFIX = ("省", "市", "县", "区", "镇", "乡", "村", "州", "岛", "山", "河",
                "湖", "江", "海", "湾", "港", "路", "街", "桥", "园", "寺", "宫",
                "陵", "塔", "岭", "沟", "坝", "滩", "盆地", "平原", "自治区")
ORG_SUFFIX = ("公司", "集团", "银行", "大学", "学院", "医院", "委员会", "政府",
              "法院", "检察院", "代表处", "办事处", "协会", "联合会", "总公司",
              "总公司", "总队", "支队", "公社", "大队", "车间", "工厂", "商店",
              "宾馆", "饭店", "报社", "出版社", "电视台", "电台", "航空", "铁路",
              "部", "局", "厅", "处", "队", "社", "站", "厂", "矿", "场", "店",
              "馆", "所", "中心")


def bucket(word):
    """启发式分类，按优先级取第一个命中。"""
    if any(ch in DIGITS for ch in word):
        return "数字"
    if any(ch in LATIN for ch in word):
        return "拉丁字母"
    if any(ch in SYMBOLS for ch in word):
        return "符号/杂项"
    if word.endswith(PLACE_SUFFIX):
        return "疑似地名"
    if word.endswith(ORG_SUFFIX):
        return "疑似机构"
    if len(word) <= 3:
        return "短中文词（疑似人名/简称）"
    return "其他中文词"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=os.path.join(DATA, "train.txt"))
    ap.add_argument("--test", default=os.path.join(DATA, "test.txt"))
    ap.add_argument("--kenlm", default=os.path.join(
        HERE, "models", "kenlm", "order5.bin"))
    ap.add_argument("--db", default=os.path.join(HERE, "models", "ngrams.db"))
    ap.add_argument("--max-order", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(RESULTS, "oov_buckets.json"))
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

    print("[load] kenlm ...", flush=True)
    model = kenlm.Model(args.kenlm)

    lines = [ln for ln in open(args.test, encoding="utf-8").read().splitlines()
             if ln.strip()]
    agg = defaultdict(lambda: {"tokens": 0, "types": set(),
                               "word_bits": 0.0, "char_bits": 0.0})
    n_oov = 0
    word_bits = 0.0
    char_bits = 0.0

    for ln in lines:
        toks = ln.split()
        ids = [BOS] * args.max_order + [c2i.get(ch, UNK) for ch in ln] + [EOS]
        cbits = char_bits_for_line(tables, ids, args.max_order, V)
        starts = []
        pos = args.max_order
        for t in toks:
            starts.append(pos)
            pos += len(t) + 1
        st = kenlm.State()
        out = kenlm.State()
        for j, t in enumerate(toks):
            lp10 = model.BaseScore(st, t, out)
            st, out = out, st
            if t in vocab:
                continue
            n_oov += 1
            wb = -lp10 * math.log2(10)
            cb = sum(cbits[starts[j]:starts[j] + len(t)])
            word_bits += wb
            char_bits += cb
            b = agg[bucket(t)]
            b["tokens"] += 1
            b["types"].add(t)
            b["word_bits"] += wb
            b["char_bits"] += cb

    rows = []
    for name, b in agg.items():
        rows.append({
            "bucket": name,
            "tokens": b["tokens"],
            "types": len(b["types"]),
            "word_bits": b["word_bits"],
            "char_bits": b["char_bits"],
            "hidden_bits": b["char_bits"] - b["word_bits"],
        })
    rows.sort(key=lambda r: -r["hidden_bits"])
    hidden_total = char_bits - word_bits
    out = {
        "n_oov": n_oov,
        "word_bits_total": word_bits,
        "char_bits_total": char_bits,
        "hidden_bits_total": hidden_total,
        "buckets": rows,
        "rule": "显式字符串匹配启发式（数字>拉丁>符号>地名后缀>机构后缀>"
                "短中文<=3字>其他）；分类标签为'疑似'",
        "seconds": round(time.time() - t0, 1),
    }
    json.dump(out, open(args.out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    rep = [
        "# OOV 分桶分析（自动生成）\n",
        f"- OOV token 共 {n_oov:,}；`<unk>` 码长 {word_bits:,.0f} bits；"
        f"拼写码长 {char_bits:,.0f} bits；隐藏身份比特 **{hidden_total:,.0f}**",
        f"- 规则：数字 > 拉丁字母 > 符号 > 疑似地名（后缀） > 疑似机构（后缀）"
        f" > 短中文词（≤3 字） > 其他",
        "\n## 各桶统计（按隐藏比特降序）\n",
        "| 类别 | token | 词型 | `<unk>` bits | 拼写 bits | 隐藏 bits | 隐藏占比 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        rep.append(
            f"| {r['bucket']} | {r['tokens']:,} | {r['types']:,} | "
            f"{r['word_bits']:,.0f} | {r['char_bits']:,.0f} | "
            f"{r['hidden_bits']:,.0f} | {r['hidden_bits']/max(1e-9, hidden_total)*100:.1f}% |")
    open(os.path.join(RESULTS, "oov_buckets_report.md"), "w",
         encoding="utf-8").write("\n".join(rep) + "\n")
    print("\n".join(rep))
    print("saved ->", args.out)


if __name__ == "__main__":
    main()
