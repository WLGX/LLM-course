# -*- coding: utf-8 -*-
"""
4.4 改进实验之数据准备 v2（真实运行，用于"继续改进"帖）

与 data_prep.py 的区别：
  1) 支持 --split-mode article：按"文章"（行首编号前 3 段：日期-版面-文章号）划分
     train/valid/test，同一篇文章的全部块只进一个集合——用于量化原"块级随机划分"
     的泄漏；
  2) 支持 --split-mode block：与 v1 相同的块级随机划分（复现对照）；
  3) 支持 --max-chars 400：生成 400 字块，用于"窗口长度与训练分布匹配"的重训实验。

输出目录：data_article/（article 模式）或 data_block400/ 等，不覆盖 v1 的 data/。
标签词表沿用 data/label_vocab.json（不重建），保证与已训练模型标签对齐。
"""
import argparse
import json
import os
import random
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(HERE, "..", "..", "1998-上半年-带音(1)", "1998-上半年-带音")
DATA_V1 = os.path.join(HERE, "data")

PUNCT = set("，。、？！：；\u201c\u201d\u2018\u2019…")
END_PUNCT = set("。？！…")
RQUOTE = set("\u201d\u2019\"'")
LQUOTE = set("\u201c\u2018")


def fw2hw(ch):
    o = ord(ch)
    if o == 0x3000:
        return " "
    if 0xFF10 <= o <= 0xFF19 or 0xFF21 <= o <= 0xFF3A or 0xFF41 <= o <= 0xFF5A:
        return chr(o - 0xFEE0)
    return ch


def normalize(s):
    import re
    s = re.sub(r"[{\[][^{}\[\]]*[}\]]", "", s)
    s = s.replace("\u3013", "")
    return "".join(fw2hw(c) for c in s)


def merge_quote(w):
    if w in RQUOTE:
        return "\u201d"
    if w in LQUOTE:
        return "\u201c"
    return w


def label_line(seg_words):
    chars, labels = [], []
    for w in seg_words.split():
        if w and all(c in PUNCT for c in w):
            if labels and labels[-1] == "O":
                labels[-1] = merge_quote(w[0])
        else:
            for c in w:
                if c in PUNCT:
                    if c in "\u2018\u2019" and any(x.isalnum() for x in w):
                        chars.append(c)
                        labels.append("O")
                    elif labels and labels[-1] == "O":
                        labels[-1] = merge_quote(c)
                else:
                    chars.append(c)
                    labels.append("O")
    return chars, labels


def chunk_stream(chars, labels, max_chars, min_chars=32):
    chunks = []
    cut_oversize = 0
    buf_c, buf_l = [], []

    def emit():
        nonlocal buf_c, buf_l
        if len(buf_c) >= min_chars:
            chunks.append(("".join(buf_c[:max_chars]), " ".join(buf_l[:max_chars])))
        buf_c, buf_l = [], []

    for c, l in zip(chars, labels):
        buf_c.append(c)
        buf_l.append(l)
        if l in END_PUNCT:
            if len(buf_c) >= max_chars:
                cut_oversize += 1
                emit()
        elif len(buf_c) >= max_chars:
            cut_oversize += 1
            emit()
    if buf_c:
        emit()
    return chunks, cut_oversize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-mode", choices=["article", "block"], default="article")
    ap.add_argument("--max-chars", type=int, default=128)
    ap.add_argument("--out-dir", type=str, default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.out_dir is None:
        args.out_dir = os.path.join(
            HERE, "data_article" if args.split_mode == "article" else
            ("data_block400" if args.max_chars == 400 else "data_block"))
    os.makedirs(args.out_dir, exist_ok=True)

    random.seed(args.seed)
    files = sorted(f for f in os.listdir(SRC_DIR) if f.endswith(".txt"))
    print("files:", files, flush=True)

    # 收集 (article_id, chunk) ；article_id = 行首编号前 3 段（日期-版面-文章号）
    articles = {}   # article_id -> list of (text, labels)
    article_order = []
    total_lines = total_chars = cut_oversize = 0
    for fn in files:
        with open(os.path.join(SRC_DIR, fn), encoding="gb18030", errors="replace") as f:
            for line in f:
                line = line.rstrip("\n")
                total_lines += 1
                if not line.strip():
                    continue
                parts = line.split(" ", 1)
                if len(parts) != 2:
                    continue
                aid = "-".join(parts[0].split("-")[:3])
                seg = normalize(parts[1])
                chars, labels = label_line(seg)
                total_chars += len(chars)
                cs, cut = chunk_stream(chars, labels, args.max_chars)
                if not cs:
                    continue
                if aid not in articles:
                    articles[aid] = []
                    article_order.append(aid)
                articles[aid].extend(cs)
                cut_oversize += cut

    if args.split_mode == "article":
        random.shuffle(article_order)
        n = len(article_order)
        n_train = int(n * 0.9)
        n_valid = int(n * 0.05)
        split_articles = {
            "train": article_order[:n_train],
            "valid": article_order[n_train:n_train + n_valid],
            "test": article_order[n_train + n_valid:],
        }
        # 块序：各集合内部按文章顺序排列（每篇文章内保持语料段落顺序）
        splits = {
            k: [c for aid in v for c in articles[aid]]
            for k, v in split_articles.items()
        }
    else:
        all_chunks = [c for aid in article_order for c in articles[aid]]
        random.shuffle(all_chunks)
        n = len(all_chunks)
        n_train = int(n * 0.9)
        n_valid = int(n * 0.05)
        splits = {
            "train": all_chunks[:n_train],
            "valid": all_chunks[n_train:n_train + n_valid],
            "test": all_chunks[n_train + n_valid:],
        }

    # 沿用 v1 词表（与已训练模型对齐）
    with open(os.path.join(DATA_V1, "label_vocab.json"), encoding="utf-8") as f:
        vocab = json.load(f)

    label_counter = Counter()
    stats = {"split_mode": args.split_mode, "max_chars": args.max_chars,
             "n_articles_total": len(article_order),
             "n_articles": {k: len(v) for k, v in split_articles.items()}
             if args.split_mode == "article" else None,
             "chunks": {}, "lines_read": total_lines, "total_chars": total_chars,
             "cut_oversize_sentences": cut_oversize, "label_counts": {}}
    for name, cs in splits.items():
        with open(os.path.join(args.out_dir, name + ".jsonl"), "w", encoding="utf-8") as f:
            for text, labels in cs:
                label_counter.update(labels.split())
                f.write(json.dumps({"text": text, "labels": labels}, ensure_ascii=False) + "\n")
        stats["chunks"][name] = len(cs)

    # 泄漏量化：精确复刻 v1 的块级随机划分（同块序 + random.seed(42) + shuffle + 90/5/5），
    # 统计"测试块中与训练集共享文章"的比例（v1 原实验的划分泄漏直接度量）。
    all_chunks = [c for aid in article_order for c in articles[aid]]
    shuffled = list(all_chunks)
    rng = random.Random(42)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_tr = int(n * 0.9)
    n_va = int(n * 0.05)
    v1_train_chunks = shuffled[:n_tr]
    v1_test_chunks = shuffled[n_tr + n_va:]
    # 块 -> 文章
    chunk_aid = {}
    for aid in article_order:
        for c in articles[aid]:
            chunk_aid[id(c)] = aid
    train_aids = set(chunk_aid[id(c)] for c in v1_train_chunks)
    test_chunk_ids = [id(c) for c in v1_test_chunks]
    n_test = len(test_chunk_ids)
    n_overlap = sum(1 for cid in test_chunk_ids if chunk_aid[cid] in train_aids)
    stats["v1_block_split_leakage"] = {
        "note": "精确复刻 v1 的块级随机划分（seed 42、同块序），统计测试块与训练块共享文章的比例",
        "v1_train_chunks": n_tr, "v1_test_chunks": n_test,
        "test_chunks_sharing_article_with_train": n_overlap,
        "overlap_rate": round(n_overlap / max(n_test, 1), 4),
    }
    if args.split_mode == "article":
        stats["cross_split_article_check"] = "同一文章全部块仅在一个集合"
    stats["label_counts"] = dict(label_counter.most_common())
    with open(os.path.join(args.out_dir, "prep_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=1)
    print(json.dumps(stats, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
