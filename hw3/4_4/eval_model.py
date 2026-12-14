# -*- coding: utf-8 -*-
"""
4.4 改进实验：用已训练模型（models/punct_best）评测任意测试集。
输出：macro-F1、逐类 P/R/F1/support、混淆矩阵（sklearn confusion_matrix，11x11）、
     以及"预测去向"统计（稀有类被预测成了什么）。
用法：
  python eval_model.py --test-file data_article/test.jsonl --out results/eval_article.json \
      [--limit N] [--batch 32]
"""
import argparse
import json
import os

import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForTokenClassification, AutoTokenizer
from sklearn.metrics import classification_report, f1_score, confusion_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "models", "punct_best")
DATA_DIR = os.path.join(HERE, "data")
MAX_CHARS = 128


class PunctDataset:
    def __init__(self, rows, tokenizer, vocab, max_chars=MAX_CHARS):
        self.rows, self.tok, self.vocab, self.max_chars = rows, tokenizer, vocab, max_chars

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        text = self.rows[i]["text"][: self.max_chars]
        labels = self.rows[i]["labels"].split()[: self.max_chars]
        enc = self.tok(text, add_special_tokens=True, return_offsets_mapping=True,
                       return_attention_mask=False, truncation=True, max_length=512)
        ids, offsets = enc["input_ids"], enc["offset_mapping"]
        tok_labels, prev_span = [], None
        for j, (s, e) in enumerate(offsets):
            if j == 0 or j == len(ids) - 1 or (s, e) == (0, 0):
                tok_labels.append(-100)
                prev_span = None
                continue
            if prev_span is not None and (s, e) == prev_span:
                tok_labels.append(-100)
                continue
            if s < len(labels):
                tok_labels.append(self.vocab[labels[s]])
            else:
                tok_labels.append(-100)
            prev_span = (s, e)
        return {"ids": torch.tensor(ids, dtype=torch.long),
                "labels": torch.tensor(tok_labels, dtype=torch.long)}


def collate(batch):
    ids = pad_sequence([b["ids"] for b in batch], batch_first=True, padding_value=0)
    labs = pad_sequence([b["labels"] for b in batch], batch_first=True, padding_value=-100)
    return ids, ids.ne(0), labs


def load_rows(path, limit=None):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--model-dir", default=MODEL_DIR,
                    help="模型目录（默认 models/punct_best；400 字重训用 models/punct400）")
    ap.add_argument("--max-chars", type=int, default=MAX_CHARS,
                    help="与训练/数据准备一致的块长（128 或 400）")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    with open(os.path.join(DATA_DIR, "label_vocab.json"), encoding="utf-8") as f:
        vocab = json.load(f)
    id2lab = {v: k for k, v in vocab.items()}
    n_labels = len(vocab)
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForTokenClassification.from_pretrained(args.model_dir).to(device).eval()

    rows = load_rows(args.test_file, args.limit)
    gold, pred = [], []
    with torch.no_grad():
        for start in range(0, len(rows), args.batch):
            ds = PunctDataset(rows[start:start + args.batch], tok, vocab,
                              max_chars=args.max_chars)
            ids, mask, labs = collate(list(ds))
            out = model(ids.to(device), attention_mask=mask.to(device))
            p = out.logits.argmax(-1)
            for b in range(ids.size(0)):
                for t in range(ids.size(1)):
                    if mask[b, t] and labs[b, t].item() != -100:
                        gold.append(labs[b, t].item())
                        pred.append(p[b, t].item())

    names = [id2lab[i] for i in range(n_labels)]
    macro = f1_score(gold, pred, labels=list(range(n_labels)), average="macro", zero_division=0)
    report = classification_report(gold, pred, labels=list(range(n_labels)),
                                   target_names=names, output_dict=True, zero_division=0)
    cm = confusion_matrix(gold, pred, labels=list(range(n_labels))).tolist()

    # 稀有类预测去向（gold=稀有类时，pred 的分布）
    rare = ["；", "！", "…", "\u201c", "\u201d"]
    flows = {}
    for g in rare:
        gi = vocab[g]
        cnt = {}
        for gg, pp in zip(gold, pred):
            if gg == gi:
                cnt[id2lab[pp]] = cnt.get(id2lab[pp], 0) + 1
        flows[g] = dict(sorted(cnt.items(), key=lambda kv: -kv[1]))

    out = {
        "test_file": args.test_file,
        "model_dir": args.model_dir,
        "n_rows": len(rows),
        "n_labeled_chars": len(gold),
        "max_chars": args.max_chars,
        "macro_f1": float(macro),
        "per_class": {k: {"precision": v["precision"], "recall": v["recall"],
                          "f1-score": v["f1-score"], "support": v["support"]}
                      for k, v in report.items() if isinstance(v, dict)},
        "confusion_matrix": cm,
        "confusion_labels": names,
        "rare_label_flows": flows,
        "gpu_max_mem_MB": round(torch.cuda.max_memory_allocated() / 2**20, 1)
        if device == "cuda" else None,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: out[k] for k in ("n_rows", "n_labeled_chars", "macro_f1",
                                          "per_class", "rare_label_flows")},
                     ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
