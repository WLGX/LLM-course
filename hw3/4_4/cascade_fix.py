# -*- coding: utf-8 -*-
"""
4.4 改进实验 Part 2：两阶段级联修复（真实运行）

诊断结论（来自 results/eval_article_test.json 的混淆去向）：
  稀有类(；！…)的漏检不是"看不见"，而是被高频同侪吞掉：；→，(326)   ！→。(86)   …→。(72)
  即模型学会了"断句"（boundary），但"定类"（type）被类不平衡压垮。

修复思路（级联）：
  A) 边界头（2 类：O / 标点）——只回答"这里该不该有标点"；
  B) 类型头（10 类标点）——只回答"该是哪个标点"，仅在金标有标点的位置训练，
     损失里 O 类质量被完全剥离，类型头不再与 91% 的 O 争夺容量。
  C) 对照：同样的冻结编码器 + 训练子集 + 轮数 + 学习率下训练单 11 类线性头，
     类权重对齐 v1 设置（clip[0.1,10] 且 O×0.5），确保增量完全来自"级联结构"。

评估：data_article/test.jsonl（文章级 disjoint 测试集，5,405 块）。
用法：
  python cascade_fix.py [--train-n 20000] [--epochs 2] [--batch 32] [--lr 1e-3]
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer
from sklearn.metrics import classification_report, f1_score

from eval_model import (PunctDataset, collate, load_rows,
                        HERE, MODEL_DIR, DATA_DIR)

N_LABELS = 11
D_MODEL = 768


def predict(rows, tok, vocab, b_head, t_head, c_head, device, batch=32):
    gold, b_pred, t_pred, c_pred, gold_pos = [], [], [], [], []
    for start in range(0, len(rows), batch):
        ds = PunctDataset(rows[start:start + batch], tok, vocab)
        ids, mask, labs = collate(list(ds))
        ids, mask = ids.to(device), mask.to(device)
        with torch.no_grad():
            feats = None
            for blk in range(0, ids.size(0), 16):
                out = enc(ids[blk:blk + 16], attention_mask=mask[blk:blk + 16])
                f = out.last_hidden_state
                feats = f if feats is None else torch.cat([feats, f], 0)
            b = b_head(feats).argmax(-1) if b_head is not None else None
            t = t_head(feats).argmax(-1) if t_head is not None else None
            c = c_head(feats).argmax(-1) if c_head is not None else None
        for i in range(ids.size(0)):
            for j in range(ids.size(1)):
                if mask[i, j] and labs[i, j].item() != -100:
                    g = labs[i, j].item()
                    gold.append(g)
                    if b is not None:
                        b_pred.append(b[i, j].item())
                        t_pred.append(t[i, j].item())
                    if c is not None:
                        c_pred.append(c[i, j].item())
    # 级联合成：边界 O → 0；边界标点 → 类型+1
    casc = [0 if bb == 0 else tt + 1 for bb, tt in zip(b_pred, t_pred)]
    return gold, casc, c_pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-n", type=int, default=20000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "cascade_results.json"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    global enc
    with open(os.path.join(DATA_DIR, "label_vocab.json"), encoding="utf-8") as f:
        vocab = json.load(f)
    id2lab = {v: k for k, v in vocab.items()}

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    full = AutoModelForTokenClassification.from_pretrained(MODEL_DIR)
    enc = full.bert
    for p in enc.parameters():
        p.requires_grad = False
    enc.to(device).eval()

    rows_all = load_rows(os.path.join(HERE, "data_article", "train.jsonl"))
    rows = random.sample(rows_all, args.train_n)
    print(f"train subset: {len(rows)} rows (sampled from {len(rows_all)})",
          flush=True)

    # 类计数 → 权重
    counts = np.zeros(N_LABELS)
    for r in rows:
        for l in r["labels"].split():
            if l in vocab:
                counts[vocab[l]] += 1
    cw = counts.sum() / (N_LABELS * counts)
    cw = np.clip(cw, 0.1, 10.0)
    cw[0] *= 0.5                                  # 对齐 v1：O×0.5
    cw_t = np.clip(counts[1:].sum() / (10 * counts[1:]), 0.1, 10.0)
    bw = np.array([counts[0], counts[1:].sum()])
    bw = np.clip(bw.sum() / (2 * bw), 0.1, 10.0)
    print("class counts:", dict(zip(id2lab.values(), counts.astype(int))),
          flush=True)

    b_head = torch.nn.Linear(D_MODEL, 2).to(device)
    t_head = torch.nn.Linear(D_MODEL, 10).to(device)
    c_head = torch.nn.Linear(D_MODEL, N_LABELS).to(device)

    heads = {
        "cascade": (b_head, torch.optim.AdamW(b_head.parameters(), lr=args.lr, weight_decay=1e-4), None),
        "type": (t_head, torch.optim.AdamW(t_head.parameters(), lr=args.lr, weight_decay=1e-4), None),
        "control": (c_head, torch.optim.AdamW(c_head.parameters(), lr=args.lr, weight_decay=1e-4), None),
    }
    # 损失函数（带 ignore_index=-100）
    def ce(weights):
        w = torch.tensor(weights, dtype=torch.float32, device=device)
        return torch.nn.CrossEntropyLoss(weight=w, ignore_index=-100)
    # 边界头：0=O / 1=标点；忽略 -100
    bw_t = torch.tensor(bw, dtype=torch.float32, device=device)
    heads["cascade"] = (b_head, heads["cascade"][1],
                        torch.nn.CrossEntropyLoss(weight=bw_t, ignore_index=-100))
    # 类型头：金标有标点的位置训练（label 0 → -100），目标 label-1
    cwt_t = torch.tensor(cw_t, dtype=torch.float32, device=device)
    heads["type"] = (t_head, heads["type"][1],
                     torch.nn.CrossEntropyLoss(weight=cwt_t, ignore_index=-100))
    heads["control"] = (c_head, heads["control"][1], ce(cw))

    t0 = time.time()
    for ep in range(args.epochs):
        ep0 = time.time()
        order = list(range(len(rows)))
        random.shuffle(order)
        n_steps = 0
        for start in range(0, len(order), args.batch):
            idx = order[start:start + args.batch]
            ds = PunctDataset([rows[i] for i in idx], tok, vocab)
            ids, mask, labs = collate(list(ds))
            ids, mask, labs = ids.to(device), mask.to(device), labs.to(device)
            with torch.no_grad():
                feats = None
                for blk in range(0, ids.size(0), 16):
                    out = enc(ids[blk:blk + 16], attention_mask=mask[blk:blk + 16])
                    f = out.last_hidden_state
                    feats = f if feats is None else torch.cat([feats, f], 0)
            flat = feats.reshape(-1, feats.size(-1))
            glab = labs.reshape(-1)
            # 级联两个头联合训练：边界 CE + 类型 CE（类型只在金标标点处）
            for name in ("cascade", "type"):
                module, opt, lfn = heads[name]
                opt.zero_grad()
                logits = module(feats).reshape(-1, module.out_features)
                target = glab if name == "cascade" else glab - 1
                if name == "cascade":
                    target = (glab != 0).long()
                    target[glab == -100] = -100
                if name == "type":
                    target = glab - 1
                    target[glab <= 0] = -100
                loss = lfn(logits, target)
                loss.backward()
                opt.step()
            c_head_op, c_opt, c_lfn = heads["control"]
            c_opt.zero_grad()
            clog = c_head_op(feats).reshape(-1, N_LABELS)
            loss = c_lfn(clog, glab)
            loss.backward()
            c_opt.step()
            n_steps += 1
        print(f"epoch {ep} done in {time.time()-ep0:.0f}s "
              f"(total {time.time()-t0:.0f}s, {n_steps} steps)", flush=True)

    # 评估
    test_rows = load_rows(os.path.join(HERE, "data_article", "test.jsonl"))
    gold, casc, cpred = predict(test_rows, tok, vocab, b_head, t_head,
                                c_head, device, batch=args.batch)
    names = [id2lab[i] for i in range(N_LABELS)]

    def report(g, p):
        return {
            "macro_f1": f1_score(g, p, labels=list(range(N_LABELS)),
                                 average="macro", zero_division=0),
            "per_class": {k: {"precision": v["precision"], "recall": v["recall"],
                              "f1-score": v["f1-score"], "support": v["support"]}
                          for k, v in
                          classification_report(g, p, labels=list(range(N_LABELS)),
                                                target_names=names, output_dict=True,
                                                zero_division=0).items()
                          if isinstance(v, dict)},
        }

    r_casc = report(gold, casc)
    r_ctrl = report(gold, cpred)
    # 边界/类型分解诊断
    gold_bound = [1 if g != 0 else 0 for g in gold]
    casc_bound = [1 if c != 0 else 0 for c in casc]
    ctrl_bound = [1 if c != 0 else 0 for c in cpred]
    gold_punct_pos = [i for i, g in enumerate(gold) if g != 0]
    out = {
        "setup": {"train_n": args.train_n, "epochs": args.epochs,
                  "batch": args.batch, "lr": args.lr, "seed": args.seed,
                  "frozen_encoder": "bert-base-chinese (models/punct_best)",
                  "heads": "cascade: 2-class boundary + 10-class type; control: 11-class linear",
                  "test": "data_article/test.jsonl (article-disjoint)"},
        "class_counts_train_subset": {id2lab[i]: int(counts[i])
                                      for i in range(N_LABELS)},
        "cascade": r_casc,
        "control_11class": r_ctrl,
        "boundary_f1": {
            "cascade": f1_score(gold_bound, casc_bound, average="macro"),
            "control": f1_score(gold_bound, ctrl_bound, average="macro"),
        },
        "baseline_full_model_macro_f1": 0.5844,  # results/eval_article_test.json
        "note": "边界F1=标点/非标点二分类 macro-F1；类型头仅在金标标点位置训练，"
                "把 O 类质量从类型决策中剥离",
    }
    if gold_punct_pos:
        gold_t = [gold[i] - 1 for i in gold_punct_pos]
        casc_t = [casc[i] - 1 for i in gold_punct_pos]
        out["type_acc_on_gold_punct_pos"] = {
            "cascade": sum(1 for a, b in zip(gold_t, casc_t) if a == b) / len(gold_t),
            "control": sum(1 for a, b in zip(gold_t,
                              [cpred[i] - 1 for i in gold_punct_pos]) if a == b) / len(gold_t),
        }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({"cascade_macro": r_casc["macro_f1"],
                      "control_macro": r_ctrl["macro_f1"],
                      "boundary_f1": out["boundary_f1"],
                      "type_acc_gold_pos": out.get("type_acc_on_gold_punct_pos")},
                     ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
