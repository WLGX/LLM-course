# -*- coding: utf-8 -*-
"""
4.4 改进实验 Part 3：400 字窗口重训（真实运行）

动机：v1 模型在 128 字块上训练，推理时整篇文章被切成 128 字窗口，模型从未见过
跨窗口的长程语境。Part 3 用 data_block400（400 字块、文章级划分）重训，量化
"训练窗口与推理分布匹配"的收益：长程语境（如长引文、反问句）对稀有类
（！？；…）的判别是否有帮助。

与 train_bert.py（v1 复现，保持不变）的区别：
  - DATA_DIR → data_block400（文章级 disjoint 划分，泄漏率 94.05% 对照见 prep_stats）
  - MAX_CHARS = 400；模型输出 → models/punct400
  - 预算对齐：v1 为 5000 步 × batch16 × 128 字 ≈ 10.24M 字；
    本实验 6400 步 × batch4 × 400 字 = 10.24M 字（同总字面 token 预算）
  - 其余超参（lr 3e-5、warmup 0.1、类权重 clip[0.1,10]+O×0.5、seed 42）与 v1 一致

用法：
  python train_bert400.py --epochs 1 --batch 4 --train-limit 25600 --lr 3e-5
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForTokenClassification, AutoTokenizer
from sklearn.metrics import classification_report, f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data_block400")
OUT_MODEL = os.path.join(HERE, "models", "punct400")
OUT_RES = os.path.join(HERE, "results")
MODEL_NAME = "google-bert/bert-base-chinese"
MAX_CHARS = 400  # 与 data_block400 的块长一致；400 字 BERT 约 400–450 token < 512


def seed_all(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class PunctDataset(Dataset):
    def __init__(self, rows, tokenizer, vocab, max_chars=MAX_CHARS):
        self.rows = rows
        self.tok = tokenizer
        self.vocab = vocab
        self.max_chars = max_chars

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        text = self.rows[i]["text"][: self.max_chars]
        labels = self.rows[i]["labels"].split()[: self.max_chars]
        enc = self.tok(
            text,
            add_special_tokens=True,
            return_offsets_mapping=True,
            return_attention_mask=False,
        )
        ids = enc["input_ids"]
        offsets = enc["offset_mapping"]
        tok_labels = []
        prev_span = None
        for j, (s, e) in enumerate(offsets):
            if j == 0 or j == len(ids) - 1 or (s, e) == (0, 0):
                tok_labels.append(-100)
                prev_span = None
                continue
            if prev_span is not None and (s, e) == prev_span:
                tok_labels.append(-100)
                continue
            tok_labels.append(self.vocab[labels[s]])
            prev_span = (s, e)
        return {"ids": torch.tensor(ids, dtype=torch.long),
                "labels": torch.tensor(tok_labels, dtype=torch.long)}


def collate(batch):
    ids = pad_sequence([b["ids"] for b in batch], batch_first=True, padding_value=0)
    labs = pad_sequence([b["labels"] for b in batch], batch_first=True, padding_value=-100)
    mask = ids.ne(0)
    return ids, mask, labs


def load_rows(path, limit=None):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def compute_metrics(tok, model, rows, vocab, device, batch_size=16):
    model.eval()
    gold, pred = [], []
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            ds = PunctDataset(rows[start:start + batch_size], tok, vocab)
            ids, mask, labs = collate(list(ds))
            out = model(ids.to(device), attention_mask=mask.to(device))
            p = out.logits.argmax(-1)
            for b in range(ids.size(0)):
                for t in range(ids.size(1)):
                    if mask[b, t] and labs[b, t].item() != -100:
                        gold.append(labs[b, t].item())
                        pred.append(p[b, t].item())
    id2lab = {v: k for k, v in vocab.items()}
    labels = list(range(len(vocab)))
    names = [id2lab[i] for i in labels]
    report = classification_report(gold, pred, labels=labels, target_names=names,
                                   output_dict=True, zero_division=0)
    macro = f1_score(gold, pred, labels=labels, average="macro", zero_division=0)
    return report, macro, gold, pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--train-limit", type=int, default=25600)
    ap.add_argument("--valid-limit", type=int, default=800)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-batch", type=int, default=8)
    ap.add_argument("--ckpt-every", type=int, default=400,
                    help="每多少步保存断点（models/punct400/ckpt.pt）；0=关闭")
    ap.add_argument("--no-resume", action="store_true", help="忽略已有断点，从头训练")
    args = ap.parse_args()

    seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, "MAX_CHARS:", MAX_CHARS, flush=True)

    with open(os.path.join(HERE, "data", "label_vocab.json"), encoding="utf-8") as f:
        vocab = json.load(f)
    n_labels = len(vocab)
    print("labels:", vocab, flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_NAME, num_labels=n_labels, id2label={v: k for k, v in vocab.items()},
        label2id=vocab)
    model.to(device)

    train_rows = load_rows(os.path.join(DATA_DIR, "train.jsonl"), args.train_limit)
    valid_rows = load_rows(os.path.join(DATA_DIR, "valid.jsonl"), args.valid_limit)
    print(f"train={len(train_rows)} valid={len(valid_rows)}", flush=True)

    train_ds = PunctDataset(train_rows, tok, vocab)
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, collate_fn=collate,
                          num_workers=0, drop_last=True)

    # 类权重：对 25.6k 行做一次全量分词要 ~8 分钟，缓存之（崩溃重启时省时）
    cw_cache = os.path.join(OUT_RES, "class_weights_400.json")
    if os.path.exists(cw_cache):
        with open(cw_cache, encoding="utf-8") as f:
            cw = json.load(f)
        if cw.get("train_rows") == len(train_rows) and cw.get("max_chars") == MAX_CHARS:
            weights = np.array(cw["weights"])
            print("class weights (cached):", dict(zip(vocab.keys(), weights.round(2))), flush=True)
        else:
            cw = None
    else:
        cw = None
    if cw is None:
        all_labs = np.concatenate([b["labels"].numpy() for b in train_ds])
        all_labs = all_labs[all_labs >= 0]
        counts = np.bincount(all_labs, minlength=n_labels).astype(float)
        counts[counts == 0] = 1.0
        weights = counts.sum() / (n_labels * counts)
        weights = np.clip(weights, 0.1, 10.0)
        weights[0] *= 0.5
        with open(cw_cache, "w", encoding="utf-8") as f:
            json.dump({"train_rows": len(train_rows), "max_chars": MAX_CHARS,
                       "weights": weights.tolist()}, f)
        print("class weights:", dict(zip(vocab.keys(), weights.round(2))), flush=True)
    crit = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32).to(device),
                                     ignore_index=-100)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = len(train_dl)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(total_steps * args.warmup)

    def lr_at(step):
        if step < warmup_steps:
            return args.lr * (step + 1) / max(1, warmup_steps)
        p = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return args.lr * (1 - p)

    os.makedirs(OUT_RES, exist_ok=True)
    os.makedirs(OUT_MODEL, exist_ok=True)
    log_path = os.path.join(OUT_RES, "train400_log.jsonl")
    logf = open(log_path, "a", encoding="utf-8")
    ckpt_path = os.path.join(OUT_MODEL, "ckpt.pt")

    # 断点续训：WSL VM 在本机曾出现 GPU 训练崩溃（已如实记录），
    # 每 ckpt_every 步保存 model+opt+step，崩溃后重启进程自动接着训。
    resume_step = 0
    if os.path.exists(ckpt_path) and not args.no_resume:
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        resume_step = ck["step"]
        logf.write(json.dumps({"event": "resume", "from_step": resume_step,
                               "trained_before_crash": ck.get("trained_before_crash")}) + "\n")
        logf.flush()
        print(f"resume: continue from step {resume_step}", flush=True)

    def save_ckpt(step, trained):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "step": step, "trained_before_crash": trained,
                    "total_steps": total_steps},
                   ckpt_path)
        logf.write(json.dumps({"event": "ckpt", "step": step}) + "\n")
        logf.flush()

    best_macro = -1.0
    t0 = time.time()
    step = 0
    trained = 0
    for epoch in range(args.epochs):
        model.train()
        for ids, mask, labs in train_dl:
            if step < resume_step:      # 跳过已训批次，恢复到断点位置
                step += 1
                continue
            lr = lr_at(step)
            for g in opt.param_groups:
                g["lr"] = lr
            ids, mask, labs = ids.to(device), mask.to(device), labs.to(device)
            out = model(ids, attention_mask=mask, labels=labs)
            loss = out.loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            trained += 1
            if step % 50 == 0:
                logf.write(json.dumps({"step": step, "epoch": epoch,
                                       "loss": float(loss), "lr": lr,
                                       "sec": time.time() - t0}) + "\n")
                logf.flush()
                print(f"step {step}/{total_steps} loss {loss:.4f} lr {lr:.2e} "
                      f"{(time.time()-t0):.0f}s", flush=True)
            if args.ckpt_every and step > resume_step and step % args.ckpt_every == 0:
                save_ckpt(step + 1, trained)
            step += 1
        report, macro, _, _ = compute_metrics(tok, model, valid_rows, vocab, device,
                                              batch_size=args.eval_batch)
        print(f"[epoch {epoch}] valid macro-F1={macro:.4f}", flush=True)
        model.save_pretrained(OUT_MODEL)
        tok.save_pretrained(OUT_MODEL)
        print("saved", flush=True)

    train_sec = time.time() - t0
    logf.close()

    metrics = {
        "train_seconds": train_sec,
        "steps": step,
        "trained_steps_this_run": trained,
        "samples_per_sec": trained * args.batch / max(train_sec, 1e-6),
        "chars_seen": trained * args.batch * MAX_CHARS,
        "device": device,
        "gpu_max_mem_MB": round(torch.cuda.max_memory_allocated() / 2**20, 1)
        if device == "cuda" else None,
        "train_rows": len(train_rows),
        "epochs": args.epochs,
        "batch": args.batch,
        "lr": args.lr,
        "max_chars": MAX_CHARS,
        "data_dir": DATA_DIR,
        "note": "v1 预算 5000步×16×128=10.24M 字；本实验 6400步×4×400=10.24M 字（同字面预算）",
    }
    with open(os.path.join(OUT_RES, "train400_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=1)
    print(json.dumps(metrics, ensure_ascii=False, indent=1), flush=True)
    print("done")


if __name__ == "__main__":
    main()
