# -*- coding: utf-8 -*-
"""6.1 四种调用协议实验：固定材料上真实调用 deepseek-chat 对比四种协议（+进阶 P5）。

协议定义（详见报告）：
  P1 直接调用：1 次生成（temp 0.3）
  P2 单条分解：先抽取约束 JSON，再带约束翻译（2 次调用，temp 0.3）
  P3 多候选聚合：4 份独立候选（temp 0.8）+ 1 次归并（temp 0）
  P4 同库验证选择：对 P3 的同一候选库做一次验证（temp 0），按规则选最优
  P5（进阶，仅测试集）：只开放一次术语表检索（查询→查表→翻译，2 次调用）
裁判（仅评测用，带参考译文，temp 0）对全部译文逐条判 pass/fail。
"""
import argparse
import json
import os
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.api_client import APIClient
from common.data_utils import GLOSSARY, load_split
from common.judge import parse_json, select_by_verifier
from common import prompts

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
PS_DIR = os.path.join(RES, "per_sentence")
os.makedirs(PS_DIR, exist_ok=True)


def load_key():
    env = open(os.path.join(ROOT, "..", "..", ".env"), encoding="utf-8").read()
    return env.strip().split("=", 1)[1].strip()


def lookup(queries):
    hits = {}
    for q in queries or []:
        qq = (q or "").strip().lower()
        for k, v in GLOSSARY.items():
            if qq == k or qq in k or k in qq:
                hits[k] = v
    return hits


def run_sentence(sent, client, do_p5, n_cand, temp_gen, temp_base, max_tokens=None):
    src, ref = sent["src"], sent["ref"]
    res = {"id": sent["id"], "src": src, "ref": ref}
    cost = {}

    def acc(name, out, calls):
        cost[name] = {"calls": calls,
                      "tokens_in": out["prompt_tokens"],
                      "tokens_out": out["completion_tokens"],
                      "latency_ms": out["latency_ms"],
                      "retries": out["retries"]}

    # P1 直接调用
    try:
        o = client.chat(prompts.p1_messages(src), temperature=temp_base,
                        note="P1", meta={"id": sent["id"]})
        res["p1"] = {"out": o["content"]}
        acc("p1", o, 1)
    except Exception as e:
        res["p1"] = {"error": str(e)}

    # P2 单条分解
    try:
        o1 = client.chat(prompts.p2_decompose_messages(src), temperature=temp_base,
                         note="P2-decompose", meta={"id": sent["id"]})
        cons = parse_json(o1["content"])
        cons_txt = json.dumps(cons, ensure_ascii=False) if cons is not None else o1["content"]
        o2 = client.chat(prompts.p2_translate_messages(src, cons_txt), temperature=temp_base,
                         note="P2-translate", meta={"id": sent["id"]})
        res["p2"] = {"constraints": cons_txt[:2000], "out": o2["content"]}
        acc("p2", {"prompt_tokens": o1["prompt_tokens"] + o2["prompt_tokens"],
                   "completion_tokens": o1["completion_tokens"] + o2["completion_tokens"],
                   "latency_ms": o1["latency_ms"] + o2["latency_ms"],
                   "retries": o1["retries"] + o2["retries"]}, 2)
    except Exception as e:
        res["p2"] = {"error": str(e)}

    # P3 多候选聚合（候选库同时供 P4 使用）
    try:
        cands, calls, tin, tout, lat, rtr = [], 0, 0, 0, 0, 0
        for i in range(1, n_cand + 1):
            o = client.chat(prompts.p3_candidate_messages(src, i), temperature=temp_gen,
                            note="P3-gen", meta={"id": sent["id"], "cand": i},
                            max_tokens=max_tokens)
            cands.append(o["content"])
            calls += 1
            tin += o["prompt_tokens"]; tout += o["completion_tokens"]
            lat += o["latency_ms"]; rtr += o["retries"]
        oa = client.chat(prompts.p3_aggregate_messages(src, cands), temperature=0,
                         note="P3-agg", meta={"id": sent["id"]})
        res["p3"] = {"candidates": cands, "agg_out": oa["content"]}
        acc("p3", {"prompt_tokens": tin + oa["prompt_tokens"],
                   "completion_tokens": tout + oa["completion_tokens"],
                   "latency_ms": lat + oa["latency_ms"],
                   "retries": rtr + oa["retries"]}, calls + 1)
    except Exception as e:
        res["p3"] = {"error": str(e)}

    # P4 同一候选库验证选择
    try:
        cands = res["p3"]["candidates"]
        ov = client.chat(prompts.p4_verify_messages(src, cands), temperature=0,
                         note="P4-verify", meta={"id": sent["id"]})
        verdicts = parse_json(ov["content"]) or []
        sel, no_pass = select_by_verifier(verdicts, len(cands))
        res["p4"] = {"verdicts": verdicts, "selected_idx": sel, "no_pass": no_pass,
                     "out": cands[sel - 1] if sel else None}
        acc("p4", ov, 1)
    except Exception as e:
        res["p4"] = {"error": str(e)}

    # P5 进阶：只开放一次术语表检索（测试集）
    if do_p5:
        try:
            oq = client.chat(prompts.p5_query_messages(src), temperature=temp_base,
                             note="P5-query", meta={"id": sent["id"]})
            qj = parse_json(oq["content"]) or {}
            queries = qj.get("queries", []) if isinstance(qj, dict) else []
            hits = lookup(queries)
            ot = client.chat(prompts.p5_translate_messages(src, hits), temperature=temp_base,
                             note="P5-translate", meta={"id": sent["id"]})
            res["p5"] = {"queries": queries, "hits": hits, "out": ot["content"]}
            acc("p5", {"prompt_tokens": oq["prompt_tokens"] + ot["prompt_tokens"],
                       "completion_tokens": oq["completion_tokens"] + ot["completion_tokens"],
                       "latency_ms": oq["latency_ms"] + ot["latency_ms"],
                       "retries": oq["retries"] + ot["retries"]}, 2)
        except Exception as e:
            res["p5"] = {"error": str(e)}

    # 裁判（带参考译文，仅评测）
    items = []
    for k in ("p1", "p2"):
        if k in res and res[k].get("out"):
            items.append((k, res[k]["out"]))
    if "p3" in res and res["p3"].get("candidates"):
        items.append(("p3", res["p3"].get("agg_out") or ""))
        for i, c in enumerate(res["p3"]["candidates"], 1):
            items.append(("c%d" % i, c))
    if "p4" in res and res["p4"].get("out"):
        items.append(("p4", res["p4"]["out"]))
    if "p5" in res and res["p5"].get("out"):
        items.append(("p5", res["p5"]["out"]))
    try:
        oj = client.chat(prompts.judge_messages(src, ref, items), temperature=0,
                         note="judge", meta={"id": sent["id"]})
        res["judge"] = {"raw": oj["content"], "parsed": parse_json(oj["content"])}
        acc("judge", oj, 1)
    except Exception as e:
        res["judge"] = {"error": str(e)}

    res["cost"] = cost
    return sent["id"], res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="dev,test")
    ap.add_argument("--n-cand", type=int, default=4)
    ap.add_argument("--temp-gen", type=float, default=0.8)
    ap.add_argument("--temp-base", type=float, default=0.3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--p5", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    splits = load_split()
    sents = []
    for name in args.sets.split(","):
        sents += splits[name]
    client = APIClient(load_key(), log_path=os.path.join(RES, "api_log.jsonl"))

    todo = []
    for s in sents:
        p = os.path.join(PS_DIR, s["id"] + ".json")
        if os.path.exists(p) and not args.overwrite:
            print("skip (cached):", s["id"])
            continue
        todo.append(s)
    print("to run:", len(todo), "sentences")

    def work(s):
        try:
            return run_sentence(s, client, args.p5, args.n_cand,
                                args.temp_gen, args.temp_base, args.max_tokens)
        except Exception:
            return s["id"], {"id": s["id"], "fatal": traceback.format_exc()}

    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(work, s): s for s in todo}
        for f in as_completed(futs):
            sid, r = f.result()
            with open(os.path.join(PS_DIR, sid + ".json"), "w", encoding="utf-8") as fh:
                json.dump(r, fh, ensure_ascii=False, indent=1)
            done += 1
            if done % 5 == 0:
                print("done %d/%d" % (done, len(todo)), flush=True)
    print("ALL DONE", done)


if __name__ == "__main__":
    main()
