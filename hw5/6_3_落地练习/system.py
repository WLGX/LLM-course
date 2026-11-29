# -*- coding: utf-8 -*-
"""6.3 落地练习：标准文档译文交付助手（最小可验收系统）。

基线：直接调用（temp 0.3），一律交付。
机制（只增加一项"验证"）：3 份候选 → 程序规则检查（数字/情态/英文残留）→ LLM 验证器（无参考）→
  有 pass 则交付 issue 最少者，全部 fail 则拒交付并附问题清单（失败出口）。
独立验收集：reserve 16 句（系统开发阶段未使用）。
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.api_client import APIClient
from common.data_utils import load_split
from common.judge import parse_json, select_by_verifier, rule_check
from common import prompts

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
PS_DIR = os.path.join(RES, "per_sentence")
os.makedirs(PS_DIR, exist_ok=True)


def load_key():
    env = open(os.path.join(ROOT, "..", "..", ".env"), encoding="utf-8").read()
    return env.strip().split("=", 1)[1].strip()


def run_one(s, client, n_cand=3):
    src, ref = s["src"], s["ref"]
    res = {"id": s["id"], "src": src, "ref": ref, "n_cand": n_cand}
    cost = {}

    def acc(name, o, calls):
        cost[name] = {"calls": calls,
                      "tokens_in": o["prompt_tokens"],
                      "tokens_out": o["completion_tokens"],
                      "latency_ms": o["latency_ms"]}

    # 基线：直接调用，一律交付
    try:
        ob = client.chat(prompts.p1_messages(src), temperature=0.3,
                         note="sys-baseline", meta={"id": s["id"]})
        res["baseline"] = {"out": ob["content"], "delivered": True}
        acc("baseline", ob, 1)
    except Exception as e:
        res["baseline"] = {"error": str(e)}

    # 机制：候选 + 规则检查 + 验证 + 选择/拒交付
    try:
        cands = []
        tin = tout = lat = 0
        for i in range(1, n_cand + 1):
            o = client.chat(prompts.p3_candidate_messages(src, i), temperature=0.8,
                            note="sys-gen", meta={"id": s["id"], "cand": i})
            cands.append(o["content"])
            tin += o["prompt_tokens"]; tout += o["completion_tokens"]; lat += o["latency_ms"]
        rules = [rule_check(src, c) for c in cands]
        ov = client.chat(prompts.p4_verify_messages(src, cands), temperature=0,
                         note="sys-verify", meta={"id": s["id"]})
        verdicts = parse_json(ov["content"]) or []
        sel, no_pass = select_by_verifier(verdicts, n_cand)
        # 交付门 = 验证器 pass 且 关键规则旗标为空（规则检查兜底验证器漏判）
        sel_crit = rules[sel - 1][0] if sel else None
        if sel_crit:
            no_pass = True
        res["system"] = {
            "candidates": cands,
            "rule_flags": [r[0] for r in rules],
            "rule_warnings": [r[1] for r in rules],
            "verdicts": verdicts,
            "selected_idx": sel,
            "no_pass": no_pass,
            "delivered": sel is not None and not no_pass,
            "out": cands[sel - 1] if sel else None,
        }
        if not res["system"]["delivered"]:
            issues = []
            for v in verdicts:
                if isinstance(v, dict):
                    issues += ["候选%d: %s" % (v.get("id"), "; ".join(v.get("issues") or []))]
            if sel_crit:
                issues.insert(0, "关键规则旗标: " + "; ".join(sel_crit))
            res["system"]["reject_reasons"] = issues
        acc("system", {"prompt_tokens": tin + ov["prompt_tokens"],
                       "completion_tokens": tout + ov["completion_tokens"],
                       "latency_ms": lat + ov["latency_ms"]}, n_cand + 1)
    except Exception as e:
        res["system"] = {"error": str(e)}

    # 裁判（带参考译文，仅评测）：基线 + 3 候选 + 系统交付
    items = []
    if res["baseline"].get("out"):
        items.append(("base", res["baseline"]["out"]))
    sys_r = res.get("system") or {}
    if sys_r.get("candidates"):
        for i, c in enumerate(sys_r["candidates"], 1):
            items.append(("c%d" % i, c))
        if sys_r.get("out"):
            items.append(("sys", sys_r["out"]))
    try:
        oj = client.chat(prompts.judge_messages(src, ref, items), temperature=0,
                         note="sys-judge", meta={"id": s["id"]})
        res["judge"] = {"raw": oj["content"], "parsed": parse_json(oj["content"])}
        acc("judge", oj, 1)
    except Exception as e:
        res["judge"] = {"error": str(e)}

    res["cost"] = cost
    return s["id"], res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="reserve")
    ap.add_argument("--n-cand", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    sents = []
    for name in args.sets.split(","):
        sents += load_split()[name]
    client = APIClient(load_key(), log_path=os.path.join(RES, "api_log.jsonl"))

    todo = [s for s in sents
            if not os.path.exists(os.path.join(PS_DIR, s["id"] + ".json")) or args.overwrite]
    print("to run:", len(todo))

    def work(s):
        return run_one(s, client, args.n_cand)

    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for f in as_completed([ex.submit(work, s) for s in todo]):
            sid, r = f.result()
            with open(os.path.join(PS_DIR, sid + ".json"), "w", encoding="utf-8") as fh:
                json.dump(r, fh, ensure_ascii=False, indent=1)
            done += 1
            if done % 4 == 0:
                print("done %d/%d" % (done, len(todo)), flush=True)
    print("ALL DONE", done)


if __name__ == "__main__":
    main()
