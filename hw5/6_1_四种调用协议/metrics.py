# -*- coding: utf-8 -*-
"""6.1 结果汇总：准确率、覆盖、选择、成本、验证器诊断、失败轨迹、裁判可靠性复评。"""
import argparse
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.data_utils import load_split
from common.api_client import APIClient
from common import prompts
from common.judge import parse_json

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
PS_DIR = os.path.join(RES, "per_sentence")

PROTO_KEYS = ["p1", "p2", "p3", "p4", "p5"]


def load_key():
    env = open(os.path.join(ROOT, "..", "..", ".env"), encoding="utf-8").read()
    return env.strip().split("=", 1)[1].strip()


def load_results(sets=("dev", "test")):
    out = {}
    for name in sets:
        out[name] = []
        for s in load_split()[name]:
            p = os.path.join(PS_DIR, s["id"] + ".json")
            if os.path.exists(p):
                with open(p, encoding="utf-8") as f:
                    out[name].append(json.load(f))
    return out


def verdicts_of(res, key):
    jv = res.get("judge", {}).get("parsed") or []
    d = {}
    for v in jv:
        if isinstance(v, dict) and "id" in v and "verdict" in v:
            d[str(v["id"])] = v
    return d


def pass_of(res, key):
    return verdicts_of(res, key).get(key, {}).get("verdict") == "pass"


def out_of(res, key):
    """各协议最终译文：p3 用归并输出，其余用 out。"""
    if key not in res or res[key].get("error"):
        return None
    if key == "p3":
        return (res[key] or {}).get("agg_out")
    return (res[key] or {}).get("out")


def coverage(res):
    jv = verdicts_of(res, None)
    return any(jv.get("c%d" % i, {}).get("verdict") == "pass" for i in (1, 2, 3, 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rejudge", action="store_true", help="对固定子集做第二次独立裁判，估裁判噪声")
    ap.add_argument("--rejudge-n", type=int, default=6)
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    data = load_results()
    summary = {}
    rows = []
    for sname, rs in data.items():
        acc = {k: [0, 0] for k in PROTO_KEYS}      # [pass, n]
        cov = [0, 0]
        sel = {k: [0, 0] for k in ("p3", "p4")}    # 覆盖时选中
        cost = {k: defaultdict(int) for k in PROTO_KEYS}
        vcheck = {"fp": 0, "fn": 0, "n": 0}        # 验证器 假拒/假收
        for r in rs:
            jv = verdicts_of(r, None)
            for k in PROTO_KEYS:
                if out_of(r, k):
                    acc[k][1] += 1
                    if pass_of(r, k):
                        acc[k][0] += 1
                for f in ("tokens_in", "tokens_out", "latency_ms", "calls"):
                    cost[k][f] += r.get("cost", {}).get(k, {}).get(f, 0)
            has = coverage(r)
            cov[1] += 1
            cov[0] += 1 if has else 0
            for k in ("p3", "p4"):
                if out_of(r, k) and has:
                    sel[k][1] += 1
                    if pass_of(r, k):
                        sel[k][0] += 1
            # 验证器 vs 裁判（候选层面）
            vd = {str(v.get("id")): v for v in (r.get("p4", {}).get("verdicts") or []) if isinstance(v, dict)}
            for i in (1, 2, 3, 4):
                ji = jv.get("c%d" % i)
                vi = vd.get(str(i))
                if ji and vi and "verdict" in ji:
                    vcheck["n"] += 1
                    jp = ji["verdict"] == "pass"
                    vp = vi.get("verdict") == "pass"
                    if jp and not vp:
                        vcheck["fn"] += 1   # 验证器假拒（裁判过、验证拒）
                    if not jp and vp:
                        vcheck["fp"] += 1   # 验证器假收（裁判拒、验证过）
            row = {"set": sname, "id": r["id"], "src_len": len(r["src"])}
            for k in PROTO_KEYS:
                row[k] = ("pass" if pass_of(r, k) else "fail") if out_of(r, k) else "err" if k in r else "-"
            row["coverage"] = "yes" if has else "no"
            row["sel_p3"] = ("pass" if pass_of(r, "p3") else "fail") if (has and r.get("p3", {}).get("agg_out")) else "-"
            row["sel_p4"] = ("pass" if pass_of(r, "p4") else "fail") if (has and r.get("p4", {}).get("out")) else "-"
            for k in PROTO_KEYS:
                row["tok_" + k] = (r.get("cost", {}).get(k, {}).get("tokens_in", 0)
                                   + r.get("cost", {}).get(k, {}).get("tokens_out", 0))
            rows.append(row)
        acc_out = {k: {"pass": v[0], "n": v[1],
                       "acc": round(v[0] / v[1], 3) if v[1] else None} for k, v in acc.items()}
        cost_out = {k: {"calls_per_sent": round(v["calls"] / len(rs), 2) if rs else 0,
                        "tokens_per_sent": round((v["tokens_in"] + v["tokens_out"]) / len(rs), 1) if rs else 0,
                        "latency_s_per_sent": round(v["latency_ms"] / 1000 / len(rs), 2) if rs else 0,
                        "tokens_in": v["tokens_in"], "tokens_out": v["tokens_out"]}
                    for k, v in cost.items()}
        summary[sname] = {
            "n": len(rs),
            "acc": acc_out,
            "coverage": {"have": cov[0], "n": cov[1],
                         "rate": round(cov[0] / cov[1], 3) if cov[1] else None},
            "selection": {k: {"hit": v[0], "n": v[1],
                              "rate": round(v[0] / v[1], 3) if v[1] else None}
                          for k, v in sel.items()},
            "verifier": {"false_reject": vcheck["fn"], "false_accept": vcheck["fp"], "n": vcheck["n"],
                         "fn_rate": round(vcheck["fn"] / vcheck["n"], 3) if vcheck["n"] else None,
                         "fp_rate": round(vcheck["fp"] / vcheck["n"], 3) if vcheck["n"] else None},
            "cost": cost_out,
        }
    with open(os.path.join(RES, "metrics_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    with open(os.path.join(RES, "per_sentence_stats.tsv"), "w", encoding="utf-8") as f:
        f.write("\t".join(rows[0].keys()) + "\n")
        for r in rows:
            f.write("\t".join(str(r[k]) for k in r) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=1))

    if args.rejudge:
        rejudge(data, args)


def rejudge(data, args):
    """第二次独立裁判固定子集，估计裁判噪声（与第一次的逐条一致率）。"""
    import random
    test = data["test"]
    rng = random.Random(args.seed)
    subset = rng.sample(test, min(args.rejudge_n, len(test)))
    client = APIClient(load_key(), log_path=os.path.join(RES, "api_log.jsonl"))
    agree = {"total": 0, "same": 0, "per_item": defaultdict(lambda: [0, 0])}
    out = {}
    for r in subset:
        items = []
        for k in ("p1", "p2"):
            if r.get(k, {}).get("out"):
                items.append((k, r[k]["out"]))
        if r.get("p3", {}).get("candidates"):
            items.append(("p3", r["p3"]["agg_out"]))
            for i, c in enumerate(r["p3"]["candidates"], 1):
                items.append(("c%d" % i, c))
        if r.get("p4", {}).get("out"):
            items.append(("p4", r["p4"]["out"]))
        if r.get("p5", {}).get("out"):
            items.append(("p5", r["p5"]["out"]))
        o = client.chat(prompts.judge_messages(r["src"], r["ref"], items), temperature=0,
                        note="judge-recheck", meta={"id": r["id"]})
        parsed = parse_json(o["content"]) or []
        jv2 = {str(v.get("id")): v.get("verdict") for v in parsed if isinstance(v, dict)}
        jv1 = {k: v.get("verdict") for k, v in verdicts_of(r, None).items()}
        for k, v2 in jv2.items():
            if k in jv1:
                agree["total"] += 1
                agree["same"] += 1 if jv1[k] == v2 else 0
        out[r["id"]] = parsed
    agree["rate"] = round(agree["same"] / agree["total"], 3) if agree["total"] else None
    with open(os.path.join(RES, "judge_reliability.json"), "w", encoding="utf-8") as f:
        json.dump({"subset_ids": [r["id"] for r in subset], "second_judgments": out,
                   "agreement": agree}, f, ensure_ascii=False, indent=1)
    print("JUDGE RELIABILITY:", json.dumps(agree, ensure_ascii=False))


if __name__ == "__main__":
    main()
