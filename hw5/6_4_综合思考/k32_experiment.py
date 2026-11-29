# -*- coding: utf-8 -*-
"""6.4 综合思考一 的真实离线诊断：候选 4→32 后，聚合、验证选择、截断各自的变化。

在 8 个已测测试句上把候选库从 4 扩到 32（真实生成 28 份新候选），然后：
  A) 覆盖：Pass@k(4) vs Pass@k(32)（裁判判 pass 的比例）
  B) 答案归并：k=4 与 k=32 的归并输出合格率，以及与"库内最优"的差距
  C) 验证选择：k=4 与 k=32 下验证器选择结果的合格率；验证器分数-合格校准（含高分尾部）
  D) 超时截断：max_tokens=48 强制截断的真实输出与合格率
  E) 位置偏差：验证器在两个规模下选中的候选编号分布
"""
import argparse
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.api_client import APIClient
from common.data_utils import load_split
from common.judge import parse_json, select_by_verifier
from common import prompts

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
K_DIR = os.path.join(RES, "k32")
os.makedirs(K_DIR, exist_ok=True)
P1_PS = os.path.join(os.path.dirname(ROOT), "6_1_四种调用协议", "results", "per_sentence")


def load_key():
    env = open(os.path.join(ROOT, "..", "..", ".env"), encoding="utf-8").read()
    return env.strip().split("=", 1)[1].strip()


def judge_map(res):
    jv = res.get("judge", {}).get("parsed") or []
    return {str(v.get("id")): v.get("verdict") for v in jv if isinstance(v, dict)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-sent", type=int, default=8)
    ap.add_argument("--extra", type=int, default=28)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    test = load_split()["test"][:args.n_sent]
    client = APIClient(load_key(), log_path=os.path.join(K_DIR, "api_log.jsonl"))

    out = {}
    for s in test:
        p = os.path.join(K_DIR, s["id"] + ".json")
        if os.path.exists(p) and not args.overwrite:
            with open(p, encoding="utf-8") as f:
                out[s["id"]] = json.load(f)
            continue
        p1 = os.path.join(P1_PS, s["id"] + ".json")
        base = json.load(open(p1, encoding="utf-8"))
        old4 = base["p3"]["candidates"]
        src, ref = s["src"], s["ref"]
        rec = {"id": s["id"], "src": src, "ref": ref,
               "old4": old4, "old4_judge": {k: v for k, v in judge_map(base).items() if k.startswith("c")},
               "old4_agg_out": base["p3"]["agg_out"], "old4_agg_judge": judge_map(base).get("p3"),
               "old4_sel": {"idx": base["p4"]["selected_idx"], "out": base["p4"]["out"],
                            "judge": judge_map(base).get("p4"), "no_pass": base["p4"]["no_pass"],
                            "verdicts": base["p4"]["verdicts"]}}
        # 生成 28 份新候选
        extra = []
        for i in range(1, args.extra + 1):
            o = client.chat(prompts.p3_candidate_messages(src, 4 + i), temperature=0.8,
                            note="k32-gen", meta={"id": s["id"], "cand": 4 + i})
            extra.append(o["content"])
        pool32 = old4 + extra
        rec["pool32"] = pool32
        # k32 归并
        oa = client.chat(prompts.p3_aggregate_messages(src, pool32), temperature=0,
                         note="k32-agg", meta={"id": s["id"]})
        rec["k32_agg_out"] = oa["content"]
        # k32 验证
        ov = client.chat(prompts.p4_verify_messages(src, pool32), temperature=0,
                         note="k32-verify", meta={"id": s["id"]})
        verdicts32 = parse_json(ov["content"]) or []
        sel, no_pass = select_by_verifier(verdicts32, 32)
        rec["k32_verdicts"] = verdicts32
        rec["k32_sel"] = {"idx": sel, "out": pool32[sel - 1] if sel else None, "no_pass": no_pass}
        # 裁判：28 份新候选（n1..n28）
        items = [("n%d" % i, extra[i - 1]) for i in range(1, args.extra + 1)]
        oj = client.chat(prompts.judge_messages(src, ref, items), temperature=0,
                         note="k32-judge-extra", meta={"id": s["id"]})
        rec["extra_judge"] = parse_json(oj["content"]) or []
        # 裁判：k32 归并 + k32 选择
        items2 = [("agg32", oa["content"])]
        if sel:
            items2.append(("sel32", pool32[sel - 1]))
        oj2 = client.chat(prompts.judge_messages(src, ref, items2), temperature=0,
                          note="k32-judge-out", meta={"id": s["id"]})
        rec["out_judge"] = parse_json(oj2["content"]) or []
        # 截断实验：max_tokens=48
        ot = client.chat(prompts.p3_candidate_messages(src, 99), temperature=0.8,
                         max_tokens=48, note="k32-trunc", meta={"id": s["id"]})
        rec["trunc_out"] = ot["content"]
        with open(p, "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False, indent=1)
        out[s["id"]] = rec
        print("done", s["id"], flush=True)

    # 逐句裁判截断输出
    tr_judge = {}
    for s in test:
        rec = out[s["id"]]
        oj = client.chat(prompts.judge_messages(rec["src"], rec["ref"], [("trunc", rec["trunc_out"])]),
                         temperature=0, note="k32-judge-trunc", meta={"id": s["id"]})
        tr_judge[s["id"]] = parse_json(oj["content"]) or []
    agg = {"trunc_judge": tr_judge}
    with open(os.path.join(K_DIR, "trunc_judge.json"), "w", encoding="utf-8") as f:
        json.dump(agg, f, ensure_ascii=False, indent=1)

    # ---- 汇总 ----
    stats = defaultdict(list)
    for s in test:
        rec = out[s["id"]]
        # old4_judge 存的是 verdict 字符串映射（键如 c1..c4/p3）
        jm_old = dict(rec["old4_judge"] or {})
        jm_new = {}
        for j, v in enumerate(rec["extra_judge"] or []):
            if isinstance(v, dict):
                jm_new["n%d" % (j + 1)] = v.get("verdict")
        cov4 = any(jm_old.get("c%d" % i, jm_old.get(str(i))) == "pass" for i in (1, 2, 3, 4))
        cov32 = cov4 or any(jm_new.get("n%d" % i) == "pass" for i in range(1, 29))
        stats["cov4"].append(cov4)
        stats["cov32"].append(cov32)
        stats["agg4_pass"].append(rec["old4_agg_judge"] == "pass")
        jm_out = {}
        for v in (rec["out_judge"] or []):
            if isinstance(v, dict) and "id" in v:
                jm_out[str(v["id"])] = v.get("verdict")
        # out_judge 条目顺序: [agg32, (sel32)]
        out_pos = [v.get("verdict") for v in (rec["out_judge"] or []) if isinstance(v, dict)]
        agg32_j = jm_out.get("agg32", out_pos[0] if out_pos else None)
        sel32_j = jm_out.get("sel32", out_pos[1] if len(out_pos) > 1 else None)
        stats["agg32_pass"].append(agg32_j == "pass")
        stats["sel4_pass"].append(rec["old4_sel"]["judge"] == "pass")
        stats["sel32_pass"].append(sel32_j == "pass")
        stats["trunc_pass"].append(any(v.get("verdict") == "pass" for v in tr_judge[s["id"]]))
        stats["sel32_idx"].append(rec["k32_sel"]["idx"])
        # 验证器-裁判校准（k4 与 k32）：验证器按位置对应候选，裁判按标签/位置兜底
        for tag, vd, jmap in (
                ("k4", rec["old4_sel"]["verdicts"], jm_old),
                ("k32", rec["k32_verdicts"],
                 dict(jm_old, **{("c%d" % i if i <= 4 else "n%d" % (i - 4)): None
                                 for i in range(1, 33)}))):
            jm32 = dict(jm_old)
            jm32.update({("c%d" % i if i <= 4 else "n%d" % (i - 4)): jm_new.get("n%d" % (i - 4))
                         for i in range(5, 33)})
            if tag == "k32":
                jmap = jm32
            for j, v in enumerate(vd or []):
                if not isinstance(v, dict):
                    continue
                key = "c%d" % (j + 1) if tag == "k4" else ("c%d" % (j + 1) if j < 4 else "n%d" % (j - 3))
                jv = jmap.get(key)
                if jv is None:
                    jv = jmap.get(str(j + 1))  # 裁判把编号回显成数字的兜底
                if jv is None:
                    continue
                stats[tag + "_calib"].append({
                    "issues": len(v.get("issues") or []),
                    "vpass": v.get("verdict") == "pass",
                    "jpass": jv == "pass"})
    summary = {
        "n": len(test),
        "coverage": {"k4": round(sum(stats["cov4"]) / len(test), 3),
                     "k32": round(sum(stats["cov32"]) / len(test), 3)},
        "agg": {"k4_pass": round(sum(stats["agg4_pass"]) / len(test), 3),
                "k32_pass": round(sum(stats["agg32_pass"]) / len(test), 3)},
        "select": {"k4_pass": round(sum(stats["sel4_pass"]) / len(test), 3),
                   "k32_pass": round(sum(stats["sel32_pass"]) / len(test), 3)},
        "trunc_pass": round(sum(stats["trunc_pass"]) / len(test), 3),
        "sel32_idx_dist": {str(i): stats["sel32_idx"].count(i) for i in set(stats["sel32_idx"])},
    }
    for tag in ("k4", "k32"):
        cal = stats[tag + "_calib"]
        bins = defaultdict(lambda: [0, 0])
        for c in cal:
            key = ("vpass" if c["vpass"] else "vfail") + "_issues" + str(min(c["issues"], 3))
            bins[key][1] += 1
            bins[key][0] += 1 if c["jpass"] else 0
        summary[tag + "_calibration"] = {k: {"jpass_rate": round(v[0] / v[1], 3), "n": v[1]}
                                         for k, v in sorted(bins.items())}
        total = [0, 0]
        for c in cal:
            total[1] += 1
            total[0] += 1 if c["jpass"] else 0
        summary[tag + "_verifier_n"] = total[1]
        summary[tag + "_verifier_precision"] = round(total[0] / total[1], 3) if total[1] else None
    with open(os.path.join(K_DIR, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
