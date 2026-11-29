# -*- coding: utf-8 -*-
"""6.4 综合思考二：有限预算的翻译交付系统——决策表实现、开发集校准、双集评测、分布变化检验。

决策表（每条请求：value∈{高,中,低}、deadline、预算上限）：
  S1 生成候选：高→N_hi 份，中→N_mid 份，低→1 份（N_hi/N_mid 由开发集校准）
  S2 规则检查（免费）：数字/单位、情态、英文残留、长度 → 全部候选触发关键旗标则停止(拒交付, 规则检查失败)
  S3 验证（1 次批量调用，无参考）：候选级 pass/fail + issues → 有 pass 则交付 issue 最少者(验证通过)
  S4 局部修订（仅 价值=高 且 最优失败候选 issues<=R_max 且 预算/时限允许）：1 次修订调用 → 交付(修订后交付)
  S5 停止(拒交付, 无合格候选 / 预算不足 / 超时)
每条请求在每个动作前检查：剩余预算、已用时；动作后记录信号（规则旗标、验证判决、issues 数、成本、时延）。
"""
import argparse
import json
import math
import os
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.api_client import APIClient
from common.data_utils import load_split, pick_shift_sentences
from common.judge import parse_json, select_by_verifier, rule_check
from common import prompts

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
BUD_DIR = os.path.join(RES, "budget")
os.makedirs(BUD_DIR, exist_ok=True)
P61 = os.path.join(os.path.dirname(ROOT), "6_1_四种调用协议", "results")

R_MAX = 2            # 修订触发：问题数 <= 2（设计值，见报告）
EST_GEN = 800        # 单次生成 token 估（用于预算守卫）
EST_VERIFY = 950
EST_REV = 750


def load_key():
    env = open(os.path.join(ROOT, "..", "..", ".env"), encoding="utf-8").read()
    return env.strip().split("=", 1)[1].strip()


def assign_value(sents):
    """按长度三分位定价值：长句约束多、人工复核贵 → 价值高。"""
    order = sorted(range(len(sents)), key=lambda i: len(sents[i]["src"]))
    n = len(sents)
    val = {}
    for rank, i in enumerate(order):
        if rank < n // 3:
            val[i] = "低"
        elif rank >= n - n // 3:
            val[i] = "高"
        else:
            val[i] = "中"
    return val


DEADLINE = {"高": 25, "中": 60, "低": 150}
CAP = {"高": 12000, "中": 8000, "低": 4000}


# ---------------- 开发集信号加载（离线） ----------------
def load_dev_signals():
    """从 6.1 dev 结果 + API 日志重建逐候选成本/时延。"""
    log = []
    lp = os.path.join(P61, "api_log.jsonl")
    if os.path.exists(lp):
        with open(lp, encoding="utf-8") as f:
            for line in f:
                try:
                    log.append(json.loads(line))
                except Exception:
                    pass
    cost = defaultdict(dict)
    for e in log:
        m = e.get("meta") or {}
        if e.get("note") in ("P3-gen", "P4-verify") and m.get("id"):
            key = (m["id"], "gen" if e["note"] == "P3-gen" else "verify")
            if m.get("cand"):
                key = (m["id"], "gen%d" % m["cand"])
            cost[key] = {"tok": (e.get("prompt_tokens") or 0) + (e.get("completion_tokens") or 0),
                         "lat_ms": e.get("latency_ms") or 0}
    sents = load_split()["dev"]
    out = []
    for s in sents:
        p = os.path.join(P61, "per_sentence", s["id"] + ".json")
        if not os.path.exists(p):
            continue
        r = json.load(open(p, encoding="utf-8"))
        jm = {str(v.get("id")): v.get("verdict") for v in (r.get("judge", {}).get("parsed") or [])
              if isinstance(v, dict)}
        cands = []
        for i, c in enumerate((r.get("p3", {}) or {}).get("candidates", []), 1):
            cc = cost.get((s["id"], "gen%d" % i), {})
            cands.append({"text": c, "judge": jm.get("c%d" % i),
                          "tok": cc.get("tok", 800), "lat_ms": cc.get("lat_ms", 4000),
                          "flags": rule_check(s["src"], c)[0]})
        vd = {str(v.get("id")): v for v in (r.get("p4", {}).get("verdicts") or []) if isinstance(v, dict)}
        for i, c in enumerate(cands, 1):
            c["vverdict"] = vd.get(str(i), {}).get("verdict")
            c["vissues"] = len(vd.get(str(i), {}).get("issues") or [])
        cv = cost.get((s["id"], "verify"), {})
        out.append({"id": s["id"], "src": s["src"], "ref": s["ref"], "cands": cands,
                    "verify_tok": cv.get("tok", 950), "verify_lat_ms": cv.get("lat_ms", 4000)})
    return out


def simulate(rec, n_hi, n_mid, budget_total, budget_left, use_revision=True, r_max=R_MAX):
    """离线模拟一条请求，返回决策与账本（修订分支只记触发，不执行）。

    预算守卫：每个动作前用估算 token 预检；动作执行后按真实 token 从共享预算池扣减。
    """
    value = rec["value"]
    n = {"高": n_hi, "中": n_mid, "低": 1}[value]
    cands = rec["cands"][:n]
    log = {"id": rec["id"], "value": value, "actions": [], "stop": None, "delivered": None}
    spent = 0
    lat = 0

    def guard(est, name):
        if spent + est > budget_left[0]:
            log["stop"] = "预算不足(触发动作:%s)" % name
            return False
        return True

    def done():
        budget_left[0] -= spent  # 已执行动作的真实成本入共享账本
        return log, spent, lat

    for i, c in enumerate(cands, 1):
        if not guard(EST_GEN, "生成"):
            return done()
        spent += c["tok"]; lat += c["lat_ms"]
        log["actions"].append("gen%d" % i)
    if log["stop"]:
        return done()
    if all(c["flags"] for c in cands):
        log["stop"] = "规则检查失败"
        return done()
    if not guard(EST_VERIFY, "验证"):
        return done()
    spent += rec["verify_tok"]; lat += rec["verify_lat_ms"]
    log["actions"].append("verify")
    passes = [c for c in cands if c["vverdict"] == "pass"]
    if passes:
        log["stop"] = "验证通过"
        log["delivered"] = min(passes, key=lambda c: (c["vissues"], cands.index(c))).get("judge")
        return done()
    best = min(cands, key=lambda c: (c["vissues"], cands.index(c)))
    if value == "高" and best["vissues"] <= r_max and use_revision and guard(EST_REV, "修订"):
        spent += EST_REV; lat += 3000  # 修订未实机执行，按估算入账
        log["actions"].append("revise")
        log["stop"] = "修订后交付(离线模拟未执行,质量不计)"
        log["delivered"] = None
        return done()
    log["stop"] = "无合格候选"
    log["delivered"] = None
    return done()


def calibrate(recs, B):
    """开发集网格校准：预算内最大化交付合格率，并列取交付率高、成本低。

    与实机一致：高价值请求先消耗预算（调度规则，见报告）。
    """
    vals = assign_value([{"src": r["src"], "ref": r["ref"]} for r in recs])
    for i, r in enumerate(recs):
        r["value"] = vals[i]
    order = sorted(range(len(recs)), key=lambda i: {"高": 0, "中": 1, "低": 2}[recs[i]["value"]])
    grid = []
    for n_hi in (3, 4):
        for n_mid in (1, 2):
            total = 0
            deliv, deliv_pass = 0, 0
            ok = True
            budget_left = [B]
            for i in order:
                r = recs[i]
                log, spent, lat = simulate(r, n_hi, n_mid, B, budget_left)
                total += spent
                if log["delivered"] is not None:
                    deliv += 1
                    if log["delivered"] == "pass":
                        deliv_pass += 1
                if lat > DEADLINE[r["value"]] * 1000:
                    ok = False
            grid.append({"n_hi": n_hi, "n_mid": n_mid,
                         "total_tok": total, "within_budget": total <= B, "deadline_ok": ok,
                         "delivered": deliv, "delivered_pass": deliv_pass,
                         "pass_rate": round(deliv_pass / deliv, 3) if deliv else 0})
    feas = [g for g in grid if g["within_budget"] and g["deadline_ok"]]
    pick = sorted(feas or grid, key=lambda g: (-g["pass_rate"], -g["delivered"], g["total_tok"]))[0]
    return grid, pick


def assign_value_single(rec, recs):
    # 占位，由 calibrate 统一赋值
    return rec.get("value", "中")


# ---------------- 实机执行（E1 标准集 / E2 分布变化集） ----------------
REVISE_SYS = ("你是译文修订员。给定英文源句、一份有问题的中文译文和问题清单，"
              "只针对问题清单做最小修订，不要改动其余部分。输出修订后的完整译文，只输出译文。")


def policy_execute(rec, n_hi, n_mid, client, budget):
    """实机执行一条请求，返回决策记录。"""
    src = rec["src"]
    value = rec["value"]
    n = {"高": n_hi, "中": n_mid, "低": 1}[value]
    t0 = time.time()
    d = {"id": rec["id"], "value": value, "actions": [], "stop": None,
         "tok_spent": 0, "lat_ms": 0, "delivered": None, "signals": {}}

    def guard(est, name):
        if time.time() - t0 > DEADLINE[value]:
            d["stop"] = "超时(%s)" % name
            return False
        with budget["lock"]:
            if budget["left"] < est or d["tok_spent"] > CAP[value]:
                d["stop"] = "预算不足(%s)" % name
                return False
        return True

    cands = []
    for i in range(1, n + 1):
        if not guard(EST_GEN, "生成"):
            return d
        try:
            o = client.chat(prompts.p3_candidate_messages(src, i), temperature=0.8,
                            note="budget-gen", meta={"id": rec["id"], "cand": i})
        except Exception as e:
            d["stop"] = "生成调用失败:%s" % e
            return d
        tok = o["prompt_tokens"] + o["completion_tokens"]
        with budget["lock"]:
            budget["left"] -= tok
        d["tok_spent"] += tok
        d["lat_ms"] += o["latency_ms"]
        d["actions"].append("gen%d" % i)
        cands.append(o["content"])
    d["cands"] = cands
    flags = [rule_check(src, c)[0] for c in cands]
    warn = [rule_check(src, c)[1] for c in cands]
    d["signals"]["rule_flags"] = flags
    d["signals"]["rule_warnings"] = warn
    if all(flags):
        d["stop"] = "规则检查失败"
        return d
    if not guard(EST_VERIFY, "验证"):
        return d
    try:
        ov = client.chat(prompts.p4_verify_messages(src, cands), temperature=0,
                         note="budget-verify", meta={"id": rec["id"]})
    except Exception as e:
        d["stop"] = "验证调用失败:%s" % e
        return d
    tok = ov["prompt_tokens"] + ov["completion_tokens"]
    with budget["lock"]:
        budget["left"] -= tok
    d["tok_spent"] += tok
    d["lat_ms"] += ov["latency_ms"]
    d["actions"].append("verify")
    verdicts = parse_json(ov["content"]) or []
    d["signals"]["verdicts"] = verdicts
    sel, no_pass = select_by_verifier(verdicts, n)
    if sel and not no_pass:
        d["delivered"] = cands[sel - 1]
        d["stop"] = "验证通过"
        return d
    # 无 pass：选择规则给出的 issue 最少者即"最优失败候选"（编号已归一化为 int）
    best_i, best_issues = sel, None
    if best_i is not None:
        for v in verdicts:
            if not isinstance(v, dict):
                continue
            vid = v.get("id")
            if isinstance(vid, str):
                try:
                    vid = int(vid)
                except ValueError:
                    continue
            if vid == best_i:
                best_issues = len(v.get("issues") or [])
                break
    issues_txt = []
    for v in verdicts:
        if isinstance(v, dict):
            issues_txt += ["候选%s: %s" % (v.get("id"), "; ".join(v.get("issues") or []))]
    if value == "高" and best_i is not None and (best_issues or 99) <= R_MAX and guard(EST_REV, "修订"):
        try:
            o = client.chat([{"role": "system", "content": REVISE_SYS},
                             {"role": "user", "content": "英文源句：\n%s\n\n问题译文：\n%s\n\n问题清单：\n%s"
                              % (src, cands[best_i - 1],
                                 "; ".join(issues_txt))}],
                            temperature=0.3, note="budget-revise", meta={"id": rec["id"]})
        except Exception as e:
            d["stop"] = "修订调用失败:%s" % e
            return d
        tok = o["prompt_tokens"] + o["completion_tokens"]
        with budget["lock"]:
            budget["left"] -= tok
        d["tok_spent"] += tok
        d["lat_ms"] += o["latency_ms"]
        d["actions"].append("revise")
        d["delivered"] = o["content"]
        d["stop"] = "修订后交付"
        return d
    d["stop"] = "无合格候选"
    d["reject_reasons"] = issues_txt
    return d


def run_eval(sents, n_hi, n_mid, client, budget_total, out_dir, tag):
    vals = assign_value([{"src": s["src"], "ref": s["ref"]} for s in sents])
    for i, s in enumerate(sents):
        s["value"] = vals[i]
    # 高价值请求优先获得预算（决策表外的调度规则，见报告）
    order = sorted(range(len(sents)), key=lambda i: {"高": 0, "中": 1, "低": 2}[sents[i]["value"]])
    budget = {"left": budget_total, "lock": threading.Lock()}
    out = {}
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(policy_execute, sents[i], n_hi, n_mid, client, budget) for i in order]
        for i, f in zip(order, futs):
            s = sents[i]
            d = f.result()
            # 裁判（评测用，不计入系统预算）：交付判交付，拒交付判其候选（检验误拒）
            items = []
            if d["delivered"]:
                items.append(("delivered", d["delivered"]))
            else:
                for ci, cc in enumerate(d.get("cands", []), 1):
                    items.append(("c%d" % ci, cc))
            oj = client.chat(prompts.judge_messages(s["src"], s["ref"], items), temperature=0,
                             note="budget-judge", meta={"id": s["id"]})
            jv = parse_json(oj["content"]) or []
            d["judge"] = {str(v.get("id")): v.get("verdict") for v in jv if isinstance(v, dict)}
            d["src_len"] = len(s["src"])
            out[s["id"]] = d
            print("eval done", s["id"], d["stop"], flush=True)
    with open(os.path.join(out_dir, tag + ".json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    return out, budget_total - budget["left"]


def fisher_exact(a, b, c, d):
    """2x2 费舍尔精确检验（双侧，p 值）。"""
    import math
    def comb(n, k):
        return math.comb(n, k) if k <= n else 0
    p0 = comb(a + b, a) * comb(c + d, c) / comb(a + b + c + d, a + c)
    lo = max(0, a - d)
    hi = min(a + b, a + c)
    p = 0.0
    for x in range(lo, hi + 1):
        px = comb(a + b, x) * comb(c + d, a + c - x) / comb(a + b + c + d, a + c)
        if px <= p0 * (1 + 1e-12):
            p += px
    return min(1.0, p)


def jvals(d):
    # 裁判输出按条目顺序解析；键可能回显成 "delivered"/"c1"/"1" 等，一律按位置取值
    return list(d.get("judge", {}).values())


def batch_stats(ds):
    n = len(ds)
    deliv = [d for d in ds if d.get("delivered")]
    jd = [d for d in deliv if jvals(d) and jvals(d)[0] == "pass"]
    false_rej = 0
    for d in ds:
        if not d.get("delivered") and d.get("cands"):
            jv = jvals(d)
            if any(jv[i - 1] == "pass"
                   for i in range(1, len(d["cands"]) + 1) if i - 1 < len(jv)):
                false_rej += 1
    return {"n": n, "delivered": len(deliv),
            "delivered_pass": len(jd),
            "delivered_pass_rate": round(len(jd) / len(deliv), 3) if deliv else None,
            "false_accept": len(deliv) - len(jd),
            "rejected": n - len(deliv),
            "false_reject": false_rej,
            "tok": sum(d.get("tok_spent", 0) for d in ds),
            "lat_s": round(sum(d.get("lat_ms", 0) for d in ds) / 1000, 1),
            "stops": {k: sum(1 for d in ds if d.get("stop", "").startswith(k))
                      for k in ("验证通过", "修订后交付", "无合格候选", "规则检查失败", "预算不足", "超时")}}


def analyze(e1, e2):
    s1, s2 = batch_stats(e1), batch_stats(e2)
    # 交付质量 2x2（交付合格/交付不合格 × E1/E2）
    a = s1["delivered_pass"]; b = s1["false_accept"]
    c = s2["delivered_pass"]; d = s2["false_accept"]
    p = fisher_exact(a, b, c, d) if (a + b + c + d) > 0 else None
    return {"E1": s1, "E2": s2,
            "delivered_quality_fisher_p": round(p, 4) if p is not None else None,
            "note": "小样本(n=%d/%d)，p 值仅作信号强度参考" % (s1["n"], s2["n"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--press", action="store_true")
    ap.add_argument("--B", type=int, default=11000)
    ap.add_argument("--b-cal", type=int, default=16500)
    ap.add_argument("--b2", type=int, default=0)
    ap.add_argument("--n-hi", type=int, default=3)
    ap.add_argument("--n-mid", type=int, default=1)
    args = ap.parse_args()

    if args.calibrate:
        recs = load_dev_signals()
        grid, pick = calibrate(recs, args.b_cal)
        with open(os.path.join(BUD_DIR, "calibration.json"), "w", encoding="utf-8") as f:
            json.dump({"B": args.b_cal, "grid": grid, "pick": pick}, f, ensure_ascii=False, indent=1)
        print(json.dumps({"grid": grid, "pick": pick}, ensure_ascii=False, indent=1))

    if args.eval:
        client = APIClient(load_key(), log_path=os.path.join(BUD_DIR, "api_log.jsonl"))
        reserve = load_split()["reserve"]
        shift = pick_shift_sentences(10)
        b2 = args.b2 or int(args.B * 10 / 16)
        e1, used1 = run_eval(reserve, args.n_hi, args.n_mid, client, args.B, BUD_DIR, "eval1")
        e2, used2 = run_eval(shift, args.n_hi, args.n_mid, client, b2, BUD_DIR, "eval2")
        ana = analyze(list(e1.values()), list(e2.values()))
        ana["budget"] = {"total_E1": args.B, "used_E1": used1, "total_E2": b2, "used_E2": used2}
        with open(os.path.join(BUD_DIR, "analysis.json"), "w", encoding="utf-8") as f:
            json.dump(ana, f, ensure_ascii=False, indent=1)
        print(json.dumps(ana, ensure_ascii=False, indent=1))

    if args.analyze:
        # 离线重算分析（裁判判决按位置映射），不调用 API
        e1 = json.load(open(os.path.join(BUD_DIR, "eval1.json"), encoding="utf-8"))
        e2 = json.load(open(os.path.join(BUD_DIR, "eval2.json"), encoding="utf-8"))
        ana = analyze(list(e1.values()), list(e2.values()))
        try:
            ana["budget"] = json.load(open(os.path.join(BUD_DIR, "analysis.json"),
                                           encoding="utf-8")).get("budget", {})
        except Exception:
            ana["budget"] = {}
        with open(os.path.join(BUD_DIR, "analysis.json"), "w", encoding="utf-8") as f:
            json.dump(ana, f, ensure_ascii=False, indent=1)
        print(json.dumps(ana, ensure_ascii=False, indent=1))

    if args.press:
        # 压力批次：同一 reserve 集、紧预算，验证决策表"预算不足"分支真实触发
        client = APIClient(load_key(), log_path=os.path.join(BUD_DIR, "api_log.jsonl"))
        reserve = load_split()["reserve"]
        e3, used3 = run_eval(reserve, args.n_hi, args.n_mid, client, args.B, BUD_DIR, "press1")
        s3 = batch_stats(list(e3.values()))
        s3["budget"] = {"total": args.B, "used": used3}
        with open(os.path.join(BUD_DIR, "press_analysis.json"), "w", encoding="utf-8") as f:
            json.dump(s3, f, ensure_ascii=False, indent=1)
        print(json.dumps(s3, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
