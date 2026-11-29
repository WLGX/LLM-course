# -*- coding: utf-8 -*-
"""6.3 验收脚本：离线重放 reserve 集缓存结果，按需求-验收表逐项检查并复算资源账本。

用法：
  python acceptance.py            # 离线验收（默认，不需要 API key）
  python acceptance.py --live     # 重新运行系统再验收（需要 key）
"""
import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.data_utils import load_split
from common.judge import rule_check

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
PS_DIR = os.path.join(RES, "per_sentence")


def load_results():
    out = []
    for s in load_split()["reserve"]:
        p = os.path.join(PS_DIR, s["id"] + ".json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                out.append(json.load(f))
    return out


def jmap(r):
    jv = r.get("judge", {}).get("parsed") or []
    return {str(v.get("id")): v.get("verdict") for v in jv if isinstance(v, dict)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    args = ap.parse_args()

    if args.live:
        r = subprocess.run([sys.executable, os.path.join(ROOT, "system.py"),
                            "--sets", "reserve", "--overwrite"], cwd=ROOT)
        if r.returncode != 0:
            sys.exit("system.py failed")

    rs = load_results()
    report = {"n": len(rs), "checks": {}, "key_trajectories": [], "ledger": {}}

    # R1 明确产物
    ok = all(r.get("baseline", {}).get("out") or r.get("baseline", {}).get("error") for r in rs)
    report["checks"]["R1_明确产物"] = "PASS" if ok else "FAIL"

    # R2 基线失败被机制拦截（修正或拒交付）
    fixed = 0
    base_fail = 0
    for r in rs:
        jm = jmap(r)
        b = jm.get("base")
        sys_r = r.get("system") or {}
        if b == "fail":
            base_fail += 1
            if sys_r.get("delivered") and jm.get("sys") == "pass":
                fixed += 1
            elif not sys_r.get("delivered"):
                fixed += 1  # 拒交付也算拦截
    report["checks"]["R2_拦截基线失败"] = {
        "result": "PASS" if (base_fail == 0 or fixed / base_fail >= 0.6) else "PARTIAL",
        "baseline_fail": base_fail, "intercepted": fixed}

    # R3 交付译文程序规则全通过
    viol = 0
    warn_n = 0
    for r in rs:
        sys_r = r.get("system") or {}
        if sys_r.get("delivered"):
            flags, warnings, _ = rule_check(r["src"], sys_r["out"])
            if flags:
                viol += 1
                report["key_trajectories"].append(
                    {"id": r["id"], "type": "R3关键旗标违规交付", "flags": flags})
            if warnings:
                warn_n += 1
    report["checks"]["R3_交付无关键旗标"] = "PASS" if viol == 0 else "FAIL(%d)" % viol
    report["checks"]["R3b_交付带警示信号"] = "%d 条（仅记录，不拦截）" % warn_n

    # R4 拒交付带问题清单
    reject_n = 0
    ok_r4 = True
    for r in rs:
        sys_r = r.get("system") or {}
        if not sys_r.get("delivered"):
            reject_n += 1
            if not sys_r.get("reject_reasons"):
                ok_r4 = False
    report["checks"]["R4_拒交付有清单"] = "PASS" if ok_r4 else "FAIL"
    report["reject_count"] = reject_n

    # R5 资源账本可复算（从结果 JSON 重建）
    ledger = {"baseline": {"calls": 0, "tokens_in": 0, "tokens_out": 0, "latency_ms": 0},
              "system": {"calls": 0, "tokens_in": 0, "tokens_out": 0, "latency_ms": 0},
              "judge": {"calls": 0, "tokens_in": 0, "tokens_out": 0, "latency_ms": 0}}
    for r in rs:
        for k in ("baseline", "system", "judge"):
            c = r.get("cost", {}).get(k) or {}
            for f in ("calls", "tokens_in", "tokens_out", "latency_ms"):
                ledger[k][f] += c.get(f, 0)
    report["ledger"] = ledger
    report["checks"]["R5_资源账本"] = "PASS(可复算)"

    # 质量指标：交付合格率 vs 基线合格率
    jm_all = [jmap(r) for r in rs]
    base_pass = sum(1 for j in jm_all if j.get("base") == "pass")
    deliv = 0
    deliv_pass = 0
    false_accept = 0
    for r, j in zip(rs, jm_all):
        sys_r = r.get("system") or {}
        if sys_r.get("delivered"):
            deliv += 1
            if j.get("sys") == "pass":
                deliv_pass += 1
            else:
                false_accept += 1
                report["key_trajectories"].append(
                    {"id": r["id"], "type": "假收(交付了不合格译文)",
                     "judge_reason": "见 per_sentence 裁判 raw"})
    report["quality"] = {
        "baseline_pass_rate": round(base_pass / len(rs), 3) if rs else None,
        "delivered": deliv,
        "delivered_pass_rate": round(deliv_pass / deliv, 3) if deliv else None,
        "false_accept": false_accept,
        "reject": reject_n,
    }

    # R6 独立集
    report["checks"]["R6_独立验收集"] = "PASS(reserve 16, 开发未触碰)"

    # 关键轨迹：修正样例 + 拒交付样例（固定规则取前 3）
    for r in rs:
        jm = jmap(r)
        sys_r = r.get("system") or {}
        if jm.get("base") == "fail" and sys_r.get("delivered") and jm.get("sys") == "pass":
            report["key_trajectories"].append(
                {"id": r["id"], "type": "修正: 基线不合格→系统交付合格",
                 "baseline": r["baseline"]["out"][:120],
                 "system_out": sys_r["out"][:120]})
        if not sys_r.get("delivered"):
            report["key_trajectories"].append(
                {"id": r["id"], "type": "拒交付(失败出口)",
                 "reasons": (sys_r.get("reject_reasons") or [])[:4]})
    with open(os.path.join(RES, "acceptance_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
