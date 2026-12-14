# -*- coding: utf-8 -*-
"""
P13 思考题 · 演示实验：语法纠错（GEC）的"最小编辑假设"与错误类型难度谱
- 8 条干净的英文短句，每条注入 5 类错误（冠词/主谓一致/介词/拼写/词序）→ 40 条错误句；
- 另取 8 条干净句作对照（看是否会"无错乱改"）、4 条中文错误句+4 条中文干净句做中英对比；
- 用 deepseek-chat（temperature=0）逐批纠错，评价：精确修复率、有改进率、过度修改率、干净句保真率。
口径：合成错误由规则注入，与真实学习者错误分布不同，只用于演示"评价维度"，不宣称真实 GEC 性能。
运行：PYTHONIOENCODING=utf-8 python gec_demo.py
输出：../results/gec_demo_log.txt 与 ../results/gec_demo.json
"""
import io, sys, os, json, difflib, re, time

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
API_URL = os.environ.get("DEEPSEEK_API_URL", "https://api.deepseek.com/chat/completions")
MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")

log_lines = []
def log(m=""):
    log_lines.append(str(m)); print(m)


def load_api_key():
    key = os.environ.get("DEEPSEEK_API_KEY")
    if key:
        return key
    for env in [os.path.join(HERE, "..", "..", "..", ".env"),
                os.path.join(HERE, "..", "..", ".env")]:
        if os.path.exists(env):
            with open(env, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("DEEPSEEK_API_KEY="):
                        return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("未找到 DEEPSEEK_API_KEY（检查 E:/LLM-course/.env）")


BASE = [
    "The company announced a new product last week.",
    "She has lived in Beijing for three years.",
    "The report was written by two engineers.",
    "They are planning to visit the museum tomorrow.",
    "The economy has been growing rapidly for two years.",
    "He always forgets to bring his notebook to the meeting.",
    "The children were playing in the park.",
    "The government will invest in renewable energy.",
]

ERRORS = {
    "冠词": [
        "The company announced new product last week.",
        "She has lived in the Beijing for three years.",
        "Report was written by two engineers.",
        "They are planning to visit museum tomorrow.",
        "Economy has been growing rapidly for two years.",
        "He always forgets to bring his notebook to meeting.",
        "The children were playing in park.",
        "Government will invest in renewable energy.",
    ],
    "主谓一致": [
        "The company have announced a new product last week.",
        "She have lived in Beijing for three years.",
        "The report were written by two engineers.",
        "They is planning to visit the museum tomorrow.",
        "The economy have been growing rapidly for two years.",
        "He always forget to bring his notebook to the meeting.",
        "The children was playing in the park.",
        "The government will invests in renewable energy.",
    ],
    "介词": [
        "The company announced a new product on last week.",
        "She has lived at Beijing for three years.",
        "The report was written from two engineers.",
        "They are planning to visit the museum on tomorrow.",
        "The economy has been growing rapidly since two years.",
        "He always forgets to bring his notebook at the meeting.",
        "The children were playing on the park.",
        "The government will invest on renewable energy.",
    ],
    "拼写": [
        "The company announed a new product last week.",
        "She has lived in Beijing for three yeers.",
        "The report was written by two engineirs.",
        "They are planning to visit the museum tomorow.",
        "The economy has been growing rapidli for two years.",
        "He always forgets to bring his notebook to the meetingg.",
        "The children were playing in the prak.",
        "The goverment will invest in renewable energy.",
    ],
    "词序": [
        "The company announced a new product last week the.",
        "She has lived in Beijing three years for.",
        "The report was written by engineers two.",
        "They are planning to visit tomorrow the museum.",
        "The economy has been growing for two years rapidly.",
        "He forgets always to bring his notebook to the meeting.",
        "In the park the children were playing.",
        "The government will in renewable energy invest.",
    ],
}

HARD = [   # 每条含 2 个错误（跨类型组合）
    ("The company have announced new product last week.", "The company announced a new product last week."),
    ("She have lived at Beijing for three years.", "She has lived in Beijing for three years."),
    ("The report were written from two engineers.", "The report was written by two engineers."),
    ("They is planning to visit museum tomorrow.", "They are planning to visit the museum tomorrow."),
    ("The economy have been growing rapidli for two years.", "The economy has been growing rapidly for two years."),
    ("He always forget to bring his notebook at the meeting.", "He always forgets to bring his notebook to the meeting."),
    ("The children was playing in park.", "The children were playing in the park."),
    ("Government will invest on renewable energy.", "The government will invest in renewable energy."),
]
PSEUDO = [  # 语法正确但"合法少见"的用法：看模型会不会乱改（假阳性风险）
    "The staff are working hard on the project.",
    "Everyone brought their own lunch.",
    "He is one of the students who have arrived.",
    "Neither of the answers are correct.",
    "I could of course help you with that.",
    "The data was collected in 1998.",
]

CN_ERRORS = [
    "他把书看完了，然后去睡觉了。",                      # 干净对照 1
    "书被他把看完了。",
    "他看书完了。",
    "他对这个问题很深感兴趣。",
    "我们讨论了关于这个问题。",
    "这篇文章的内容非常地很丰富。",                    # 干净对照 2
]

PROMPT = ("Correct the grammar of each numbered sentence below. "
          "Output ONLY the corrected sentences, one per line, "
          "keeping the numbering as \"N. sentence\".")


def call_batch(items, key):
    numbered = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(items))
    resp = requests.post(
        API_URL,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={"model": MODEL, "temperature": 0, "max_tokens": 1024,
              "messages": [{"role": "user", "content": f"{PROMPT}\n\n{numbered}"}]},
        timeout=60,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"API {resp.status_code}: {resp.text[:200]}")
    content = resp.json()["choices"][0]["message"]["content"]
    lines = {}
    for ln in content.splitlines():
        m = re.match(r"^\s*(\d+)[.、:：)\]]?\s*(.*)$", ln.strip())
        if m:
            lines[int(m.group(1))] = m.group(2).strip()
    return [lines.get(i + 1, "") for i in range(len(items))]


def diff_words(a, b):
    """词级编辑操作数（粗粒度：用 difflib 的 opcode 数，只数非 equal 块）"""
    return sum(1 for op in difflib.SequenceMatcher(None, a, b).get_opcodes() if op[0] != "equal")


def main():
    key = load_api_key()
    log(f"API={API_URL} model={MODEL} temperature=0")
    out = {"english_by_type": {}, "english_clean": [], "chinese": []}

    for etype, items in ERRORS.items():
        t0 = time.time()
        fixed = call_batch(items, key)
        perfect = improved = worse = over_edit = 0
        rows = []
        for base, inp, oup in zip(BASE, items, fixed):
            d_io = diff_words(inp, oup)      # 输入→输出 编辑数
            d_ib = diff_words(inp, base)     # 输入→基准 编辑数（理论最少编辑）
            d_bo = diff_words(base, oup)     # 基准→输出 编辑数（0=完美）
            if oup == base:
                perfect += 1
            if d_bo < d_ib:
                improved += 1
            if d_bo > d_ib:
                worse += 1
            if d_bo > 0:
                over_edit += 1               # 改完仍与基准有差异（含改错与多余改动）
            rows.append({"input": inp, "output": oup, "base": base,
                         "edits_in_out": d_io, "edits_in_base": d_ib, "edits_base_out": d_bo})
        out["english_by_type"][etype] = {
            "perfect": f"{perfect}/{len(items)}",
            "improved": f"{improved}/{len(items)}",
            "worse": f"{worse}/{len(items)}",
            "over_edited": f"{over_edit}/{len(items)}",
            "rows": rows,
        }
        log(f"[{etype}] 精确修复 {perfect}/{len(items)}  改进 {improved}/{len(items)}  "
            f"改差 {worse}/{len(items)}  与基准仍有差异(过度修改) {over_edit}/{len(items)}  "
            f"({time.time()-t0:.1f}s)")
        for r in rows:
            if r["edits_base_out"] > 0:
                log(f"    ! {r['input']} -> {r['output']}   [基准: {r['base']}]")

    # 干净句对照：应该原样返回
    t0 = time.time()
    fixed = call_batch(BASE, key)
    unchanged = sum(1 for b, o in zip(BASE, fixed) if o == b)
    out["english_clean"] = {"unchanged": f"{unchanged}/{len(BASE)}",
                            "rows": [{"base": b, "output": o} for b, o in zip(BASE, fixed)]}
    log(f"[干净句对照] 原样返回 {unchanged}/{len(BASE)} ({time.time()-t0:.1f}s)")
    for b, o in zip(BASE, fixed):
        if o != b:
            log(f"    ! 乱改: {b} -> {o}")

    # 双错误句：更接近真实学习者文本
    t0 = time.time()
    hard_in = [h[0] for h in HARD]
    fixed = call_batch(hard_in, key)
    perfect = sum(1 for (_, b), o in zip(HARD, fixed) if o == b)
    improved = sum(1 for (i, b), o in zip(HARD, fixed) if diff_words(b, o) < diff_words(i, o))
    out["english_hard"] = {"perfect": f"{perfect}/{len(HARD)}", "improved": f"{improved}/{len(HARD)}",
                           "rows": [{"input": i, "output": o, "base": b} for (i, b), o in zip(HARD, fixed)]}
    log(f"[双错误句] 精确修复 {perfect}/{len(HARD)}  有改进 {improved}/{len(HARD)} ({time.time()-t0:.1f}s)")
    for (i, b), o in zip(HARD, fixed):
        if o != b:
            log(f"    ! {i} -> {o}   [基准: {b}]")

    # 合法少见用法：假阳性风险
    t0 = time.time()
    fixed = call_batch(PSEUDO, key)
    unchanged = sum(1 for i, o in zip(PSEUDO, fixed) if o == i)
    out["english_pseudo"] = {"unchanged": f"{unchanged}/{len(PSEUDO)}",
                             "rows": [{"input": i, "output": o} for i, o in zip(PSEUDO, fixed)]}
    log(f"[合法少见用法] 原样保留 {unchanged}/{len(PSEUDO)} ({time.time()-t0:.1f}s)")
    for i, o in zip(PSEUDO, fixed):
        if o != i:
            log(f"    ! 被改: {i} -> {o}")

    # 中文对比（同样提示词，4 条错误句 + 2 条干净句）
    t0 = time.time()
    fixed = call_batch(CN_ERRORS, key)
    out["chinese"] = [{"input": i, "output": o} for i, o in zip(CN_ERRORS, fixed)]
    log(f"[中文对照] ({time.time()-t0:.1f}s)")
    for i, o in zip(CN_ERRORS, fixed):
        log(f"    {i}  ->  {o}")

    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "gec_demo.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    with open(os.path.join(RESULTS, "gec_demo_log.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines))
    log(f"\n[saved] {os.path.join(RESULTS, 'gec_demo.json')}")


if __name__ == "__main__":
    main()
