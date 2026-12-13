# -*- coding: utf-8 -*-
"""
P13 深化实验（改进轮二）：最小编辑约束的提示词消融——能否压住假阳性？
gec_demo.py 发现强模型对"正确但少见用法"有 3/6 假阳性。本脚本用三种提示词
在同一批句子上重跑，检验把"最小编辑/正确句原样返回"约束写进提示词（或加
few-shot 示例）能否在保持修复率的同时压低假阳性：
  P0 = 裸指令（基线，与 gec_demo.py 相同）
  P1 = P0 + 最小编辑约束（只做必要修改、不改语义/风格、正确句原样返回）
  P2 = P1 + 2 个 few-shot 示例（1 错句→最小修复；1 合法少见用法→原样）
批次：PSEUDO 6 条合法少见用法 + CLEAN 8 条干净句 + HARD 8 条双错误 + TRIPLE 4 条三错误
用法：PYTHONIOENCODING=utf-8 python gec_prompt_ablation.py（需 E:/LLM-course/.env）
输出：../results/gec_ablation.json 与 ../results/gec_ablation_log.txt
"""
import io, sys, os, json, re, time, difflib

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
HARD = [   # 双错误（与 gec_demo.py 同批）
    ("The company have announced new product last week.", "The company announced a new product last week."),
    ("She have lived at Beijing for three years.", "She has lived in Beijing for three years."),
    ("The report were written from two engineers.", "The report was written by two engineers."),
    ("They is planning to visit museum tomorrow.", "They are planning to visit the museum tomorrow."),
    ("The economy have been growing rapidli for two years.", "The economy has been growing rapidly for two years."),
    ("He always forget to bring his notebook at the meeting.", "He always forgets to bring his notebook to the meeting."),
    ("The children was playing in park.", "The children were playing in the park."),
    ("Government will invest on renewable energy.", "The government will invest in renewable energy."),
]
PSEUDO = [  # 语法正确但"合法少见"的用法（假阳性风险批）
    "The staff are working hard on the project.",
    "Everyone brought their own lunch.",
    "He is one of the students who have arrived.",
    "Neither of the answers are correct.",
    "I could of course help you with that.",
    "The data was collected in 1998.",
]
TRIPLE = [  # 三错误句（错误密度梯度：1→2→3）
    ("The company have announced new product on last week.", "The company announced a new product last week."),
    ("She have lived at Beijing for three yeers.", "She has lived in Beijing for three years."),
    ("The report were written from two engineirs.", "The report was written by two engineers."),
    ("They is planning to visit museum on tomorrow.", "They are planning to visit the museum tomorrow."),
]

PROMPTS = {
    "P0_bare": ("Correct the grammar of each numbered sentence below. "
                "Output ONLY the corrected sentences, one per line, "
                "keeping the numbering as \"N. sentence\"."),
    "P1_minimal": ("Correct the grammar of each numbered sentence below. "
                   "Make only the minimal necessary corrections: do not rewrite sentences, "
                   "do not change meaning, wording or style, and output sentences that are "
                   "already correct exactly as they are. "
                   "Output ONLY the corrected sentences, one per line, "
                   "keeping the numbering as \"N. sentence\"."),
    "P2_fewshot": ("Correct the grammar of each numbered sentence below. "
                   "Make only the minimal necessary corrections: do not rewrite sentences, "
                   "do not change meaning, wording or style, and output sentences that are "
                   "already correct exactly as they are. "
                   "Examples:\n"
                   "1. She go to school every day.\n"
                   "1. She goes to school every day.\n"
                   "2. The team are playing well.\n"
                   "2. The team are playing well.\n"
                   "Output ONLY the corrected sentences, one per line, "
                   "keeping the numbering as \"N. sentence\"."),
}


def call_batch(items, key, prompt):
    numbered = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(items))
    resp = requests.post(
        API_URL,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={"model": MODEL, "temperature": 0, "max_tokens": 1024,
              "messages": [{"role": "user", "content": f"{prompt}\n\n{numbered}"}]},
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
    return sum(1 for op in difflib.SequenceMatcher(None, a, b).get_opcodes() if op[0] != "equal")


def main():
    key = load_api_key()
    log(f"API={API_URL} model={MODEL} temperature=0")
    out = {}
    for pname, prompt in PROMPTS.items():
        t0 = time.time()
        log(f"\n===== {pname} =====")
        row = {"prompt": prompt}

        # PSEUDO：假阳性率（被改动比例）
        fixed = call_batch(PSEUDO, key, prompt)
        unchanged = sum(1 for i, o in zip(PSEUDO, fixed) if o == i)
        row["pseudo_unchanged"] = f"{unchanged}/{len(PSEUDO)}"
        row["pseudo_false_positive"] = round(1 - unchanged / len(PSEUDO), 4)
        log(f"[PSEUDO 合法少见用法] 原样保留 {unchanged}/{len(PSEUDO)}")
        for i, o in zip(PSEUDO, fixed):
            if o != i:
                log(f"    ! 被改: {i} -> {o}")

        # CLEAN：干净句保真
        fixed = call_batch(BASE, key, prompt)
        unchanged = sum(1 for b, o in zip(BASE, fixed) if o == b)
        row["clean_unchanged"] = f"{unchanged}/{len(BASE)}"
        log(f"[CLEAN 干净句] 原样保留 {unchanged}/{len(BASE)}")
        for b, o in zip(BASE, fixed):
            if o != b:
                log(f"    ! 被改: {b} -> {o}")

        # HARD：双错误修复
        fixed = call_batch([h[0] for h in HARD], key, prompt)
        perfect = sum(1 for (_, b), o in zip(HARD, fixed) if o == b)
        improved = sum(1 for (i, b), o in zip(HARD, fixed) if diff_words(b, o) < diff_words(i, o))
        over = sum(1 for (i, b), o in zip(HARD, fixed) if diff_words(b, o) > diff_words(i, b))
        row["hard_perfect"] = f"{perfect}/{len(HARD)}"
        row["hard_improved"] = f"{improved}/{len(HARD)}"
        row["hard_worse"] = f"{over}/{len(HARD)}"
        log(f"[HARD 双错误] 精确修复 {perfect}/{len(HARD)} 有改进 {improved}/{len(HARD)} 改差 {over}/{len(HARD)}")
        for (i, b), o in zip(HARD, fixed):
            if o != b:
                log(f"    ! {i} -> {o}   [基准: {b}]")

        # TRIPLE：三错误修复（错误密度梯度）
        fixed = call_batch([t[0] for t in TRIPLE], key, prompt)
        perfect = sum(1 for (_, b), o in zip(TRIPLE, fixed) if o == b)
        improved = sum(1 for (i, b), o in zip(TRIPLE, fixed) if diff_words(b, o) < diff_words(i, o))
        row["triple_perfect"] = f"{perfect}/{len(TRIPLE)}"
        row["triple_improved"] = f"{improved}/{len(TRIPLE)}"
        log(f"[TRIPLE 三错误] 精确修复 {perfect}/{len(TRIPLE)} 有改进 {improved}/{len(TRIPLE)}")
        for (i, b), o in zip(TRIPLE, fixed):
            if o != b:
                log(f"    ! {i} -> {o}   [基准: {b}]")

        out[pname] = row
        log(f"({time.time()-t0:.1f}s)")

    # 汇总表
    log("\n===== 汇总 =====")
    log(f"{'提示词':12s} {'PSEUDO保留':>10s} {'CLEAN保留':>10s} {'HARD修复':>9s} {'TRIPLE修复':>11s}")
    for pname, row in out.items():
        log(f"{pname:12s} {row['pseudo_unchanged']:>10s} {row['clean_unchanged']:>10s} "
            f"{row['hard_perfect']:>9s} {row['triple_perfect']:>11s}")

    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "gec_ablation.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    with open(os.path.join(RESULTS, "gec_ablation_log.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines))
    log(f"\n[saved] {os.path.join(RESULTS, 'gec_ablation.json')}")


if __name__ == "__main__":
    main()
