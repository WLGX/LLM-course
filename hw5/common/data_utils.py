# -*- coding: utf-8 -*-
"""数据加载、固定划分、术语表。"""
import json
import os
import random

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")

# ISO/语言资源标准类术语与情态动词对照（自建小型术语表，供 6.1 进阶"只开放一次检索"与 6.3 规则检查用）
GLOSSARY = {
    "shall": "应（标准中的强制性要求；shall not 译“不应”，旧版曾译“不得”）",
    "shall not": "不应（强制性禁止）",
    "may": "可（表示允许）",
    "may not": "不可/不得（表示不允许）",
    "should": "宜（表示推荐；should not 译“不宜”）",
    "should not": "不宜（不推荐）",
    "must": "必须（绝对要求）",
    "must not": "不得（绝对禁止）",
    "is required to": "须/应（表示要求）",
    "normative": "规范性（标准中必须遵守的部分）",
    "informative": "资料性（标准中仅供参考的部分）",
    "annex": "附录（normative annex 规范性附录，informative annex 资料性附录）",
    "appendix": "附录",
    "clause": "条/章（标准文本结构单位）",
    "subclause": "分条",
    "conformance": "一致性（与标准的符合程度）",
    "compliance": "符合性",
    "requirement": "要求",
    "provision": "规定/条款",
    "scope": "范围",
    "terms and definitions": "术语和定义",
    "normative references": "规范性引用文件",
    "unless otherwise specified": "除非另有规定",
    "in accordance with": "按照/依据",
    "subject to": "需符合……的规定/受……约束",
    "tolerance": "容差/公差",
    "threshold": "阈值/临界值",
    "deviation": "偏差/偏离",
}


def load_correct():
    with open(os.path.join(DATA_DIR, "correct_translations.json"), encoding="utf-8") as f:
        return json.load(f)


def load_errors():
    with open(os.path.join(DATA_DIR, "translation_errors.json"), encoding="utf-8") as f:
        return json.load(f)


def load_polish():
    with open(os.path.join(DATA_DIR, "contextual_polish.json"), encoding="utf-8") as f:
        return json.load(f)


def make_splits(seed=42, dev_n=24, test_n=20, reserve_n=16, lo=60, hi=600):
    """从 correct_translations.json 固定抽样 dev/test/reserve（按原文去重）。"""
    rows = load_correct()
    seen = {}
    for r in rows:
        src = (r["原文"] or "").strip()
        ref = (r["译文"] or "").strip()
        if not (lo <= len(src) <= hi):
            continue
        if src not in seen:
            seen[src] = ref
    keys = sorted(seen)
    rng = random.Random(seed)
    rng.shuffle(keys)
    out = {}
    plan = [("dev", dev_n), ("test", test_n), ("reserve", reserve_n)]
    idx = 0
    for name, n in plan:
        out[name] = []
        for i in range(n):
            src = keys[idx]
            out[name].append({"id": "%s-%02d" % (name, i), "src": src, "ref": seen[src]})
            idx += 1
    with open(os.path.join(DATA_DIR, "split.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    return out


def load_split():
    p = os.path.join(DATA_DIR, "split.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return make_splits()


def pick_shift_sentences(n=10, seed=7, lo=60, hi=500):
    """从 translation_errors.json 抽分布变化检验用难例（原文+正确翻译做裁判参照）。"""
    rows = load_errors()
    pool = []
    for r in rows:
        src = (r["原始英文句子"] or "").strip()
        ref = (r["正确翻译"] or "").strip()
        if lo <= len(src) <= hi and src and ref:
            pool.append({"src": src, "ref": ref})
    rng = random.Random(seed)
    rng.shuffle(pool)
    out = pool[:n]
    for i, it in enumerate(out):
        it["id"] = "shift-%02d" % i
    return out
