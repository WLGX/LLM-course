# -*- coding: utf-8 -*-
"""JSON 解析、候选选择规则、规则检查器（供 6.3/6.4-2 复用）。"""
import json
import re


def parse_json(text):
    """宽松解析模型输出中的 JSON。"""
    t = (text or "").strip()
    t = re.sub(r"^```[a-zA-Z]*\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    try:
        return json.loads(t)
    except Exception:
        pass
    for op, cl in (("{", "}"), ("[", "]")):
        i, j = t.find(op), t.rfind(cl)
        if i != -1 and j > i:
            try:
                return json.loads(t[i:j + 1])
            except Exception:
                continue
    return None


def _norm_id(vid):
    """候选编号归一化：int 直接用；字符串取前导整数（兼容 "1-1"、"2" 等回显）。"""
    if isinstance(vid, int):
        return vid
    if isinstance(vid, str):
        m = re.match(r"^\s*(\d+)", vid)
        if m:
            return int(m.group(1))
    return None


def select_by_verifier(verdicts, n):
    """P4 选择规则（确定性）：先取 pass，issue 最少者优先，并列取编号最小；无 pass 时取 issue 最少者并标 no_pass。"""
    verdicts = verdicts or []
    best, best_n, no_pass = None, None, True
    for v in verdicts:
        vid = _norm_id(v.get("id"))
        if vid is None or not (1 <= vid <= n):
            continue
        issues = len(v.get("issues") or [])
        passes = (v.get("verdict") == "pass")
        if passes:
            no_pass = False
        score = (0 if passes else 1, issues, vid)
        if best is None or score < best:
            best, best_n = score, vid
    return best_n, no_pass


def _norm_digits(s):
    full = str.maketrans("０１２３４５６７８９．，", "0123456789.,")
    return s.translate(full)


_NUM_STOP = {"for", "of", "the", "in", "to", "and", "or", "a", "an", "is", "be", "are",
             "with", "on", "at", "by", "from", "as", "if", "it", "per", "that", "this"}


def rule_check(src, cand, glossary=None):
    """程序化规则检查（无参考译文）。返回 (critical_flags, warnings, detail)。

    critical（触发决策动作）：数字/单位缺失、情态动词译法可疑
    warning（只记录，不停止）：英文残留（多为应保留的类名/规范名）、长度异常
    """
    critical, warnings, detail = [], [], {}
    c = _norm_digits(cand or "")
    s = _norm_digits(src or "")
    # 数字必须逐字保留；单位（数字后 1-3 字母、非停用词）单独检查，允许语序调整
    nums = re.findall(r"\d+(?:[.,]\d+)*", s)
    missing = [x for x in nums if x not in c]
    detail["missing_numbers"] = missing
    unit_missing = []
    for m in re.finditer(r"(\d+(?:[.,]\d+)*)\s?([a-zA-Z%℃°µ]{1,3})(?![a-zA-Z])", s):
        num, unit = m.groups()
        if unit.lower() in _NUM_STOP:
            continue
        if num in c and unit not in c:
            unit_missing.append(num + " " + unit)
    if missing:
        critical.append("数字缺失:%s" % ",".join(missing[:4]))
    elif unit_missing:
        critical.append("单位缺失:%s" % ",".join(unit_missing[:4]))
    detail["missing_units"] = unit_missing
    # 情态动词
    modal_map = [
        (r"\bshall\s+not\b", "不应"),
        (r"\bmust\s+not\b", "不得"),
        (r"\bshall\b", "应"),
        (r"\bmust\b", "必须"),
        (r"\bshould\s+not\b", "不宜"),
        (r"\bshould\b", "宜"),
        (r"\bmay\s+not\b", "不可"),
        (r"\bmay\b", "可"),
    ]
    modal_hits = []
    for pat, exp in modal_map:
        if re.search(pat, s):
            modal_hits.append((pat.replace(r"\b", ""), exp))
    detail["modals"] = [m[0] for m in modal_hits]
    if modal_hits and any(exp not in c for _, exp in modal_hits):
        critical.append("情态动词译法可疑:%s" % ",".join(m[0] for m in modal_hits))
    # 英文残留（>=5 个连续拉丁字母的词；先去掉 XML/占位标签再检查）——多为应保留的类名，仅警示
    c_no_tag = re.sub(r"<[^>]+>", " ", c)
    latin = re.findall(r"[A-Za-z]{5,}", c_no_tag)
    detail["latin_leftover"] = latin
    if latin:
        warnings.append("英文残留:%s" % ",".join(latin[:3]))
    # 长度
    if s and c:
        r = len(c) / len(s)
        detail["len_ratio"] = round(r, 2)
        if r < 0.2 or r > 6:
            warnings.append("长度异常")
    return critical, warnings, detail
