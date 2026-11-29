# -*- coding: utf-8 -*-
"""四种调用协议、验证器、聚合器、裁判、术语检索的全部提示模板。"""

SYSTEM_STD = (
    "你是 ISO 技术标准文档的资深英译中翻译。将用户给出的英文句子翻译成规范的中文："
    "术语准确、数字与单位保持原样、否定与条件忠实、情态动词按标准惯例"
    "（shall→应，shall not→不应，may→可，should→宜，must→必须，must not→不得）。"
    "只输出译文本身，不要任何解释或前后缀。"
)


def p1_messages(src):
    return [{"role": "system", "content": SYSTEM_STD},
            {"role": "user", "content": "请翻译下面的英文句子：\n\n" + src}]


DECOMPOSE_SYS = (
    "你是翻译约束分析器。分析英文技术标准句子在翻译成中文时必须保持的约束。"
    "输出 JSON，字段：terms（需要术语对照的单词/短语及建议译法，列表）、"
    "numbers（出现的数字与单位，列表）、negation（否定表达，列表）、"
    "conditions（条件/前提，列表）、modals（情态动词及建议译法，列表）。"
    "只输出 JSON，不要其他文字。"
)


def p2_decompose_messages(src):
    return [{"role": "system", "content": DECOMPOSE_SYS},
            {"role": "user", "content": "句子：" + src}]


def p2_translate_messages(src, constraints_json):
    sys = SYSTEM_STD + "\n\n本次翻译的约束清单（必须遵守）：\n" + constraints_json
    return [{"role": "system", "content": sys},
            {"role": "user", "content": "请按约束清单翻译下面的英文句子：\n\n" + src}]


GEN_DIVERSE_SYS = (
    "你是 ISO 技术标准文档的资深英译中翻译。请给出一个完整、准确、通顺的中文译文，"
    "注意术语、数字与单位、否定、条件、情态动词（shall→应，may→可，should→宜，must→必须）。"
    "只输出译文本身。"
)


def p3_candidate_messages(src, i):
    return [{"role": "system", "content": GEN_DIVERSE_SYS},
            {"role": "user", "content": "请翻译下面的英文句子（第 %d 份独立译文）：\n\n%s" % (i, src)}]


AGG_SYS = (
    "你是译文总编。下面是同一英文源句的多份候选中文译文。请交叉比对，输出一条最优译文："
    "保留各候选译得正确的部分，修正你能确认的错误；如有分歧，以忠实于源句的译法为准。"
    "只输出最终译文本身，不要解释。"
)


def p3_aggregate_messages(src, candidates):
    user = "英文源句：\n%s\n\n候选译文：\n" % src
    for i, c in enumerate(candidates, 1):
        user += "[%d] %s\n" % (i, c)
    return [{"role": "system", "content": AGG_SYS}, {"role": "user", "content": user}]


VERIFY_SYS = (
    "你是译文验证器。给定英文源句与若干候选中文译文，逐条检查是否完整忠实："
    "关键术语是否准确、数字与单位是否保持、否定与条件是否忠实、情态动词译法是否符合标准惯例"
    "（shall→应，may→可，should→宜，must→必须）、有无漏译或增译。"
    "输出 JSON 数组，每项：{\"id\": 候选编号, \"verdict\": \"pass\"|\"fail\", \"issues\": [问题简述列表]}。"
    "只输出 JSON 数组。"
)


def p4_verify_messages(src, candidates):
    user = "英文源句：\n%s\n\n候选译文（编号 1-%d）：\n" % (src, len(candidates))
    for i, c in enumerate(candidates, 1):
        user += "[%d] %s\n" % (i, c)
    return [{"role": "system", "content": VERIFY_SYS}, {"role": "user", "content": user}]


GLOSSARY_SYS = (
    "你是 ISO 标准文档翻译员。你可以使用一份术语表，但每人只允许查询一次。"
    "先判断句子中哪些术语/情态动词需要查表（最多 5 个），输出 JSON：{\"queries\": [词或短语]}；"
    "只输出 JSON，不要其他文字。"
)


def p5_query_messages(src):
    return [{"role": "system", "content": GLOSSARY_SYS},
            {"role": "user", "content": "英文句子：" + src}]


def p5_translate_messages(src, glossary_hits):
    sys = SYSTEM_STD
    if glossary_hits:
        sys += "\n\n术语表查询结果（仅这些可用）：\n" + "\n".join(
            "- %s: %s" % (k, v) for k, v in glossary_hits.items())
    else:
        sys += "\n\n术语表查询结果：所查词均未收录。"
    return [{"role": "system", "content": sys},
            {"role": "user", "content": "请翻译：\n\n" + src}]


JUDGE_SYS = (
    "你是翻译质量评审员。给定英文源句、中文参考译文（高质量人工译文）和若干候选译文，"
    "逐条判断每个候选是否“合格”。合格标准：忠实、完整地传达源句全部关键约束"
    "（术语、数字与单位、否定、条件、情态），无语义错误。"
    "情态动词译法必须正确：shall 的强制意味不得丢失（如“shall be used”必须体现“应”，"
    "译成“用于/应用于”视为不合格），may→可、should→宜、must→必须。"
    "表达欠通顺但语义与约束完全正确仍算合格。"
    "输出 JSON 数组：[{\"id\": 编号, \"verdict\": \"pass\"|\"fail\", \"reason\": 一句话理由}]。"
    "只输出 JSON 数组。"
)


def judge_messages(src, ref, items):
    user = "英文源句：\n%s\n\n参考译文：\n%s\n\n候选译文：\n" % (src, ref)
    for k, c in items:
        user += "[%s] %s\n" % (k, c)
    return [{"role": "system", "content": JUDGE_SYS}, {"role": "user", "content": user}]
