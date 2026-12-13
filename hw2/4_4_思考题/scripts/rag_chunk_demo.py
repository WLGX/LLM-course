# -*- coding: utf-8 -*-
"""
P48 文本分段思考题 · 补充实验（改进轮）：分段对 RAG 检索的影响
- 从人民日报 1998-01 原始语料（GBK，带标点）按文章聚合出 100 篇长文；
- 每篇取一个"查询片段"（模拟用户针对某段内容的提问），在四种分段策略切出的块里做 TF-IDF 检索；
- 评测：命中块是否属于来源文章（hit@1 / hit@3 / MRR）。
四种策略：整篇不切 / 固定 300 字不重叠 / 固定 300 字重叠 50 / 句界贪心分块（~300 字）。
运行：PYTHONIOENCODING=utf-8 python rag_chunk_demo.py
输出：../results/rag_chunk_demo.json 与 ../results/rag_chunk_demo_log.txt
"""
import io, sys, os, re, json, random

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
RAW_CORPUS = os.path.join(HERE, "..", "..", "..", "1998-上半年-带音(1)",
                          "1998-上半年-带音", "1998-01-2003版-带音.txt")

random.seed(42)
log_lines = []
def log(m=""):
    log_lines.append(str(m)); print(m)

CN_END = re.compile(r"[。！？…!?]+[」』”\"'）)]*")


# ---------------- 读原始语料并按文章聚合 ----------------
def load_articles(max_docs=None):
    arts = {}
    with open(RAW_CORPUS, encoding="gbk", errors="replace") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            m = re.match(r"^(\d{8}-\d{2}-\d{3})-\d+\s+(.*)$", ln)
            if not m:
                continue
            aid, body = m.group(1), m.group(2)
            body = re.sub(r"\{[^}]*\}", "", body)      # 去注音
            body = re.sub(r"\s+", "", body)            # 去空白
            arts.setdefault(aid, []).append(body)
    docs = [("".join(v)) for v in arts.values()]
    docs = [d for d in docs if len(d) >= 400]          # 只要长文
    if max_docs:
        docs = random.sample(docs, max_docs)
    return docs


# ---------------- 四种分段策略 ----------------
def split_whole(doc):
    return [doc]

def split_fixed(doc, size=300):
    return [doc[i:i + size] for i in range(0, len(doc), size)]

def split_fixed_overlap(doc, size=300, overlap=50):
    step = size - overlap
    return [doc[i:i + size] for i in range(0, max(1, len(doc) - overlap), step)]

def split_sentence(doc, target=300):
    """句界贪心：按句末标点切句，往块里装句直到接近 target 字；单句超长则强制按 target 切开。"""
    raw_sents = [s for s in CN_END.split(doc) if s]
    sents = []
    for s in raw_sents:                    # 单句超长时强制切
        while len(s) > target * 1.5:
            sents.append(s[:target]); s = s[target:]
        sents.append(s)
    chunks, cur = [], ""
    for s in sents:
        if cur and len(cur) + len(s) > target:
            chunks.append(cur); cur = s
        else:
            cur += s
    if cur:
        chunks.append(cur)
    return chunks

STRATEGIES = {
    "whole": split_whole,
    "fixed300": split_fixed,
    "fixed300_ov50": split_fixed_overlap,
    "sent300": split_sentence,
}


def make_query(doc):
    """取文章 40% 位置处约 30 字的片段当查询（模拟"针对这一段内容的提问"）。"""
    start = int(len(doc) * 0.4)
    q = doc[start:start + 30].strip("。！？…!?，,；;：:、 \n")
    return q


def main():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    docs = load_articles(100)
    log(f"读入长文 {len(docs)} 篇（≥400 字符），平均长度 {sum(len(d) for d in docs)/len(docs):.0f} 字符")
    queries, spans = [], []   # spans: 每篇"答案片段"=查询位置前后各扩 50 字
    for d in docs:
        start = int(len(d) * 0.4)
        queries.append(d[start:start + 30].strip("。！？…!?，,；;：:、 \n"))
        lo = max(0, start - 50)
        hi = min(len(d), start + 30 + 50)
        spans.append((lo, hi))
    log(f"查询片段平均 {sum(len(q) for q in queries)/len(queries):.0f} 字符（取每篇 40% 位置处）")
    log("评测口径：检索到 top-1 块后，看它对『答案片段（查询前后各 50 字）』的覆盖率与块内答案密度\n")

    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), sublinear_tf=True)
    out = {"docs": len(docs), "avg_doc_len": round(sum(len(d) for d in docs) / len(docs), 0)}
    for name, fn in STRATEGIES.items():
        chunks, parent, bounds = [], [], []   # bounds: 每块在原文中的 (lo,hi)
        for i, d in enumerate(docs):
            pos = 0
            for c in fn(d):
                chunks.append(c); parent.append(i)
                bounds.append((pos, pos + len(c)))
                pos += len(c)
        Q = vec.fit_transform(chunks)        # 用"块集合"建词表与 IDF，模拟实际检索库
        qm = vec.transform(queries)
        sims = cosine_similarity(qm, Q)
        hit1 = 0.0
        covs, precs, f1s = [], [], []
        for i in range(len(queries)):
            j = int(sims[i].argmax())
            if parent[j] == i:
                hit1 += 1
            lo, hi = spans[i]
            clo, chi = max(lo, bounds[j][0]), min(hi, bounds[j][1])
            inter = max(0, chi - clo)
            cov = inter / (hi - lo)                      # 答案片段被块覆盖的比例
            prec = inter / max(1, bounds[j][1] - bounds[j][0])   # 块内答案密度
            covs.append(cov); precs.append(prec)
            f1s.append(2 * cov * prec / (cov + prec) if cov + prec > 0 else 0.0)
        n = len(queries)
        row = {
            "chunks_per_doc": round(len(chunks) / n, 2),
            "hit1": round(hit1 / n, 4),
            "answer_coverage": round(sum(covs) / n, 4),
            "answer_density": round(sum(precs) / n, 4),
            "f1_cover_density": round(sum(f1s) / n, 4),
        }
        out[name] = row
        log(f"[{name:14s}] 块/篇 {row['chunks_per_doc']:5.2f} | hit@1 {row['hit1']:.3f} | "
            f"答案覆盖率 {row['answer_coverage']:.3f} | 块内答案密度 {row['answer_density']:.3f} | F1 {row['f1_cover_density']:.3f}")
    log("\n样例查询（前 3 条）:")
    for q in queries[:3]:
        log(f"  | {q}")

    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "rag_chunk_demo.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    with open(os.path.join(RESULTS, "rag_chunk_demo_log.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines))
    log(f"\n[saved] {os.path.join(RESULTS, 'rag_chunk_demo.json')}")


if __name__ == "__main__":
    main()
