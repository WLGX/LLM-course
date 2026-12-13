# -*- coding: utf-8 -*-
"""
4.4 深化实验（改进轮二）：检索方法 × 分块策略交互
rag_chunk_demo.py 的结论（句界贪心最好、重叠在 top-1 口径下有害）是在 TF-IDF
词面检索下得的。本脚本加入两种基于词向量的语义检索（词向量均值 / IDF 加权均值），
在同样四种分块策略 × 同 100 篇长文上重跑，检验：
  (1) 语义检索下 hit@1 是否不再恒为 1（词面必中天花板被打破）；
  (2) 重叠是否有害是否取决于检索器类型（交互效应）；
  (3) 句界贪心分块是否在两种检索范式下都最优。
用法：python rag_retrieval_interaction.py（需 4_2/models/w2v_sg_d100.model 与 jieba）
输出：../results/rag_retrieval_interaction.json 与 log
"""
import io, sys, os, re, json, random

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
RAW_CORPUS = os.path.join(HERE, "..", "..", "..", "1998-上半年-带音(1)",
                          "1998-上半年-带音", "1998-01-2003版-带音.txt")
W2V_MODEL = os.path.join(HERE, "..", "..", "4_2", "models", "w2v_sg_d100.model")

random.seed(42)
log_lines = []
def log(m=""):
    log_lines.append(str(m)); print(m)

CN_END = re.compile(r"[。！？…!?]+[」』”\"'）)]*")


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
            body = re.sub(r"\{[^}]*\}", "", body)
            body = re.sub(r"\s+", "", body)
            arts.setdefault(aid, []).append(body)
    docs = ["".join(v) for v in arts.values()]
    docs = [d for d in docs if len(d) >= 400]
    if max_docs:
        docs = random.sample(docs, max_docs)
    return docs


def split_whole(doc):
    return [doc]

def split_fixed(doc, size=300):
    return [doc[i:i + size] for i in range(0, len(doc), size)]

def split_fixed_overlap(doc, size=300, overlap=50):
    step = size - overlap
    return [doc[i:i + size] for i in range(0, max(1, len(doc) - overlap), step)]

def split_sentence(doc, target=300):
    raw_sents = [s for s in CN_END.split(doc) if s]
    sents = []
    for s in raw_sents:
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


def evaluate(retriever_name, sims, queries, spans, bounds, parent, chunks):
    hit1, covs, precs, f1s = 0.0, [], [], []
    for i in range(len(queries)):
        j = int(sims[i].argmax())
        if parent[j] == i:
            hit1 += 1
        lo, hi = spans[i]
        clo, chi = max(lo, bounds[j][0]), min(hi, bounds[j][1])
        inter = max(0, chi - clo)
        cov = inter / (hi - lo)
        prec = inter / max(1, bounds[j][1] - bounds[j][0])
        covs.append(cov); precs.append(prec)
        f1s.append(2 * cov * prec / (cov + prec) if cov + prec > 0 else 0.0)
    n = len(queries)
    return {"hit1": round(hit1 / n, 4),
            "answer_coverage": round(sum(covs) / n, 4),
            "answer_density": round(sum(precs) / n, 4),
            "f1_cover_density": round(sum(f1s) / n, 4)}


def main():
    import numpy as np
    import jieba
    from gensim.models import Word2Vec
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    docs = load_articles(100)
    log(f"读入长文 {len(docs)} 篇（≥400 字符），平均长度 {sum(len(d) for d in docs)/len(docs):.0f} 字符")

    queries, spans = [], []
    for d in docs:
        start = int(len(d) * 0.4)
        queries.append(d[start:start + 30].strip("。！？…!?，,；;：:、 \n"))
        lo = max(0, start - 50)
        hi = min(len(d), start + 30 + 50)
        spans.append((lo, hi))

    w2v = Word2Vec.load(W2V_MODEL)
    log(f"加载词向量 {W2V_MODEL}（词表 {len(w2v.wv):,}）")

    # 预切分所有策略（分块与边界固定，只换检索器）
    corpus = {}
    for name, fn in STRATEGIES.items():
        chunks, parent, bounds = [], [], []
        for i, d in enumerate(docs):
            pos = 0
            for c in fn(d):
                chunks.append(c); parent.append(i)
                bounds.append((pos, pos + len(c)))
                pos += len(c)
        corpus[name] = (chunks, parent, bounds)

    # 词级切分缓存（jieba）与词频统计（IDF 用）
    chunk_toks, query_toks = [], []
    for name in STRATEGIES:
        toks = [list(jieba.cut(c)) for c in corpus[name][0]]
        chunk_toks.append(toks)
    query_toks = [list(jieba.cut(q)) for q in queries]

    from collections import Counter
    df = Counter()
    for toks in chunk_toks[3]:          # 用 sent300 的块集合估 IDF（代表库）
        for w in set(toks):
            df[w] += 1
    N = len(chunk_toks[3])
    def idf(w):
        import math
        return math.log((N + 1) / (df[w] + 1)) + 1.0

    out = {"docs": len(docs)}
    print(f"\n{'strategy':16s} | {'tfidf-char':>38s} | {'w2v-mean':>38s} | {'w2v-idf-mean':>38s}")
    print(f"{'':16s} | {'hit1  cov  dens  F1':>38s} | {'hit1  cov  dens  F1':>38s} | {'hit1  cov  dens  F1':>38s}")
    for name in STRATEGIES:
        chunks, parent, bounds = corpus[name]
        toks = chunk_toks[list(STRATEGIES).index(name)]
        out[name] = {}
        row = {}
        # R1: TF-IDF char n-gram
        vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), sublinear_tf=True)
        Q = vec.fit_transform(chunks)
        sims = cosine_similarity(vec.transform(queries), Q)
        row["tfidf_char"] = evaluate("tfidf", sims, queries, spans, bounds, parent, chunks)
        # R2: w2v 词向量均值
        def mean_vec(tok_list):
            vs = [w2v.wv[w] for w in tok_list if w in w2v.wv]
            if not vs:
                return np.zeros(w2v.vector_size)
            v = np.mean(vs, axis=0)
            n = np.linalg.norm(v)
            return v / n if n > 0 else v
        C = np.array([mean_vec(t) for t in toks])
        Qv = np.array([mean_vec(t) for t in query_toks])
        sims = cosine_similarity(Qv, C)
        row["w2v_mean"] = evaluate("w2v_mean", sims, queries, spans, bounds, parent, chunks)
        # R3: IDF 加权均值
        def mean_vec_idf(tok_list):
            vs, ws = [], []
            for w in tok_list:
                if w in w2v.wv:
                    vs.append(w2v.wv[w] * idf(w)); ws.append(idf(w))
            if not vs:
                return np.zeros(w2v.vector_size)
            v = np.sum(vs, axis=0) / sum(ws)
            n = np.linalg.norm(v)
            return v / n if n > 0 else v
        C = np.array([mean_vec_idf(t) for t in toks])
        Qv = np.array([mean_vec_idf(t) for t in query_toks])
        sims = cosine_similarity(Qv, C)
        row["w2v_idf_mean"] = evaluate("w2v_idf", sims, queries, spans, bounds, parent, chunks)
        out[name] = row
        fmt = lambda d: f"{d['hit1']:.2f} {d['answer_coverage']:.3f} {d['answer_density']:.3f} {d['f1_cover_density']:.3f}"
        print(f"{name:16s} | {fmt(row['tfidf_char']):>38s} | {fmt(row['w2v_mean']):>38s} | {fmt(row['w2v_idf_mean']):>38s}")

    # 交互读数：每个检索器下 best strategy 与 overlap 效果
    log("\n== 交互读数 ==")
    for r in ["tfidf_char", "w2v_mean", "w2v_idf_mean"]:
        best = max(STRATEGIES, key=lambda s: out[s][r]["f1_cover_density"])
        ov_eff = out["fixed300_ov50"][r]["f1_cover_density"] - out["fixed300"][r]["f1_cover_density"]
        log(f"  {r:14s}: 最优策略 {best}，重叠净效应(ov50−fixed300 F1) {ov_eff:+.3f}")
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "rag_retrieval_interaction.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    with open(os.path.join(RESULTS, "rag_retrieval_interaction_log.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines))
    log(f"\n[saved] {os.path.join(RESULTS, 'rag_retrieval_interaction.json')}")


if __name__ == "__main__":
    main()
