# -*- coding: utf-8 -*-
"""
4.2 深化实验（改进轮二）：历时词向量——1998 年 1 月 vs 6 月
- 1998 年 6 月 10 日法国世界杯开幕，人民日报 6 月语料的足球词应显著变化；
- 用同一清洗管线分别切出 1 月、6 月语料，各训练两个不同种子的 w2v_sg_d100
  （种子差=噪声地板），比较：词频变化、近邻漂移、相似度变化（跨月 vs 噪声地板）；
- 对照"稳定词"（经济/改革/教育），区分真实语义漂移与训练随机性。
用法：python diachronic_vectors.py
输出：results/diachronic.json 与 results/diachronic_log.txt
"""
import io, sys, os, re, json, time, unicodedata
from collections import Counter

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(HERE, "..", "..", "1998-上半年-带音(1)", "1998-上半年-带音")
MODEL_DIR = os.path.join(HERE, "models", "dia")
RESULTS = os.path.join(HERE, "results")

PINYIN = re.compile(r"\{[a-zA-Z]+[0-9]?\}")
PURE_PUNCT = re.compile(r"^[\W_]+$", re.UNICODE)
PURE_NUM = re.compile(r"^\d+([\.\-:]\d+)*$")

# 世界杯相关词（1998-06 应有显著变化）与稳定词（跨月应无变化）
WC_WORDS = ["足球", "世界杯", "法国", "巴西", "冠军", "球迷", "球队", "比赛", "决赛", "教练"]
STABLE = ["经济", "改革", "教育", "农业", "建设", "企业"]

log_lines = []
def log(m=""):
    log_lines.append(str(m)); print(m)


def clean_month(month):
    """按月份清洗语料（与 clean_corpus.py 同一管线），返回 (词次列表, 词频 Counter)。"""
    fn = next(f for f in os.listdir(SRC_DIR) if f.startswith(f"1998-{month}") and f.endswith(".txt"))
    raw = open(os.path.join(SRC_DIR, fn), "rb").read()
    text = raw.decode("gb18030", errors="replace").replace("\ufffd", "")
    sents, vocab = [], Counter()
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        toks = []
        for w in parts[1:]:
            t = PINYIN.sub("", w)
            if not t:
                continue
            t = unicodedata.normalize("NFKC", t)
            if PURE_PUNCT.match(t) or PURE_NUM.match(t):
                continue
            toks.append(t)
        if toks:
            sents.append(toks)
            vocab.update(toks)
    return sents, vocab


def train(sents, seed, out_path):
    from gensim.models import Word2Vec
    t0 = time.time()
    m = Word2Vec(sents, vector_size=100, window=5, min_count=5, sg=1,
                 epochs=5, workers=4, seed=seed)
    m.save(out_path)
    return m, time.time() - t0


def sim_of(m, a, b):
    if a in m.wv and b in m.wv:
        return float(m.wv.similarity(a, b))
    return None


def neighbors_of(m, w, topn=5):
    if w not in m.wv:
        return None
    return [x for x, _ in m.wv.most_similar(w, topn=topn)]


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(RESULTS, exist_ok=True)

    log("== 清洗 1 月与 6 月语料 ==")
    jan_sents, jan_vocab = clean_month("01")
    jun_sents, jun_vocab = clean_month("06")
    jan_n = sum(jan_vocab.values()); jun_n = sum(jun_vocab.values())
    log(f"1 月：句子 {len(jan_sents):,}，词次 {jan_n:,}，词型 {len(jan_vocab):,}")
    log(f"6 月：句子 {len(jun_sents):,}，词次 {jun_n:,}，词型 {len(jun_vocab):,}")

    log("\n== 词频对照（每百万词） ==")
    out = {"freq_per_million": {}}
    for w in WC_WORDS + STABLE:
        f1 = jan_vocab[w] * 1e6 / jan_n
        f6 = jun_vocab[w] * 1e6 / jun_n
        out["freq_per_million"][w] = {"jan": round(f1, 1), "jun": round(f6, 1), "ratio": round(f6 / max(f1, 1e-9), 1)}
        log(f"  {w:6s} 1月 {f1:8.1f}  6月 {f6:8.1f}  比值 {f6/max(f1,1e-9):6.1f}")

    log("\n== 训练 4 个模型（2 月 × 2 种子，种子差=噪声地板） ==")
    jan42, t1 = train(jan_sents, 42, os.path.join(MODEL_DIR, "dia_jan_seed42.model"))
    jan99, t2 = train(jan_sents, 99, os.path.join(MODEL_DIR, "dia_jan_seed99.model"))
    jun42, t3 = train(jun_sents, 42, os.path.join(MODEL_DIR, "dia_jun_seed42.model"))
    jun99, t4 = train(jun_sents, 99, os.path.join(MODEL_DIR, "dia_jun_seed99.model"))
    log(f"训练用时：jan42 {t1:.0f}s, jan99 {t2:.0f}s, jun42 {t3:.0f}s, jun99 {t4:.0f}s")

    models = {"jan42": jan42, "jan99": jan99, "jun42": jun42, "jun99": jun99}

    log("\n== 相似度（同月种子差=噪声地板，跨月差=漂移） ==")
    pairs = [("足球", "世界杯"), ("足球", "比赛"), ("世界杯", "冠军"),
             ("法国", "世界杯"), ("球迷", "足球"), ("教练", "球队")]
    sims = {p: {k: (sim_of(m, p[0], p[1])) for k, m in models.items()} for p in pairs}
    out["sims"] = {f"{a}_{b}": v for (a, b), v in sims.items()}
    for (a, b), v in sims.items():
        def s(k): return v[k]
        noise = abs(s("jan42") - s("jan99")) if (s("jan42") is not None and s("jan99") is not None) else None
        drift = (s("jun42") - s("jan42")) if (s("jun42") is not None and s("jan42") is not None) else None
        log(f"  sim({a},{b}): 1月 {s('jan42')} / 6月 {s('jun42')} | 噪声地板 {noise} | 漂移 {drift}")
    for (a, b), v in sims.items():
        if v["jan42"] is None and v["jun42"] is not None:
            log(f"  !! {a} 或 {b} 在 1 月模型中不存在（词随世界杯诞生）")

    log("\n== 稳定词相似度（对照组：应无漂移） ==")
    for (a, b) in [("经济", "改革"), ("教育", "农业"), ("企业", "经济")]:
        s1 = sim_of(jan42, a, b); s6 = sim_of(jun42, a, b)
        noise = abs(sim_of(jan42, a, b) - sim_of(jan99, a, b))
        drift = s6 - s1
        out.setdefault("stable_sims", {})[f"{a}_{b}"] = {"jan42": s1, "jun42": s6}
        log(f"  sim({a},{b}): 1月 {s1} / 6月 {s6} | 噪声地板 {noise:.4f} | 漂移 {drift:+.4f}")

    log("\n== 近邻漂移（1 月 vs 6 月，同种子） ==")
    out["neighbors"] = {}
    for w in WC_WORDS + ["经济"]:
        n1 = neighbors_of(jan42, w)
        n6 = neighbors_of(jun42, w)
        out["neighbors"][w] = {"jan42": n1, "jun42": n6}
        if n1 is None:
            log(f"  {w}: 1月不存在；6月近邻 {n6}")
            continue
        log(f"  {w}: 1月 {n1} → 6月 {n6}")

    with open(os.path.join(RESULTS, "diachronic.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=str)
    with open(os.path.join(RESULTS, "diachronic_log.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines))
    log(f"\n[saved] results/diachronic.json")


if __name__ == "__main__":
    main()
