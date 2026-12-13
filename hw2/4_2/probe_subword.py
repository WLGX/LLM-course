# -*- coding: utf-8 -*-
"""
4.2 补充实验（改进轮）：子词粒度与字形探针
- 探针 1（同字共现）：首字相同的二字词组，组内平均余弦相似度，w2v vs ft(默认min_n=3) vs ft_char(min_n=1)
  —— 检验"中文里 FastText 的子词机制是否真在起作用"，并做词频分桶看收益落在哪。
- 探针 2（单字声旁/义符）：声旁组（清情请晴精静）与义符组（江河湖海泊涛）的组内相似度对比随机基线
  —— 检验字形信息是否被词向量编码（部件级信息的粒度边界）。
用法：python probe_subword.py   （需先跑 train_ft_char.py 生成 ft_char_d100.model）
"""
import io, sys, json, random, time, itertools, os

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

from gensim.models import Word2Vec, FastText

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = {
    "w2v_sg_d100":   ("models/w2v_sg_d100.model",   "w2v"),
    "ft_sg_d100":    ("models/ft_sg_d100.model",    "ft"),
    "ft_char_d100":  ("models/ft_char_d100.model",  "ft"),
}

GROUPS = {  # 首字相同的二字词
    "清": ["清洁", "清晰", "清洗", "清澈", "清淡"],
    "经": ["经济", "经营", "经验", "经费", "经典"],
    "改": ["改革", "改变", "改进", "改善", "改正"],
    "政": ["政治", "政策", "政府", "政权", "政协"],
    "交": ["交通", "交流", "交换", "交易", "交往"],
    "发": ["发展", "发生", "发现", "发表", "发挥"],
    "生": ["生活", "生产", "生命", "生物", "生气"],
    "工": ["工作", "工业", "工程", "工人", "工资"],
    "社": ["社会", "社区", "社团", "社论", "社员"],
    "教": ["教育", "教学", "教师", "教材", "教练"],
}
PHON = ["清", "情", "请", "晴", "精", "静"]      # 共享声旁"青"，语义不同
RADICAL = ["江", "河", "湖", "海", "泊", "涛"]   # 共享义符"氵"
PROBE_WORDS = ["清洁", "经济"]

random.seed(42)


def load(path, kind):
    t0 = time.time()
    if kind == "w2v":
        m = Word2Vec.load(path)
    else:
        m = FastText.load(path)
    return m, time.time() - t0


def in_vocab(m, w):
    return w in m.wv.key_to_index


def intra_sims(m, words):
    """组内所有两两余弦均值；缺失词跳过。"""
    ws = [w for w in words if in_vocab(m, w)]
    if len(ws) < 3:
        return None, ws
    sims = [float(m.wv.similarity(a, b)) for a, b in itertools.combinations(ws, 2)]
    return sum(sims) / len(sims), ws


def run_probes(tag, m):
    out = {"vocab": len(m.wv)}
    # ---- 探针 1：同字共现组 ----
    intra_per_group, cross_pairs, pair_freqs = {}, [], []
    gwords = {}
    for g, words in GROUPS.items():
        s, ws = intra_sims(m, words)
        if s is None:
            continue
        intra_per_group[g] = round(s, 4)
        gwords[g] = ws
    # 组间对照：按索引对齐跨组配对（避免同一组）
    gkeys = list(gwords.keys())
    for i in range(len(gkeys)):
        for j in range(i + 1, len(gkeys)):
            a, b = gwords[gkeys[i]], gwords[gkeys[j]]
            for x, y in zip(a, b):
                cross_pairs.append(float(m.wv.similarity(x, y)))
                pair_freqs.append((x, y, min(m.wv.get_vecattr(x, "count"), m.wv.get_vecattr(y, "count"))))
    intra_all = [v for v in intra_per_group.values()]
    # 词频分桶：按组内词对的最低词频分"高/低"两桶
    intra_pairs_hi, intra_pairs_lo = [], []
    all_pairs = []
    for g, words in GROUPS.items():
        ws = [w for w in words if in_vocab(m, w)]
        for a, b in itertools.combinations(ws, 2):
            cnt = min(m.wv.get_vecattr(a, "count"), m.wv.get_vecattr(b, "count"))
            all_pairs.append((a, b, cnt, float(m.wv.similarity(a, b))))
    if all_pairs:
        th = sorted(p[2] for p in all_pairs)[len(all_pairs) // 2]
        hi = [p[3] for p in all_pairs if p[2] >= th]
        lo = [p[3] for p in all_pairs if p[2] < th]
    else:
        hi = lo = []
    # 随机基线：词表中随机二字词对
    chars2 = [w for w in m.wv.key_to_index if len(w) == 2 and not any(c in w for c in "0123456789")]
    rnd = [float(m.wv.similarity(random.choice(chars2), random.choice(chars2))) for _ in range(300)]
    out["probe1_shared_char"] = {
        "per_group": intra_per_group,
        "intra_mean": round(sum(intra_all) / len(intra_all), 4) if intra_all else None,
        "cross_mean": round(sum(cross_pairs) / len(cross_pairs), 4) if cross_pairs else None,
        "random2char_mean": round(sum(rnd) / len(rnd), 4),
        "intra_minus_random": round(sum(intra_all) / len(intra_all) - sum(rnd) / len(rnd), 4) if intra_all else None,
        "freq_hi_mean": round(sum(hi) / len(hi), 4) if hi else None,
        "freq_lo_mean": round(sum(lo) / len(lo), 4) if lo else None,
        "freq_lo_minus_hi": round(sum(lo) / len(lo) - sum(hi) / len(hi), 4) if hi and lo else None,
    }
    # ---- 探针 2：单字声旁/义符 ----
    def single_probe(words):
        s, ws = intra_sims(m, words)
        return {"mean": round(s, 4) if s is not None else None, "words_used": ws}
    out["probe2_phonetic"] = single_probe(PHON)
    out["probe2_radical"] = single_probe(RADICAL)
    # 单字随机基线（与声旁组同规模、多轮平均）
    chars1 = [w for w in m.wv.key_to_index if len(w) == 1 and m.wv.get_vecattr(w, "count") >= 20]
    rounds = []
    for _ in range(20):
        sample = random.sample(chars1, 6)
        sims = [float(m.wv.similarity(a, b)) for a, b in itertools.combinations(sample, 2)]
        rounds.append(sum(sims) / len(sims))
    out["probe2_random_char_mean"] = round(sum(rounds) / len(rounds), 4)
    # ---- 示例词近邻 ----
    nb = {}
    for w in PROBE_WORDS:
        if in_vocab(m, w):
            nb[w] = [x for x, _ in m.wv.most_similar(w, topn=5)]
        else:
            nb[w] = "OOV"
    out["neighbors"] = nb
    return out


def main():
    results, meta = {}, {}
    for tag, (path, kind) in MODELS.items():
        if not os.path.exists(os.path.join(HERE, path)):
            print(f"[skip] {tag}: {path} 不存在（先跑 train_ft_char.py）")
            continue
        m, dt = load(os.path.join(HERE, path), kind)
        print(f"[{tag}] 加载 {dt:.1f}s 词表 {len(m.wv):,}")
        results[tag] = run_probes(tag, m)
        meta[tag] = {"load_sec": round(dt, 1), "kind": kind}
    out = {"meta": meta, "probes": results}
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "probe_subword.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    # 打印汇总表
    print("\n== 探针1 同字共现组（intra=组内均值, cross=组间, rnd=随机二字词）==")
    for tag in results:
        p = results[tag]["probe1_shared_char"]
        print(f"{tag:14s} intra={p['intra_mean']} cross={p['cross_mean']} rnd={p['random2char_mean']} "
              f"intra-rnd={p['intra_minus_random']} | 高频桶={p['freq_hi_mean']} 低频桶={p['freq_lo_mean']} 低频-高频={p['freq_lo_minus_hi']}")
    print("\n== 探针2 单字字形（phon=声旁青组, rad=义符氵组, rnd=随机单字）==")
    for tag in results:
        r = results[tag]
        print(f"{tag:14s} phon={r['probe2_phonetic']['mean']} rad={r['probe2_radical']['mean']} rnd={r['probe2_random_char_mean']}")
    print("\n== 示例近邻 ==")
    for tag in results:
        print(f"{tag:14s} {results[tag]['neighbors']}")
    print("\n结果已写入 results/probe_subword.json")


if __name__ == "__main__":
    main()
