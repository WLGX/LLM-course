# -*- coding: utf-8 -*-
"""
4.2 深化实验（改进轮二）：义符相似性的归因对照——字形还是语境？
probe_subword.py 探针 2 发现义符"氵"组（江河湖海泊涛）组内相似度高于随机基线，
但无法区分两个解释：(a) 模型编码了部件字形；(b) 水类字共享语境（分布性混淆）。
本脚本加三组对照，做 2×2 设计：
  RAD     = 江河湖海泊涛   （共享义符氵 + 语义一致）      → 义符+语义
  SEM     = 风雨雪阴晴冷   （不共享义符   + 语义一致）      → 仅语义
  RADCTRL = 机材板格树林   （共享义符木 + 语义发散）        → 仅义符
  PHON    = 清情请晴精静   （共享声旁青 + 语义发散）        → 仅共享部件
基线：全局随机单字 + 词频匹配随机单字（每组的词频区间内抽样）。
判断：RAD≈SEM>RADCTRL≈PHON≈随机 → 相似度来自语境而非字形；
      RAD>SEM 显著 → 存在超出语义的字形贡献。
用法：python probe_radical_control.py（需已训练 w2v_sg_d100 / ft_sg_d100 / ft_char_d100）
输出：results/probe_radical_control.json
"""
import io, sys, os, json, random, itertools, time

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

from gensim.models import Word2Vec, FastText

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = {
    "w2v_sg_d100": ("models/w2v_sg_d100.model", "w2v"),
    "ft_sg_d100": ("models/ft_sg_d100.model", "ft"),
    "ft_char_d100": ("models/ft_char_d100.model", "ft"),
}

RAD = ["江", "河", "湖", "海", "泊", "涛"]       # 氵：义符+语义一致
SEM = ["风", "雨", "雪", "阴", "晴", "冷"]       # 天气语义一致，义符互不相同
RADCTRL = ["机", "材", "板", "格", "树", "林"]   # 木：义符一致，语义发散
PHON = ["清", "情", "请", "晴", "精", "静"]      # 声旁"青"：共享部件，语义发散

GROUPS = {"rad_water": RAD, "sem_weather": SEM, "radctrl_wood": RADCTRL, "phon_qing": PHON}

random.seed(42)


def load(path, kind):
    t0 = time.time()
    m = Word2Vec.load(path) if kind == "w2v" else FastText.load(path)
    return m, time.time() - t0


def intra(m, words):
    ws = [w for w in words if w in m.wv]
    if len(ws) < 3:
        return None, ws
    sims = [float(m.wv.similarity(a, b)) for a, b in itertools.combinations(ws, 2)]
    return sum(sims) / len(sims), ws


def count_matched_random(m, words, rounds=20):
    """在词组自身词频区间内随机抽样同规模单字，多轮平均（控制词频混淆）。"""
    ws = [w for w in words if w in m.wv]
    cnts = [m.wv.get_vecattr(w, "count") for w in ws]
    lo, hi = min(cnts), max(cnts)
    pool = [w for w in m.wv.key_to_index if len(w) == 1
            and lo <= m.wv.get_vecattr(w, "count") <= hi]
    if len(pool) < 10:
        return None
    vals = []
    for _ in range(rounds):
        samp = random.sample(pool, min(len(ws), len(pool)))
        if len(samp) >= 3:
            s = [float(m.wv.similarity(a, b)) for a, b in itertools.combinations(samp, 2)]
            vals.append(sum(s) / len(s))
    return round(sum(vals) / len(vals), 4) if vals else None


def global_random(m, rounds=20, k=6):
    pool = [w for w in m.wv.key_to_index if len(w) == 1 and m.wv.get_vecattr(w, "count") >= 20]
    vals = []
    for _ in range(rounds):
        samp = random.sample(pool, k)
        s = [float(m.wv.similarity(a, b)) for a, b in itertools.combinations(samp, 2)]
        vals.append(sum(s) / len(s))
    return round(sum(vals) / len(vals), 4)


def main():
    out = {}
    print(f"{'model':14s} {'group':14s} {'intra':>7s} {'cnt-range':>10s} {'cnt-matched rnd':>16s}")
    for tag, (path, kind) in MODELS.items():
        if not os.path.exists(os.path.join(HERE, path)):
            print(f"[skip] {tag}: {path} 不存在")
            continue
        m, dt = load(os.path.join(HERE, path), kind)
        print(f"[{tag}] 加载 {dt:.1f}s 词表 {len(m.wv):,}")
        g_rnd = global_random(m)
        out[tag] = {"global_random": g_rnd, "groups": {}}
        for gname, words in GROUPS.items():
            s, ws = intra(m, words)
            cm = count_matched_random(m, words)
            cnts = [m.wv.get_vecattr(w, "count") for w in ws]
            cnt_range = f"{min(cnts)}-{max(cnts)}" if ws else "-"
            out[tag]["groups"][gname] = {
                "intra": round(s, 4) if s is not None else None,
                "words_used": ws,
                "count_range": cnt_range,
                "count_matched_random": cm,
            }
            print(f"{'':14s} {gname:14s} {s if s is None else round(s,4):>7} "
                  f"{cnt_range:>10s} {str(cm):>16s}")
        print(f"{'':14s} {'global_random':14s} {g_rnd}\n")

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "probe_radical_control.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("结果已写入 results/probe_radical_control.json")


if __name__ == "__main__":
    main()
