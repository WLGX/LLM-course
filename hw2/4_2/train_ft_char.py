# -*- coding: utf-8 -*-
"""
4.2 补充实验（改进轮）：训练中文"字符级子词" FastText 变体 ft_char_d100。
动机：gensim FastText 默认 min_n=3 / max_n=6，而中文词多为 1–2 个汉字，
长度不足 min_n 的词没有子词 n-gram（仅含词本身），子词机制在中文本上退化为词袋。
本脚本训练 min_n=1 / max_n=3 的变体（含单字与双字 bigram），用于
probe_subword.py 的"子词粒度与字形探针"实验。
用法：python train_ft_char.py
"""
import io, sys, time

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

from gensim.models import FastText

DATA = "data/rmrb_9801_06.seg.txt"
MODEL = "models/ft_char_d100.model"

t0 = time.time()
m = FastText(
    corpus_file=DATA,
    vector_size=100, window=5, min_count=5, sg=1,
    epochs=5, workers=4, seed=42,
    min_n=1, max_n=3,          # 关键差异：字符级子词
)
dt = time.time() - t0
print(f"train_sec={dt:.1f} vocab={len(m.wv):,}")
m.save(MODEL)
print(f"saved -> {MODEL}")
