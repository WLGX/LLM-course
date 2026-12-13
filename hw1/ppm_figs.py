# -*- coding: utf-8 -*-
"""为 hw1 的字符 PPM / OOV 加餐生成两张图（英文标注，避免字体问题）。"""
import os
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
FIGS = os.path.join(RESULTS, "figs")


def main():
    os.makedirs(FIGS, exist_ok=True)
    word = json.load(open(os.path.join(RESULTS, "word_resolution.json"),
                          encoding="utf-8"))
    ppm = json.load(open(os.path.join(RESULTS, "ppm_char.json"),
                         encoding="utf-8"))
    oov = json.load(open(os.path.join(RESULTS, "ppm_oov.json"),
                         encoding="utf-8"))

    # 图6：名义阶数 vs 实际命中层级
    w = word["resolution_full_context_pct"]
    p = ppm["ppm"]["resolved_nonspace_pct"]
    w_layers = [w.get("5", 0), w.get("4", 0), w.get("3", 0),
                w.get("2", 0), w.get("1", 0)]
    p_layers = [p.get("4", 0), p.get("3", 0),
                p.get("2", 0), p.get("1", 0),
                p.get("0", 0)]
    labels = ["top order", "-1", "-2", "-3", "unigram/uniform"]
    x = range(len(labels))
    plt.figure(figsize=(7.2, 4.2))
    plt.bar([i - 0.2 for i in x], [v * 100 for v in w_layers], width=0.4,
            label="Word 5-gram (KenLM KN, nominal order 5)")
    plt.bar([i + 0.2 for i in x], [v * 100 for v in p_layers], width=0.4,
            label="Char 4-gram PPM (non-space chars, nominal order 4)")
    plt.xticks(list(x), labels)
    plt.ylabel("% of test tokens")
    plt.title("Where each token is actually resolved")
    plt.legend(fontsize=8)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "fig6_resolution.png"), dpi=150)
    plt.close()
    print("fig -> fig6_resolution.png")

    # 图7：OOV 的词级 <unk> 码长 vs 字符 PPM 拼写码长
    ex = oov["examples"]
    xs = [e["word_bits"] for e in ex]
    ys = [e["char_bits"] for e in ex]
    plt.figure(figsize=(6.2, 4.8))
    plt.scatter(xs, ys, s=28)
    lim = max(max(xs), max(ys)) * 1.08
    plt.plot([0, lim], [0, lim], "k--", linewidth=1, label="equal bits")
    plt.xlabel("bits to code the token as <unk>")
    plt.ylabel("bits to spell the token with char PPM")
    plt.title("OOV identity bits hidden by <unk>")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    plt.xlim(0, lim)
    plt.ylim(0, lim)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "fig7_oov_bits.png"), dpi=150)
    plt.close()
    print("fig -> fig7_oov_bits.png")


if __name__ == "__main__":
    main()
