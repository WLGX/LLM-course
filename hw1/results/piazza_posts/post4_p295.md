出处：L1 第 295 张（思考题：LAS 换成子词单元会怎样、如何改进 online/streaming 解码、换成 Transformer encoder/decoder 会带来什么变化）。

# L1 P295 思考题：LAS 的子词、流式解码与 Transformer 化

## 1. 字符改成子词（wordpiece/subword）会怎样？

**优点**：① 序列长度缩短约 3–4 倍——解码步数少、速度快、算力省；② attention 对齐更容易（字符级要几百步，注意力容易漂移），每步的单元自带更多上下文；③ 输出单元本身是词素，可直接接词典/语言模型；④ 缓解字符模型的乱拼串问题（不会拼出词表外的"新词"）。

**缺点**：① OOV 回来了——词表外词需要 `<unk>` 或回退到字符拼写；② 词表成为超参（BPE 训练语料、词表大小），跨域切分不一致；③ 丢失字符级规律（数字、专名、拼写、口音变体）；④ 错误粒度变大（一个子词错=多个字符错）；⑤ 每个单元的训练样本变少。

诚实的原文对照：LAS 原文（Chan et al. 2015）在 Google Voice Search 上**字符模型与词模型效果相当**，字符还免去了词表与 OOV 的烦恼——所以答案是"子词是词与字符的折中"，在后续实践（ESPnet、Whisper 等）中 BPE 子词成为主流，但代价是词表设计与 OOV 处理这两个字符模型没有的问题。

## 2. 如何在 LAS 中改进 online/streaming 解码？

LAS 的结构性问题是：双向 LSTM encoder + 全序列 attention **必须等整句话说完才能开始解码**。流式化要动两层：

- **结构层**：encoder 换单向或分块（chunked）RNN；attention 限制在局部窗口。
- **注意力变体（核心）**——让输入输出位置**单调对齐**，才能"边听边出"：
  - **Monotonic attention**（Raffel et al. 2017）：每步用一个伯努利决策（对能量的 sigmoid）选择"注意力位置前进一步"或"等待（不输出）"，保证位置只进不退，天然流式。
  - **MoChA**（Monotonic Chunkwise Attention，Chiu & Raffel 2018）：修复 monotonic attention 只聚焦单帧、质量略降的问题——在单调边界处一次 attend 一个固定大小 chunk，chunk 内做 softmax，质量接近全序列 attention。
  - 其他路线：hard monotonic attention（强制每个输出至少对应一个输入，可提前知道何时终止）、triggered attention、固定窗口 attention。
  - **训练技巧**：这些硬决策不可微，常用 EMMA（期望单调注意力近似）、Gumbel-softmax 松弛或 REINFORCE 梯度；工程上也可以先训全 attention 模型再微调/蒸馏到流式变体。

## 3. LAS 换成 Transformer encoder + decoder（非 RNN）会带来什么变化？

这其实就是 vanilla Transformer（Vaswani et al. 2017）对标 RNN seq2seq 的问题，把 LAS 的 Listener 换成 self-attention encoder、Speller 换成自回归 decoder：

**优点**：① encoder 并行处理全序列，训练大幅加速；② 长依赖建模更好（任意位置 O(1) 路径，无 RNN 的梯度消失/遗忘）；③ 大语料下质量全面占优（Whisper 等语音大模型全部采用）。

**缺点**：① 全序列 attention 依然**非流式**——流式要 mask/分块，反而比 RNN 更难做（第 2 问的单调注意力变体正是为 Transformer 补这块）；② attention 复杂度 O(T²)，长语音要分块/稀疏注意力；③ 顺序信息靠 positional encoding，而 RNN 天然有序；④ 更吃数据与算力，小语料上 RNN 未必差；⑤ 解码仍自回归逐 token（可用 non-autoregressive 加速，但那是另一笔账）。

一句话：**训练与质量的账全在 Transformer 这边，流式是它唯一的"还债"点**——这也解释了为什么后来的流式语音识别研究（RNN-T、单调注意力、分块 Transformer）几乎全在围绕"给 Transformer 补上单调性"展开。

## 参考资料

- L1 讲义第 295 张；Chan et al. 2015（Listen, Attend and Spell）；Raffel et al. 2017（Online and Linear-Time Attention by Enforcing Monotonic Alignments）；Chiu & Raffel 2018（Monotonic Chunkwise Attention）；Vaswani et al. 2017。
