# LLM-course

《大语言模型与应用实践》（2026 秋，北大）课程作业仓库。

## 目录

- `hw1/` — **n-gram 训练与文本生成**（L1 第 125 张）
  - `L1作业报告.md`：完整实验报告（tag 清洗、KenLM 1–10 阶与自写 Stupid Backoff 对照、训练时间与资源、PPL/受限候选集排序/续写评测）
  - 脚本：`clean_corpus.py`（清洗）→ `count_ngrams.py`（SQLite 计数）→ `train_kenlm.py`（WSL 内 KenLM 训练）→ `eval_ppl.py` / `eval_rank.py` / `generate.py`（评测与续写），另有 `model_sb.py`（自写回退模型）、`make_report.py`（出图）
  - `data/`：清洗后的 train/valid/test 语料（人民日报 1998 01–06，含 clean_stats/count_times），可直接计数训练
  - `results/`：评测 JSON（ppl/ranking/generation/kenlm_train）与 5 张附图
- `hw2/` — **L2 可选编程作业**：Gensim 表示学习 + FastText 文本分类（第 137 张）与 word2vec 实现对比（第 171 张）
  - `L2作业报告.md`：完整实验报告（数据清洗、7 组词向量训练对比、2/4/6/12 类版次分类、论文与 Gensim 源码对照、改进轮三个新颖见解实验）
  - `4_1_hf/`：预备学习——Hugging Face NLP Course 第 5 节（Datasets）、第 6 节（Tokenizers）练习脚本与输出，含从零训练的 BPE/WordPiece/Unigram 分词器
  - `4_2/`：语料清洗、词向量训练、文本分类实验的脚本、数据与结果（含训练日志与评测 JSON）；改进轮新增 `train_ft_char.py`（min_n=1 字符级子词变体）+ `probe_subword.py`（子词粒度与字形探针）+ `新颖见解_子词粒度与字形探针.md`，二轮新增 `probe_radical_control.py`（义符归因 2×2 对照）+ `diachronic_vectors.py`（1 月 vs 6 月历时词向量）
  - `4_3/`：word2vec 实现对比——GitHub 检索对比表、原版 C（WSL 编译）/ PyTorch SGNS / NumPy 玩具三方同语料同参数运行与统一评测、教程阅读笔记（`4_3报告.md`）
  - `4_4_思考题/`：L2 part1 两道思考题答案与配套实验——`P48_文本分段.md`（分段方法调研 + 英文歧义/pySBD 演示 + 人民日报分句统计 + 玩具分段模型 + RAG 分块检索实测 + 检索方法×分块交互）、`P147_影视剧embedding.md`（item2vec 合成观影序列实验 + 冷启动演示）
  - `4_5_P13/`：P13 思考题——NLP 基础任务与语法纠错的完整作答（`P13_思考题.md`），含改进轮实测：合成错误注入 + deepseek-chat 纠错实验（`scripts/gec_demo.py`，结果在 `results/`），提出"修复率 + 假阳性率 + 残留差异率"三指标评价协议，并用提示词消融（`scripts/gec_prompt_ablation.py`）验证最小编辑约束可把假阳性从 3/6 压到 1/6 且不伤修复率

- `hw3/` — **BERT 古文断句标点 + 设计下一代 BERT**（L2 part2 第 68、90–91 张）
  - `4_4/4_4报告.md`：完整实验报告（人民日报 9801 字级标点标注、bert-base-chinese 微调、长文 batch 解码实测与朴素滑窗对照、窗口长度归因诊断、古文句读定性演示）
  - `4_4/` 脚本：`data_prep.py`（清洗+标注）→ `train_bert.py`（微调训练/评估）→ `decode_long.py`（任务二两种解码方案实测）→ `diag_long.py` / `diag_win.py`（长文低分归因诊断）→ `demo_gushi.py` / `make_figs.py`
  - `4_5/下一代BERT设计.md`：3 亿参数 / 8K 上下文设计文档（架构题/任务题/证据题 + 资源账本）
  - `4_5/mini_ablation.py`：小规模验证实验（微型编码器四变体消融，MLM 损失 vs 断句探针双指标），结论见 `4_5/实验结果.md`

- `hw4/` — **唐诗宋词英译提示实验 + 系统提示词泄露/攻击调研**（L3 part1 第 89–90、48–49 张）
  - `4_1_诗词英译提示实验/`：三提示版本（直接翻译/任务标准/边界示例）× 16 首诗 × 2 重复的真实 API 实验（deepseek-chat），预注册评分协议、盲评打分、改对/新增错误/成本对比，`实验报告.md` + `results/` 原始输出
  - `4_2_提示词泄露与攻击/`：15 条攻击用例（注入/提取/越狱/对照）实测 + OWASP/指令层级文献综述，`调研报告.md`
  - `piazza/`：两份提交帖草稿；API key 放本地 `.env`（已在 .gitignore），不入库

- `hw5/` — **L4 四种调用协议 / 落地练习 / 两道综合思考**（第 130、135、133、134 张，ISO 标准文档英译交付系统）
  - `6_1_四种调用协议/`：P1 直接调用 / P2 分解约束 / P3 多候选聚合 / P4 验证选择 / P5 术语表检索 五种协议真实 API 对照（测试集 P4 95% 胜出，裁判复判一致率 96.3%），`报告.md`
  - `6_3_落地练习/`：最小可验收系统（基线 + 单一验证机制），reserve 16 句 15/15 全合格 + 1 次带清单拒交付，验收表 6 项全 PASS，`acceptance.py` 离线可复算
  - `6_4_综合思考/`：①`k32_experiment.py` 候选 4→32 真实诊断（归并/验证器尾部/候选分布/截断/位置偏差五机制），②`budget_system.py` 有限预算决策表系统（开发集校准 + E1/E2 双集评测 + Fisher 分布变化检验 + 预算压力批次），各附报告
  - `piazza/`：四份提交帖草稿（未发布）；`common/` 共用工具（APIClient 带全量调用日志、数据划分、提示词、裁判/规则检查器）

## 复现

```bash
pip install gensim scikit-learn jieba datasets tokenizers transformers
cd hw2/4_2
python clean_corpus.py      # 需要课程群分享的 1998-上半年-带音(1).rar 原文
python train_vectors.py     # 7 组 word2vec/FastText，全量约 10 分钟
python classify.py          # 版次分类 2/4/6/12 类
```

`data/` 下已含清洗后的语料（人民日报 1998 01–06，北大分词），可直接训练。
训练出的模型文件较大（FastText 子词向量约 1.6GB），未入库，用 `train_vectors.py` 可一键重建。

### hw1（n-gram）

```bash
cd hw1
python clean_corpus.py      # 需要课程群分享的 1998-上半年-带音(1).rar 原文；data/ 下已含清洗结果，可跳过
python count_ngrams.py --db <你的路径>/ngrams.db      # 自写 Stupid Backoff 计数（SQLite）
python train_kenlm.py       # KenLM lmplz/build_binary，需在 WSL 自编译（-DKENLM_MAX_ORDER=10）
python eval_ppl.py --kenlm-dir <模型目录> --sb-db <你的路径>/ngrams.db
python eval_rank.py --kenlm-dir <模型目录> --sb-db <你的路径>/ngrams.db
python generate.py --kenlm-dir <模型目录> --sb-db <你的路径>/ngrams.db
```

自写 SB 的 SQLite 计数库（约 1.1GB）与 KenLM 二值模型（1–10 阶共约 3.8GB）体积较大，未入库，用脚本可重建；脚本默认把它们放在 `hw1/models/`（`ngrams.db` 与 `kenlm/`），训练完成后评测与续写脚本即可直接运行。详见 `hw1/L1作业报告.md` 第七节"环境与复现"。

### 4_3 word2vec 实现对比

```bash
# 原版 C（需 Linux/WSL + gcc）：impl/word2vec 为 dav fork（注意 make 默认目标是 clean，用 make build）
cd hw2/4_3/impl/word2vec && make build
./bin/word2vec -train ../../../4_2/data/rmrb_9801_06.seg.txt -output ../../results/c_sg100 \
  -cbow 0 -size 100 -window 5 -negative 5 -hs 0 -sample 1e-3 -min-count 5 -iter 5 -threads 8 -binary 1

# PyTorch SGNS（torch 2.x + Windows 需先按报告 2.3 打 model.py 的 int64 补丁）
cd ../pytorch-sgns
python preprocess.py --data_dir ../../data_pt/ --vocab ../../../4_2/data/rmrb_9801_06.seg.txt --corpus ../../../4_2/data/rmrb_9801_06.seg.txt --window 5 --max_vocab 50000
python train.py --name sgns_rmrb --data_dir ../../data_pt/ --save_dir ../../pts_pt/ --e_dim 100 --n_negs 5 --epoch 5 --mb 16384 --weights

# 三方统一评测（探针与 4.2 报告一致；gensim 基线直接复用 4_2/models/w2v_sg_d100.model）
cd ../../scripts && python eval_vectors.py
```

未入库的可重建大文件：`data_pt/train.dat`（207MB）、`pts_pt/`（120MB）；`results/c_sg100`（原版 C 向量）与 `data_pt/idx2vec.dat`（PyTorch 向量）已入库，可直接跑统一评测。

### 4_4 思考题配套实验

```bash
cd hw2/4_4_思考题/scripts
pip install pysbd            # 英文规则分句（演示 A 用）
python seg_demo.py           # A 英文句号歧义（pySBD vs 朴素切分）；B 人民日报分句统计（需课程群分享的原始语料，置于仓库根目录 ../1998-上半年-带音(1)/）；C 玩具分段模型
python movie_embedding_demo.py   # 合成观影序列 → gensim word2vec（item2vec）+ 冷启动内容初始化演示
```

运行日志与统计已入库于 `hw2/4_4_思考题/results/`，两个演示实验均可独立复现（电影实验为合成数据玩具，已在文中明确标注）。

### 改进轮新颖见解实验（全部可复现）

```bash
# ① 中文 FastText 子词粒度探针（4_2）
cd hw2/4_2
python train_ft_char.py     # 训练 min_n=1/max_n=3 字符级子词变体（模型较大未入库）
python probe_subword.py     # 探针 1 同字共现 / 探针 2 声旁义符，结果写 results/probe_subword.json

# ② 深化：义符归因 2×2 对照 + 历时词向量（需先训练 ① 与 4_2 主实验的 w2v_sg_d100）
python probe_radical_control.py   # 语义组/义符组/木部组/声旁组 + 词频匹配基线
python diachronic_vectors.py      # 1 月 vs 6 月各 2 种子，世界杯语义漂移（需课程群原始语料）

# ③ RAG 分块检索实测与检索方法交互（4_4 思考题延伸；需课程群分享的原始语料，置于仓库根目录 ../1998-上半年-带音(1)/）
cd ../4_4_思考题/scripts
python rag_chunk_demo.py                # 四种切块策略 × TF-IDF top-1 检索
python rag_retrieval_interaction.py     # 三种检索器（TF-IDF/词向量均值/IDF 加权）× 四策略

# ④ GEC 纠错实测与提示词消融（4_5_P13；需在仓库根目录 .env 配置 DEEPSEEK_API_KEY，不随仓库分发）
cd ../../4_5_P13/scripts
PYTHONIOENCODING=utf-8 python gec_demo.py                # 合成错误注入 + deepseek-chat 实测
PYTHONIOENCODING=utf-8 python gec_prompt_ablation.py     # 最小编辑约束提示词消融（12 次调用）
```

## 环境

Windows 11 · Python 3.10.6 · gensim 4.4.0 · scikit-learn 1.7.2 · jieba 0.42.1 · datasets 5.1.0 · tokenizers 0.23.3
