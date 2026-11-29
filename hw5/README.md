# hw5：L4 四种调用协议 / 落地练习 / 两道综合思考

北京大学 LLM 课程（2026 秋）第四讲作业。主题：ISO 标准文档英译中的交付系统。全部实验为真实 API 调用（DeepSeek chat），结果文件可复算；裁判/验证均不使用参考译文以外的泄露信息（裁判为评测专用，有参考；系统内部环节均无参考）。

## 目录结构

```
hw5/
├── common/                 # 共用：APIClient(日志/重试)、数据工具、提示词、judge/rule_check
├── data/                   # correct_translations.json / translation_errors.json / contextual_polish.json / split.json
├── 6_1_四种调用协议/        # P1 直接调用 / P2 分解 / P3 多候选聚合 / P4 验证选择 / P5 术语表检索；报告.md
├── 6_3_落地练习/            # 最小可验收系统（基线 + 验证机制）；acceptance.py 离线复算；报告.md
├── 6_4_综合思考/            # k32_experiment.py（覆盖-部署诊断）、budget_system.py（有限预算决策表）；两份报告
└── piazza/                 # 提交帖草稿（帖1-帖4）
```

## 复现

1. 环境：Python 3.10+，`pip install requests`；API key 放 `E:/LLM-course/.env`（格式 `DEEPSEEK_API_KEY=sk-...`，不入库）。
2. 生成数据划分（已生成，见 `data/split.json`）：`cd hw5 && python common/data_utils.py`。
3. 6.1 协议实验：`cd 6_1_四种调用协议 && python run_protocols.py`，然后 `python metrics.py`；报告中的数字即由此产生。
4. 6.3 验收：`cd 6_3_落地练习 && python acceptance.py`（离线重放缓存，无需 API）。
5. 6.4-1 k32 诊断：`cd 6_4_综合思考 && python k32_experiment.py --n-sent 8`（已有缓存秒级重放；`--overwrite` 重新生成）。
6. 6.4-2 预算系统：`python budget_system.py --calibrate`（离线校准）→ `python budget_system.py --eval`（实机 E1/E2）。

所有 API 调用写入各自目录的 `api_log.jsonl`（含 tokens/时延/输入输出摘要），资源账本可逐条复算。

## 结果速览

| 作业 | 核心结果 |
|---|---|
| 6.1 四种协议 | 测试集 P1 80% / P2 70% / P3 90% / P4 95% / P5 80%；覆盖 95%；P4 选择 19/19；裁判复判一致率 96.3% |
| 6.3 落地系统 | reserve 16 句：基线 93.8% → 系统 15/15 全合格 + 1 次带清单拒交付；验收表 6 项全 PASS |
| 6.4-1 覆盖-部署 | k4→k32：覆盖 87.5%→100%，归并 87.5% 持平，选择 87.5%→100%，截断合格率 37.5%，位置偏差 6/8 选候选 1 |
| 6.4-2 预算系统 | 决策表 5 状态；开发集校准 pick (n_hi=3, n_mid=1)；E1/E2 双集评测 + Fisher 分布变化检验（见 analysis.json） |

## 说明

- 裁判（judge）只用于评测，不计入系统预算/成本；系统内部只有规则检查（免费）与 LLM 验证（无参考）。
- 已知保守行为：规则检查对"by the 1580's"→"十六世纪八十年代"这类合法意译按"数字字面保留"报关键旗标（有意保留的零假收/有误拒权衡，见 6.3 报告关键轨迹）。
