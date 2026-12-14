出处：L1 第 109 张（思考题：实际训练中如何用 PyTorch 实现 NLL，并审查幻灯片上 Qwen 示例代码是否正确）。全部结论来自真实运行（torch 2.9.0+cpu），验证脚本见 GitHub 仓库 [WLGX/LLM-course](https://github.com/WLGX/LLM-course) 的 `hw1/nll_check.py`，运行输出在 `hw1/results/nll_check_output.txt`。

# L1 P109 思考题：PyTorch 实现 NLL 的代码审查（真实运行）

幻灯片给了 Qwen 生成的示例代码并问"这个代码正确吗？"。我的结论：**能跑，但有三处真坑，且"nll 等价于 cross_entropy"这个论断按原代码不成立**。以下每条都有真实运行输出。

## 1. 逐条审查幻灯片代码

```python
probs = F.softmax(logits, dim=-1)                    # 坑 1：算了但从未使用
log_probs = F.log_softmax(logits, dim=-1)            # 实际用的是这个
predicted_log_probs = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze()
nll = -predicted_log_probs.sum()                     # 坑 2：sum
loss = F.cross_entropy(logits.view(-1, V), targets.view(-1))   # 默认 mean
```

1. **死代码与注释脱节**：注释说"Step 1 计算 softmax 概率、Step 2 提取概率"，实际 Step 2 用的是 `log_softmax`——`probs` 从未被使用。这正是"看起来对、实现上是坑"的典型：读代码的人会被注释带偏。
2. **"等价"论断不成立（sum vs mean）**：`nll` 用的是 `.sum()`（全序列总量），而 `F.cross_entropy` 默认 `reduction='mean'`（每位置平均）。实测：`nll = 94.1239`，`ce(mean) = 15.6873`，比值恰好是 `seq_len = 6`。只有 `reduction='sum'` 才与 nll 逐位相等（`allclose: True`）。训练时用 sum 还是 mean 直接改变梯度尺度，学习率要跟着调。
3. **没有 padding 掩码**：真实训练中 batch 内句子长度不同，pad 位置会被当成真实标签计入 loss。实测：同一批数据不掩码 loss = 15.4133、`ignore_index=0` 掩码后 = 15.8621——两个值明显不同，**pad 位置的预测（本不该计入）参与了 loss 计算**，方向随随机初始化可高可低，这正是"污染"的表现。
4. **语言模型特有的对齐**：自回归 LM 是位置 t 的 logits 预测位置 t+1 的词（teacher forcing），targets 是 input 右移一位，示例随意编 targets 没体现这一点。
5. **数值细节**：极端 logits 下 `log(softmax(x))` 把 -1000 和 -2000 都压成 `-inf`（信息丢失），`log_softmax` 正确给出 -1000 / -2000。另一个经典坑是**把 probs 传进 `F.cross_entropy`**——它内部自带 softmax，等于做了两次 softmax。

## 2. 正确写法与等价性验证（实测输出）

```python
# 语言建模：masked mean NLL，等价于 cross_entropy(ignore_index)
logits_lm = model(input_ids[:, :-1])            # [B, T-1, V]
lg = F.log_softmax(logits_lm, dim=-1)
g = lg.gather(-1, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)   # 右移对齐
mask = ~(input_ids[:, 1:] == pad_id)
nll = -(g * mask).sum() / mask.sum()            # 每 token 平均，pad 不参与

ce = F.cross_entropy(logits_lm.reshape(-1, V),
                     input_ids[:, 1:].reshape(-1), ignore_index=pad_id)
# 实测：manual = 15.594362, ce = 15.594361, allclose: True
```

工程建议：直接用 `F.cross_entropy(..., ignore_index=pad_id)`（等价、简洁、内部就是 log_softmax 路径）；需要逐 token 概率（如 RL 里做 PPO 的 log_prob）时才手工 `log_softmax + gather`。label_smoothing 等需求交给 `cross_entropy` 的参数，不要自己造轮子。

## 附录：验证运行输出（节选）

```
torch 2.9.0+cpu
1) 复现幻灯片代码
   nll (sum)            = 94.1239
   cross_entropy 默认mean = 15.6873     <- 差 seq_len=6 倍，'等价'不成立
   nll == ce(sum): True
2) padding 掩码
   不掩码 loss = 15.4133   ignore_index=0 loss = 15.8621
4) 数值稳定性
   log(softmax)  = [0.0, -inf, -inf]    <- 信息丢失
   log_softmax   = [0.0, -1000.0, -2000.0]
5) 等价性验证
   manual masked mean NLL = 15.594362
   F.cross_entropy(ignore_index=0) = 15.594361
   allclose: True
```

## 参考资料

- L1 讲义第 109 张；脚本与完整输出见仓库 `hw1/nll_check.py` 与 `hw1/results/nll_check_output.txt`。
