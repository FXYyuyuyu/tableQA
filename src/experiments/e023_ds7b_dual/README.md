# e023 — 双本地小模型:deepseek-coder-7b 全量 + 互补性 + 确定性执行路由

- **目的**(用户 Q3):在 65.67 基础上加双模型候选是否有大提升?B = 本地 deepseek-coder-7b-instruct-v1.5
  (**同量级 7B,不违反"不换强基座"**;此前 P0-a 的 deepseek-v4-pro 是更强 API 模型,不合法)。
- **对象**:SParC 全量 / deepseek-coder-7b(vllm GPU1, 4096 ctx)。
- **方法**:B 模型同栈跑全量 → 零成本互补矩阵 + 分歧区形状 + **确定性执行证据路由**(非 LLM 判官)。
- **模型输入**:= e005 结构化栈(structured + demos + snap,无 think——非思考模型),max_tokens 800。
- **时间**:2026-07-15;两段 wall 合计 ~15min(0.37 有效 s/turn,7B 无 think 很快)。
- **工程坑(已修,记档)**:
  1. v1.5 tokenizer 声明 `LlamaTokenizerFast`(sentencepiece 语义)但词表是 byte-level BPE →
     vllm 解码**吞掉全部空格**(`SELECT*FROMflights`,100% 执行错);`--tokenizer-mode slow` 更糟
     (吐原始 `Ġ/Ċ` 符号)。**修复:tokenizer_config.json 的 class 改为 `PreTrainedTokenizerFast`**
     (尊重 tokenizer.json 内建 ByteLevel decoder),原文件备份 `.bak`。
  2. 4096 上下文溢出会炸整个线程池 → runner 补丁:溢出降 budget 重试/空回退;单对话异常不再杀全局。

## 结果

**B 单独:QM-TS 52.87 / IM-TS 29.4**(比 Qwen-think 弱 12.2pp,2024 代码模型符合预期)。

**互补矩阵(e017 × e023,均 Qwen 量级本地模型)**:only-A 212 / only-B **65** / neither 355;
**oracle 70.49 — 门 FAIL(<72)**,且 **低于 SOTA 72.73:完美选择也追不上**。分歧区 = G1 同形,
选择器无头寸。**→ 回答:双模型候选"大提升"没有。**

**但确定性执行路由(R3)有小而干净的头寸**:A 执行错/空 且 B 执行成功非空 → 切 B。
纯规则、证据触发、无判官。独立测:切 11 赢 5 **输 0**(+0.42pp)。

## 完整确定性证据栈(`apply_stack.py`,官方评分)

| 系统 | QM-TS | IM-TS |
|---|---|---|
| e017(think 基座) | 0.6509 | 0.422 |
| + R1 join-FK 重写 + R2 模糊值探测 | 0.6567 | 0.427 |
| **+ R3 执行路由到 ds7b(修复后仍坏才切,fired 10)** | **0.6600** | **0.431** |

**新项目最佳 = 66.00 / 43.1**(距 SOTA 72.73 = 6.7pp)。确定性证据栈合计 **+0.91pp**,零 LLM 判官、
近零破坏。**机制结论:确定性证据规则是唯一反复穿墙的机制类**(R1/R2/R3 同族;LLM 判官/投票/势函数全灭)。

## 产物
`src/runs/e023_ds7b_dev/`;`src/experiments/e022_constraint_audit/apply_stack.py`
(`pred_stack.sql` + `metrics_stack.json`);互补:`p0a_complementarity/results_e017_x_e023.json`。
