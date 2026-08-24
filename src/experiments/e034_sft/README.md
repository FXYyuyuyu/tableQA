# e034 — SFT(无 think,QLoRA):**层一失败,答复 think 问题**

- **目的**:B0(gold 历史)建 SOTA 地板 + B1(预测历史)贡献层。SParC train 9025 轮,Qwen3-8B
  QLoRA(r16,4-bit),max_seq 4096,think=False(目标无 CoT),2 epoch,单卡 GPU1。
- **推理**:predicted history(部署口径),think=False(与训练目标一致),structured plan + demos + snap。

## 结果矩阵(SParC dev 全量)

| 系统 | QM-EX | QM-TS | IM-TS | IM-EX | QM-EM |
|---|---|---|---|---|---|
| 训练自由 e017+栈(**think**) | **72.0** | **66.0** | 42.7 | 49.8 | 55.8 |
| B0 gold-SFT e1 | 67.66 | 63.09 | 42.7 | 48.8 | 59.0 |
| B0 gold-SFT **e2** | **68.83** | **64.34** | 46.2 | 51.9 | 60.7 |
| B1 pred-SFT **e2** | 68.0 | 64.17 | **48.1** | **52.8** | 61.3 |
| SOTA(MTSQL-R1 / Rose-SQL) | **79.0** | **72.73** | — | — | — |

## 层一(SOTA 地板):**FAIL,决定性**
- 无 think SFT 最佳(B0 e2)= **68.83 EX / 64.34 TS**,**低于训练自由 think 基线(72.0/66.0)**,
  更远低于 SOTA 79。
- epoch1 < epoch2 → **不是过拟合,是无 think SFT 本质封顶 ~68 EX**。
- **核心诊断**:**EM 涨 +5pp 但 EX 跌 -4pp** = 模型学到 gold SQL **形式**(字符串匹配↑)却丢了
  **语义**(执行正确↓)。与 e020/e008c'("检索教形式不教语义")同 signature,现在 SFT 上复现。
- **机制解释**:think 让模型**推理到**正确答案(可为非 gold 形式);无 think SFT 逼模型贴 gold 形式,
  记不住精确 gold 时就产出"像 gold 但错"的 SQL,丢 EX。

## 层二(B1 多轮贡献):**FAIL(1/3 门)**
`multiturn_metrics.py` B1 vs B0(e2):
- G1-IM(IM 涨 > QM 涨):**PASS**(IM +1.9 vs QM -0.17);
- G1-cascade(降 ≥15%):**FAIL**(级联 3.09→**3.46 升**);
- G1-recovery(+3pp):**FAIL**(恢复 -5.6pp)。
- **诊断**:B1 不是"更会恢复",而是**更两极分化**——整段全对的对话变多(IM↑),但一旦错更易崩
  (级联↑/恢复↓)。**预注册的错误恢复假设被否定。**

## 结论(直接回答用户 think 问题)
1. **无 think SFT 更差**:think 承载语义理解,训无 think 直接输出把小模型变成**形式模仿器**
   (EM↑/EX↓)。→ **think 是必须的**,不是可选。
2. B1 的预测历史训练在 IM 上有正 signature 但整体不成立(级联反升)。
3. **无 think SFT 方向否定**;下一步 = **think-SFT**(见下)。

## 下一步:think-SFT(B2)
在训练目标里保留推理链(STaR / reject-sampling 式:用 e024 train run 中**答对轮的自身 think 轨迹**
作为正例,保留 think 的 +3.58pp 语义增益 + SFT 的 gold 拟合)。语料 e024 已有(train+think,~73% 对)。
代价:CoT 使序列更长(训练+推理更慢),且 QLoRA/8B 未必到 79,但这是清 SOTA 地板的必经路。

## 产物
`src/runs/{sft_b0,sft_b1}/`(LoRA);`/data/fxy/models/*_merged`(评测用);
`export_sft.py`/`train_lora.py`/`merge_lora.py`/`run_eval.sh`/`multiturn_metrics.py`;`PRE_REGISTRATION.md`。
