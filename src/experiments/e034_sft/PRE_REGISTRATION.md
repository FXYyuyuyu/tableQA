# e034 SFT 预注册(开训前锁死,跑完不改判据)

> 用户定调(2026-07-21):**不做机制诊断论文;达成 SOTA 是基本项,还须有不可替代的方法贡献。**
> 故实验必须同时证明两件事:(1) 清过 SOTA 地板;(2) 贡献层 B1 在 gold-SFT 结构上给不了的轴上赢。

## 口径(锁死)
- 主指标 **EX(单库,对标 MTSQL-R1 那张表)** + **TS(多库,对标 Rose-SQL)** 双报;
- SParC dev 全量 1203 轮;推理 = predicted history(与部署一致,**不是** teacher forcing);
- 换算校准:我们 5 次全量实测 EX↔TS ratio 0.911~0.924,gap +5.3~6.3pp。
- SOTA 参照:MTSQL-R1 SParC **79.0 EX**(4B, SFT+RL);Rose-SQL **72.73 TS**(≈79 EX)。

## 三个实验臂
- **B0 = gold-history SFT**(短程,9025 轮,`sft_b0.jsonl`)。SOTA 地板。谁都会做,不算贡献。
- **B1 = predicted-history SFT**(`sft_b1.jsonl`,历史 = 模型自身 e024 预测,30% 含错)。
  贡献层:直攻曝光偏差/级联——gold-SFT 结构上学不到"从被污染历史产出正确当前轮"。
- 训练配置(LoRA)、评测脚本、随机种子:B0/B1 **完全一致**,唯一变量 = 训练历史 gold vs predicted。

## 预注册门(两层,都要过)

### 层一:SOTA 地板(B0 或 B1 任一达成即入场)
- **G-floor**:dev **EX ≥ 79.0**(= MTSQL-R1)或 **TS ≥ 72.73**(= Rose-SQL)。
  未过 → 8B SFT 未清 SOTA,方向需重估(可能须上 RL,工程另议)。

### 层二:B1 的不可替代贡献(必须在多轮轴上赢 B0)
判据**不是**头条 EX(允许 B1≈B0 的 QM-EX),而是:
- **G1-cascade**:B1 级联系数 < B0 级联系数,且降幅 ≥ 15%(错误恢复能力);
- **G1-IM**:B1 的 **IM 涨幅 > QM 涨幅**(多轮特异增益,非逐轮均匀提升);
- **G1-recovery**:限定"前一轮 predicted 错"的子集,B1 当前轮正确率 > B0 ≥ +3pp。
- **三者过 ≥2** → B1 贡献成立(错误恢复是 gold-SFT 给不了的多轮能力)。
- **全不过** → 诚实否定:gold 轨迹已隐式教会恢复,predicted-history 增强无增量。
  此时贡献层需换(schema-linking 辅助任务 / 错误塑形 RL),或方向重估。

## 消融与归因(论文必需)
| 臂 | EX | TS | 级联 | IM | 贡献归属 |
|---|---|---|---|---|---|
| training-free 66.0/72.0(已测) | 72.0 | 66.0 | 2.75x | 43.6 | 起点 |
| B0 gold-SFT | ? | ? | ? | ? | 地板(非我们) |
| B1 predicted-SFT | ? | ? | ? | ? | **我们的 Δ** |
- 头条数字来自 B0(标记为"标准 SFT,非本文贡献");
- **本文贡献 = B1−B0 的多轮轴增量**,单独量出,不与地板混淆。

## 训练超参(锁死)
- base Qwen3-8B;LoRA r=16 α=32 dropout=0.05,target=all-linear;
- max_seq_len 4096(覆盖 p99);think 保留(+3.58pp 杠杆,与 e017 一致);
- lr 1e-4 cosine,warmup 3%,epoch 2,eff batch 32(grad accum);bf16 + grad checkpointing;
- 2×4090:先 1 卡 smoke(50 步)验证 loss 下降与显存,再全量。

## 风险(诚实登记)
1. trl 0.9.6 × transformers 4.57.1 版本偏斜,可能需修 API(smoke 阶段暴露);
2. B1 可能 = B0(gold 已隐式学会恢复)——层二判据就是为此设的证伪闸;
3. 8B SFT 可能落 78-79 = 逼平而非超越 4B+RL 的 79.0 → 层一可能须靠 B1 的多轮增量顶上去。
