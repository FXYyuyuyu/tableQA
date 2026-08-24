# e041 A-P-THINK Stage-A 判决(2026-07-27)

## 结果:NEUTRAL(中性偏负)—— 但**逃出了形非义崩塌**,这是新发现

| 口径 | STaR A-P-THINK | training-free e017 | Δ |
|---|---|---|---|
| gold-H QM-TS | 71.82 | 72.32 | **−0.50** |
| gold-H QM-EM | 65.59 | 65.25 | +0.34 |
| gold-H QM-EX | 75.56 | 76.97 | −1.41 |
| pred-H QM-TS | 64.26 | 65.09 | **−0.83** |
| pred-H QM-EM | 54.78 | 55.78 | −1.00 |
| pred-H QM-EX | 69.08 | 70.82 | −1.74 |

**门**:G1(gold-H≥71.32)PASS;修订 G3((ΔEM−ΔTS)=0.84 ≤3)PASS;pred-H 安全(≥64.09)PASS;
**G2(pred-H>65.09)FAIL**。

## 与前三次 SFT 失败的关键区别

| 实验 | 签名 | 判定 |
|---|---|---|
| e034 无think SFT | EM+5 / EX−4 | 形非义崩塌 |
| e039 结构 IR SFT | EM+8 / TS−7 | 形非义灾难 |
| e038 DPO | EM+13 / TS−1 | 形非义 |
| **e041 think-STaR** | **EM 平/降,TS 平/降(均匀 −0.5~1.7)** | **中性,逃出形非义** |

**think-STaR 是第一个不塌成 EM↑/TS↓ 的 SFT 变体**——保留 think + 纯 SQL 目标确实避开了前三次的崩塌
模式(修订 G3 PASS)。**但它也没抬升**:pred-H 反降 0.83,gold-H 降 0.50。

## 机制诊断(诚实)

**在强基座上模仿自身答对的轨迹是"信息无增益"的**:模型推理时本就产出这些轨迹(training-free),
SFT 拟合它们只是复现同样行为,还因 QLoRA 正则/微遗忘轻微退化。vanilla STaR 的根本局限 = 拒绝采样
自身正确输出再 SFT,不注入模型尚不具备的能力。这与全程主线一致:**SFT 只有注入新信息才有用,自我
模仿不是新信息;而改变 form(无think/结构)会崩成形非义。think-STaR 穿过了针眼(不改 form、保 think)
→ 不崩,但也就没了杠杆。**

## 诚实边界 / 唯一未测的细化

- 这是 Stage A,仅 **27% train 覆盖(2427 例)**,其中 dirty-recovery(级联恢复信号)只 **241 例**;
- **G2 失败可能因为(a)自我模仿信息无增益(主假设),或(b)dirty-recovery 太少不足以动级联**;
- Phase 0b(全覆盖,dirty-recovery ~3x 到 ~700-900)是唯一能区分 (a)/(b) 的实验,但先验低
  (主臂整体持平,信息无增益的解释更简约);
- −0.83pp 在 greedy+batching 噪声(~0.3pp)之外但小,严格说 STaR ≈ training-free(双口径 ±1pp 内)。

## SFT 家族完整地图(本会话收口)

强 8B 上:no-think SFT 崩、结构 SFT 灾、DPO 崩、**think-STaR 中性**。→ **SFT 无法抬升这个强基座的
语义上限**;唯一动过 pred-H 的仍是执行接地(部署栈 67.00)。自研最优仍是 **training-free + 执行接地栈**。
