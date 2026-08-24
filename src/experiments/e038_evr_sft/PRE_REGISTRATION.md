# e038 — EVR-SFT:执行验证恢复轨迹训练(重设计的训练线,开跑前锁死)

> 用户约束(2026-07-22):不做 SQL-only SFT(放大级联)、不做朴素 pred-history SFT(B1=学一致性
> 非恢复)、**不做普通 think-SFT**;MTSQL-R1 证明 agentic 训练有效,但其 +3.9 RL 增益在 gold-H
> 下测得,非纯恢复能力,含复杂推理/执行验证/记忆验证/过程奖励/自纠正。

## 诊断基础(e036 矩阵,全在线)

| | gold-H TS | pred-H TS | 级联税 EX | IM-TS |
|---|---|---|---|---|
| e017 think | 72.32 | 65.09 | -6.15 | 42.7 |
| B0 SQL-SFT | 73.40(+1.08) | 64.34(-0.75) | -7.48(+1.33 恶化) | 46.2 |
| B1 pred-H SFT | 73.65(+1.33) | 64.17(-0.92) | -8.14(+1.99 恶化) | 48.1 |

**两种能力解耦**:turn-level 解析(SFT 已达标)≠ 污染历史鲁棒性(SFT 破坏之,think 部分拥有)。
撤回"无 think SFT 丢语义";think 的价值重新归因 = 污染历史处理/上下文再解释。

## 方法:EVR-SFT(agentic-lite warm start,单卡可行)

**训练目标 = 带真实执行反馈的验证-纠正轨迹**,MTSQL-R1 Warm-Start 的同族,三点差异化:

1. **真实恢复 episode(他们没有的)**:历史 = 模型自身真实错误(e024/e031 train traces 的
   predicted history),轨迹展示 propose(真实错误 SQL)→ execute(真实 DB 反馈)→ verify 发现
   问题 → correct(来自 train 池中答对的分支)→ finalize gold。gold-H rollout 永远不含这种样本;
2. **确定性证据验证器**:verify 步骤由外部可计算证据驱动(执行结果、R1 FK 支持、R2 值域、词法
   支持检查 gap34pp)——e028 已证自报证据继承误读,判别性证据必须外部计算,故 verify 内容
   用确定性工具产出,不用 LLM 自查文本;
3. **评测双口径 + 级联税为头条指标**(我们引入的量),不藏 pred-H。

**轨迹来源** = train-1000 上的 TOP5 分支池拒绝采样(e037 证明轨迹可用 oracle 80.8%、后处理注水
仅 0.8pp)。已有 e024(e017 配置)+ e031(e014 配置),补跑 e008a/e020/e005 配置 ≈2h。
**损失掩码**:observation(执行输出)不计损失,只训 action/推理/SQL(MTSQL-R1 同法)。

**推理**:runner 增加 agentic 循环(max 2-3 次 execute 工具调用),R 栈保留为最终兜底。

## 预注册门

- **层一(地板,双口径)**:gold-H EX ≥ 76.5(≥B0,不能倒退)且 pred-H EX ≥ 70.8(≥e017,
  SFT 首次不伤部署口径);
- **层二(贡献,靶=级联)**:
  - G-cascade:级联税 < -6.15(优于 base,而非仅优于 B0);
  - G-recovery:P(当前对|前轮错) 显著 > B0;
  - G-IM+QM:IM 与 QM **同升**(B1 只升 IM 的病要修好)。
- 失败面登记:8B QLoRA vs 4B 全参未知;4B 上他们 trajectory-SFT(75.1)未胜 SQL-only(78.3),
  故我们的胜负手**必须**是恢复 episode(他们结构上没有),不是轨迹格式本身。

## 阶段与成本
A. train 池补齐(e008a/e020/e005 配置 × train-1000,~2h GPU1)→ A2 轨迹挖掘(零 GPU);
B. QLoRA 训练(~6h);C. agentic 推理 + 双口径评测(~1.5h)。

---

# 修订(2026-07-23,严格审计后):EVR-SFT 单路 → 两路径

**触发**:用户审计要求验证器 precision≥0.95。Stage-B 诊断(`validate_subrules.py`,train,DB-split
held-out,不碰 dev):**所有结构化 intent 子规则 16-43% 精确,无一达门**;domain 88%(收紧到 68%
更差);**仅 exec(100%)+ fk(100%)达门**。故投影/语义**无高精度在线信号**,不走假 verify。

## 冻结协议(见 VERIFIER_VERDICT.md)
- 在线硬验证器 = **exec + fk only**;
- 数据两路(`mine_v2.py`):
  1. **Agentic Recovery SFT**(小,~88 states):exec/fk expert-corrected recovery demonstration;
  2. **Same-State DPO**(主力,~1600+ 增长中):(污染状态, chosen=gold, rejected=模型真实错误);
  3. clean replay(防遗忘,capped 4000)。

## 修订预注册门
- **主假设**:Same-State DPO 降低级联税(直接提升 P(gold|污染状态) 相对 P(wrong|污染状态));
  门 = **pred-H 级联税 < e017 的 -6.15**(优于 base)**且 pred-H EX 不低于 B0 68.83**;
- **消融(用户第6点)**:B0(SQL-SFT)| B1(朴素pred-hist)| Recovery-SFT-only | +DPO | +DPO+replay;
  逐层归因,DPO 的净贡献必须单独量出;
- **表述纪律**:recovery 用 "expert-corrected demonstration"(correct=gold label 非模型自然生成);
  不宣称"gold-history rollout 不含恢复"(MTSQL-R1 当前轮内也 propose→correct;差异是**污染的前轮
  历史** + **确定性外部 verify vs 他们的 LLM memory-verify**)。

## 开训前剩余(不自动进入)
1. pool 跑完(e038b/c)→ 全量 mine_v2 + 全量审计报告;
2. runner agentic dry-run(20-30 条,未训 B0):验 tool tag 解析、observation 格式一致、循环上限、
   PASS 即停/FAIL 才修、超时 fallback、推理无 gold 字段;冻结 tool schema + prompt;
3. DPO 训练配置(trl DPOTrainer)+ recovery/replay SFT 配置。
