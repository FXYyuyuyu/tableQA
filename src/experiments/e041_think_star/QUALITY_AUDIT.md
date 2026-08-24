# e041 Stage-A 质量审计(2427 例,2026-07-26)

分层审计(provenance × dirty × 长度桶,96 例样本 → AUDIT_100.jsonl)+ 全量自动红旗扫描。

## 结果:语料干净,可进 Stage A 训练

| 检查 | 结果 | 判定 |
|---|---|---|
| target 完整性 | 0 缺 `<think>`、0 缺 `SQL: SELECT`(全 2427) | ✓ |
| RAG 泄漏(think 引用检索上下文) | proper-STaR 63/1987(3%)= RAG-distill 18/440(4%) | ✓ **同率 = 通用推理措辞误报**,非真泄漏(mining 无检索亦 3%) |
| think 长度(字符) | p10=982 / p50=1668 / p90=4159 | ✓ 真推理轨迹,无退化 |
| A-P-SQL 严格匹配 | prompt 与 A-P-THINK 0 差异;target 全 SELECT | ✓ 干净对照 |
| dirty-recovery 指代 | 240/241(99%)think 真引用前轮 | ✓ 真级联恢复信号 |
| A-G-THINK 失配 | 295(12%)已 flag | ⚠ 留 gold-H 训练时定夺 |

## 结构验证(手查完整例 4-2)

系统 + 固定 structured demos → 当前库 schema → 前轮(question + **完整 think 响应**作 pred-H 历史)→
当前问题;target = 当前轮 think+SQL。忠实匹配 e017 推理时的 `history_mode=response`(前轮 think 入历史)。

## 关键统计(见 DATA_CARD.md)

- **2427 例**(think-eligible ≤2431,仅 4 例因不可辨识脏历史排除);82% proper-STaR / 18% RAG-distill;
- 唯一 dirty-recovery **241** 轮(pred-H 级联恢复,主臂最珍贵子集);first 859 / followup 1568;
- 全序列 token:p50=2289 / p90=3406 / p95=3911 / max=7533 → **max_seq=4096 只滤 3%**(SFT 单序列,远松于 DPO 的 2048)。

## 训练前决策(已定)

1. **max_seq=4096**(保 97%,不按 think 字符截断——按全序列 token 过滤 76 条超长);
2. **A-P-THINK 先训**(主臂,pred-H,proper-STaR 为主);
3. **A-P-SQL / A-G-THINK 对照后训**(A-P-THINK 过 G1 + 修订 G3 + pred-H 安全门之后);
4. 可选严格化:RAG-distill 里 18 条命中泄漏正则的可剔除(占 0.7%,大概率误报,暂留)。

## 待用户确认的两点

- **修订后的 G3** 具体判据(原 G3 = 非(EM↑>5 且 TS 平/降);建议细化为:gold-H 上 (ΔEM − ΔTS) > 3pp 即触发,更早捕捉形非义);
- **pred-H 安全门**阈值(建议:pred-H TS ≥ 训练自由 65.09 − 1,即不得把 pred-H 训坏)。
