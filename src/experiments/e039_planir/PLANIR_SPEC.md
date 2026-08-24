# PlanIR 规范(v1,数据锚定 2026-07-26)

> 一个 NL↔SQL 的**语义中间表示**,作为自研机制的核心。所有设计决策锚定 e039 错误分解实测。

## 0. 铁律(gold 隔离 + 生成方向)
- **推理时**:PlanIR 由模型从 `(NL 历史 + 当前 schema/FK + value evidence)` 生成,**再**指导 SQL。
  **测试时绝不先看 SQL 再"提取"PlanIR。**
- **SQL→PlanIR 编译器 = 纯离线工具**,只两个用途:
  1. 训练:把 gold SQL 编译成 **Gold PlanIR 标签**(正确解读的监督信号);
  2. 训练/评测:**一致性检查**——预测 SQL 是否实现了预测 PlanIR(只覆盖 6% 实现错,见 §4)。
- 与 Rose-SQL 的 Role-State 同构:训练时可从 gold 解析,推理时模型必须自己预测。

## 1. 承重假设已验证(e039,345 个 e017 错误)
- **A1 计划可见性 94%**(pred-PlanIR ≠ gold-PlanIR)→ 错误是**解读错**,PlanIR 监督有 94% 靶面;
- **A2 紧凑性 53%** 是 1-2 槽差异(半数可紧凑,半数需完整标签);
- **靶心 = O(78%,242 真列错)+ J(35%,过度/错 join)= schema grounding**;D(话语)仅 9%。
- **推论**:PlanIR 的价值主要在**把 schema grounding 决策显式化为可学对象**,不在多轮话语。

## 2. 九槽定义(可从 SQL 编译 + 模型可从 NL 预测 + 监督权重)

| 槽 | 语义(非 SQL 语法) | 编译自 SQL | 错误占比 | 监督权重 |
|---|---|---|---|---|
| **O.cols** | 输出的**具体属性**(列角色集,schema-grounded) | SELECT 列(别名归一) | **78%** | **重** |
| O.kind | whole \| attrs \| quantity(粒度) | sel_star / 单聚合 / 具名 | 含约定噪声 | **轻**(H2:约定 gold 自相矛盾,28 例翻转不可靠) |
| O.distinct | 是否去重 | DISTINCT | — | 轻 |
| **J.tables** | **最小关系集**——问题真正需要的表 | FROM/JOIN 表集 | **35%** | **重**(治过度 join) |
| J.edges | 关系角色(join 列对,schema-grounded) | ON 等式 | — | 中 |
| **F** | 语义约束(列角色, op),**非 SQL predicate** | WHERE 比较 | 24% | 中 |
| **A** | 聚合意图 + 对象(count/sum/avg/max/min/none) | AggFunc | 10% | 中(#7 "is there"→存在非count) |
| **G** | 分组意图 + HAVING 意图 | GROUP BY / HAVING | 21% | 中 |
| **K** | 排序方向 + top-k(superlative) | ORDER BY dir + LIMIT | 9% | 中(#5 youngest→ORDER age LIMIT) |
| **X** | 集合/比较集/子查询语义 | UNION/INTERSECT/EXCEPT/嵌套 | 26% | 中 |
| **D** | 话语转移:scope{new\|refine\|reset} + 继承约束签名 | 对比前轮 SQL | 9% | 轻-中(多轮差异化,但面小) |
| R | 结果实体 | 主表 | 14% | **并入 J.tables** |

**关键设计(据数据)**:
- **O 拆分**:`O.cols`(真列错,重监督)与 `O.kind`(whole/attrs 约定,轻监督)分开——**不让约定噪声污染列监督**(e039:270 个 O 错里仅 28 是纯约定翻转,242 是真列错);
- **J 加"最小性"**:监督目标是**问题真正需要的最小表集**,直接治 35% 的过度 join(#16/#17 gold 单表 pred 硬加 join);
- **F/A/G/K/X 语义化**:存 `(列角色, op)` 而非字面 predicate;A 存"聚合意图"(存在性 vs 计数);K 存"superlative→方向+topk";让模型学**意图**不是**语法**。

## 3. 训练单元(context → Gold PlanIR → SQL)
```
[system: 你先产出 QUERY PLAN,再产出 SQL]
[few-shot: 若干 (问题 → PlanIR → SQL) 示范]
[schema: DDL + PK/FK + 3 value 行]
[history: 前轮 (问题, PlanIR, SQL) —— B0 规范格式,统一序列化]
[current question]
→ assistant:
   PLAN:
     O.cols: [...]  O.kind: attrs  J.tables: [...]  J.edges: [...]
     F: [...]  A: ...  G: ...  K: ...  X: ...  D: refine, inherit=[...]
   SQL: <gold>
```
- **Gold PlanIR 标签 = 编译器从 gold SQL 离线产出**(正确解读监督);
- **统一序列化**(沿用 e038 教训):历史/chosen/rejected 全 B0 规范格式,多样性只在内容;
- **推理**:模型自己产 PLAN 再产 SQL;PLAN 由 `(NL+schema+FK+value)` 生成,**不看 gold**。

## 4. 一致性检查(离线工具,只覆盖 6%)
- 编译**预测 SQL** → pred-SQL-PlanIR;对比**模型预测的 PLAN**:
  - 不一致 = 解码错(SQL 没实现模型想要的 plan,e039 的 6% 表面错)→ 可触发确定性重解码/修复;
  - 一致但错 = 解读错(94%)→ 一致性检查抓不到,靠 PlanIR-SFT 的梯度监督修。
- **诚实边界**:一致性检查**不是**语义验证器(它抓实现错不抓解读错),只补那 6%。

## 5. 为什么这可能抬升上限(理论)+ 诚实风险
**抬升理论**:SQL-only SFT(B0)把 schema grounding 决策**隐式**学(错 78%/35%);PlanIR 把
`O.cols + J.tables` 决策**显式化为中间监督目标** → 难点被隔离、被直接监督 → 信息密度更高。
**诚实风险**:
1. **MTSQL-R1 反例**:结构化轨迹 SFT(75.1)< SQL-only SFT(78.3)——加结构可能有害(长度/噪声);
2. **in-context 无效**(e028 已证):PlanIR **只能作训练目标**,不能作推理支架(模型会产错 PlanIR);
3. **O.kind 约定噪声**:whole/attrs 部分不可靠,已降权;
4. **能否泛化到 dev 未见库**:O.cols/J 是 schema 特定的,但"最小 join""意图化聚合"是行为级、可能迁移(e024 L1=0.112 支持)。

## 6. 判决性 A/B(全量前,几百样本)
B0 SQL-only 目标 **vs** PlanIR-augmented 目标,同批小规模训,测 turn-level(gold-H)**抬升 or 拖累**。
- 抬升 → 全量 PlanIR-SFT(+ 后续叠级联修复);
- 拖累 → 结构化 SFT 对 SParC 无效(印证 MTSQL-R1),PlanIR 退回"O+J 定向监督"或重估。
