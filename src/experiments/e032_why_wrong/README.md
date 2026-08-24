# e032 — 为什么填不对槽?错误根因归因(回答用户 Q2)

- **目的**:模型填错 IR 槽是**上下文缺失**、**schema 未对齐**、还是**别的**?按 pred→gold 槽 diff
  把 345 个 dev 错误归到主因,用计数回答"schema 方法/去上下文化能不能帮上"。
- **零 API**;归因规则:约定优先(避免多表列名污染 sibling)→ 值 → 上下文省略 → schema sibling。

## 结果(345 dev 错误)

| 根因 | 占比 | 可被什么方法 target |
|---|---|---|
| **SCHEMA_SIBLING**(绑到相似列/表:同名跨表、近名同表) | **28%** | schema-role-linker |
| **OTHER**(真推理错:聚合逻辑、嵌套等) | **27%** | 无(需能力) |
| **CONVENTION**(*/named、DISTINCT、count) | **25%** | 无(benchmark 约定) |
| **CONTEXT_ELLIPSIS**(省略句+backref,scope 错) | **10%** | 去上下文化 |
| VALUE(仅字面值错) | 5% | R2(已收割) |
| TABLE_OTHER | 5% | — |

## 回答 Q2(直接)

1. **上下文缺失只占 10%** —— "恢复独立语义"的靶子很小,不是主因;
2. **schema sibling 占 28%,是最大单一可 target 类** —— 证实你的判断:错误不是"没看到 schema",
   是"看到相似列/表后绑错"。但 **schema 全量本就在 prompt 里**,所以 M-Schema 失败是必然
   (给两个 sibling 都加信息,不帮你在它们之间选——需要的是"本问题中该列扮演什么角色",
   是判定不是信息);
3. **约定 25% + 真推理 27% = 52% 既非 schema 也非上下文可解** —— 这一半只能靠能力(权重)。

**结论**:role-linker 有真实靶子(28%),但**它必须是训练的**(e012 证明孤立 role-linking
in-context 反而 -5.6);去上下文化靶子小(10%)。schema 侧空间存在但**不在展示格式,在 linking
决策的训练**——与 TP-Link/JOLT-SQL 一致(它们都是训练 linking,不是改 schema 格式)。

## 产物
`attribute.py`(--run 可换)。
