# e008 — 绑定式组件继承(SQLState 作为生成基底,而非解释文本)

> 协议:见 `../PROTOCOL.md`(全部冻结,本实验唯一变量 = 历史/继承机制)。
> 中心机制问题(论文核心):**SQLState 能否从"日志与解释"变成真正控制下一轮 SQL 组件
> 继承的生成状态?** 若 INHERIT/EDIT 只是提示词输出、SQL 仍由模型自由重写,创新强度不足
> ——因此本设计的核心是**绑定(binding)**:继承类轮次的 SQL 由装配器从状态+增量确定性生成。

## 1. 机制对比(a/b 是论文的中心对照)

| | 历史表示 | SQL 来源 | 状态角色 |
|---|---|---|---|
| e005(已有) | 整段结构化响应 | 模型自由写 | 无 |
| **e008a** | **SQLState 摘要块** | 模型自由写 | **解释文本**(非绑定) |
| **e008b** | SQLState 摘要块 | **继承类=装配器确定性生成;SCRATCH=自由写** | **生成基底**(绑定) |

**e008b vs e008a = "状态作为解释 vs 状态作为基底"的直接对照**——同 prompt 信息量,唯一差别
是决策是否绑定生成。这是可证伪的机制实验,不是 prompt patch。

## 2. e008b 绑定机制(核心设计)

模型输出(继承类轮次不再要求写完整 SQL,写决策+增量):
```
INTENT: ...
OPERATION: REFINE|PROJECT|AGGREGATE|SORT|COMPARE|SET|SCRATCH
COREF: ...
DECISION: inherit | scratch
EDITS:                       # 仅 DECISION=inherit;组件级增量,词表见下
  select = COUNT(*)
  where += airlines.Airline = 'JetBlue Airways'
  order_by = none
SQL: SELECT ...              # 仅 DECISION=scratch 时作为最终 SQL;inherit 时仅作审计对照
```
**装配器**(`state/assembler.py`,sqlglot,对前轮 committed SQL 的 AST 施加增量):
- `select = <exprs>|*|COUNT(*)`(整体替换 SELECT 列表)
- `where += <cond>` / `where -= <cond>` / `where ~= <old> -> <new>`(合取增删改)
- `group_by = <cols>|none`,`having += <cond>`,`order_by = <expr ASC|DESC>|none`,`limit = <n>|none`
- 词表刻意对齐 CoE-SQL 的 14 条 edit rules(EditSelectItem/EditWhereCondition/...),但由**代码执行**
  而非模型改写——这就是与 "CoE+JSON" 的本质区别。
- 装配失败(前轮不可解析/增量超词表)→ 回退模型 SQL 行,trace 记 `assembled=false`。
- 每 turn trace 增记:decision、edits、assembled、model-SQL 与装配 SQL 的分歧标志
  (**决策一致率** = 免费的机制诊断:模型宣称继承却写出不一致 SQL 的比例)。

## 3. 消融阶梯(全部全量,门按 PROTOCOL)

| # | 变量 | 回答 | 门(vs e005 0.6151/0.386) |
|---|---|---|---|
| e008a | 状态摘要历史(非绑定) | 历史**表示**本身值多少 | 任一指标显著↑ |
| **e008b** | +绑定装配 | **绑定是否优于解释**(中心) | **IM-TS 稳定↑ 且 cascade≤1.8 且 ≤2.5s/turn** |
| e008c | +transition 检索(按 OPERATION 检索 train 转移示范) | 检索补多少 | 在 b 之上再↑(仅 b 过门后做) |

预注册的失败判读:
- a≈b≈e005 → 状态历史整体无效,机制假设死,如实记录;
- a↑ 而 b 不再↑ → 收益在表示不在绑定,"生成基底"主张不成立;
- b↑IM 但 cascade 回弹>2 → 绑定复活级联,承诺-级联权衡为负,如实记录。

## 4. 实现清单
| 文件 | 内容 |
|---|---|
| `state/summary.py`(新) | committed SQLState → 紧凑状态块 |
| `state/assembler.py`(新) | 增量词表解析 + sqlglot AST 装配 + 失败回退 |
| `gen/structured.py`(改) | v2 输出格式(DECISION/EDITS);history_mode=state_summary |
| `gen/parser.py`(改) | 解析 DECISION/EDITS 段 |
| `pipeline/runner.py`(改) | 绑定分支:inherit→assembler(prev_sql, edits) |
| `analysis/cascade.py`(新) | 级联仪表(每 run 必报) |
| configs | e008a/b(/c) 三份,唯一变量递增 |

**模型输入(ICL 核心,回填 2026-07-11)** — 每轮喂给 Qwen3-8B 的信息:
- e008a:system(INTENT/OPERATION/COREF/PROJECTION/SQL)+ 3 玩具示范 + 当前库 DDL+内容行+PKFK +
  **历史=前轮 [State] 摘要块**(focus 表/constraints/projection/sql,非完整响应)+ 当前问题。
  **vs e005 唯一差异 = 历史表示**:完整响应 → SQLState 状态摘要。
- e008b:同 e008a,但 system 增 DECISION/EDITS 段;inherit 轮 SQL 由 assembler 从(前轮SQL+EDITS)
  确定性生成。**vs e008a 唯一差异 = 生成绑定**(SQL 来源:模型自由 → 装配器)。

**时间**:设计+实现 2026-07-09;全量跑分 2026-07-10。
**结论**:**两级均 FAIL,预注册失败判读精确命中,机制假设在 Qwen3-8B 上否定**。

| | QM-TS | IM-TS | cascade | 备注 |
|---|---|---|---|---|
| e005 基线 | 0.6151 | 0.386 | ~1.53 | |
| e008a 状态摘要历史 | 0.5985 | 0.348 | 2.11↑ | 表示更差:prose 历史带信息 |
| e008b 绑定装配 | **0.4846** | 0.263 | 1.95(P(错\|前错)=88%) | **绑定复活级联** |

e008b 诊断:inherit 63%(756/1203)、装配成功 89%(fallback 85)——**装配器无辜**;
**diverged 49%(331/671)**:模型自由 SQL 与其声明 EDITS 的装配结果一半不一致,且自由 SQL 更常对
——**自由重写在暗中修正自己声明的错误增量**。机理:弱模型单轮 ~60% 正确率 → 40% 继承基底是错的,
绑定=锁死错误传播(88% ≈ CoE 的 83%)。

**机制答案(稳定,论文可写)**:structured 的级联打断优势恰恰来自每轮自由重推导;显式继承
(表示或绑定)重建对前轮脏状态的依赖,反转优势。**承诺-级联权衡在自身预测状态上为负**。
反向解释 Rose-SQL:其检索 train 的 GOLD 转移模式(干净基底),非自身脏状态——
剩余未测分支 = e008c'(transition 检索,叠在 e005 上而非 a/b 上)。
