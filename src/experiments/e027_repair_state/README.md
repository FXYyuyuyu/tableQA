# e027a — Repair-State patch 空间 oracle(零 API,用户 Repair-State Transition 提案的承重测量)

- **目的**:把 pred→gold 表示为**最小可执行 AST patch**(单子句、带证据、结构性保护其余部分),
  模型做**选择器**而非生成器(枚举 patch = 保证产出结构化反事实,绕开 e021 采样塌缩)。
  建检索/选择器之前先测天花板:**多少 dev 错误可被一个可枚举 patch 修对?**
  (对照:e026c 全量重生成的天花板 = fired-wrong 的 9%。)
- **patch 词表 v1**(10 类,全部 sqlglot 确定性施加,天然满足保护约束):
  DROP_PRED(i) / PRED_COL_SWAP(i,c')(值域证据枚举)/ PROJ_STAR / PROJ_PREV / AGG_SWAP(j,fn)
  / DISTINCT_TOGGLE / ORDER_FLIP / ORDER_DROP / LIMIT_DROP / GROUP_DROP。
  已知缺口:TABLE_DROP/ADD(join 手术非单子句安全,v1 不含,对应 ~11% 错误)。
- **预注册门**:dev patch-oracle ≥ 25% → 建 e027b(同构检索 + 模型选择);否则记录边界。
- **时间**:2026-07-15。

## 结果

| | dev(官方 test-suite) | train(主库 denotation) |
|---|---|---|
| 错误数 | 345 | 744 |
| 平均可枚举 patch/轮 | 5.1 | 5.3 |
| **patch-oracle** | **62/345 = 18.0%** | 105/744 = 14.1% |
| 命中类型头部 | **PROJ_STAR 38**、DISTINCT_TOGGLE 13 | PROJ_STAR 61、DROP_PRED 16 |

- **门 FAIL**(18% < 25%),但 patch 载体的天花板 ≈ 重生成载体(9%)的 **2 倍** ——
  IR 的表示力确实在涨(标签 → 示范 → patch,每步都更好);
- 命中类型迁移 L1 = 0.523(差)。部分是**标签口径伪影**:DISTINCT_TOGGLE 在主库常不可见
  (无重复行)、在 testsuite 库可见,dev/train 用了不同口径;
- **命中集中在 PROJ_STAR(61%)+ DISTINCT(21%)** —— 恰是 H2 投影约定与 e007 多重性约定
  两个"benchmark 约定"族。这 38+13 轮已被四种机制打过(约定规则文本在 system prompt 里、
  F1 无条件 -5.82、e025 警示 -5、e026c 示范 -3),全部净负:**约定类错误的 patch 存在、
  可枚举、但无 gold 时无法判定该不该打**——执行不可见 + gold 自身不一致(修一批破一批)。

## 裁决

**按预注册纪律,不建 e027b。**patch IR 的表示是对的(2x 天花板),但收获链
(触发召回 38% × 选择精度 × 不破坏)乘下来落回 +几轮的量级,与 e026c 同区间;
且最大可修类恰是四次证明"无 gold 不可判定"的约定类。
**上下文载体(同模型 in-context)的修复计划至此完整刻画并封闭**:
标签 warn(-4)→ 确定性应用(-11)→ 抽象示范(+3)→ patch 枚举(天花板 18%,不可收获)。

## 产物
`patch_space.py`;`transitions.jsonl`(105 条 train Repair-State Transition:证据+patch+保护,
IR v2 语料,SFT 线可直接复用)。
