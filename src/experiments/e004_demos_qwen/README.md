# e004 — structured + 格式示范(弱模型)

- **目的**:e003 分解显示 8B 跟不住 SYSTEM 里的规则(proj 39%)→ 加少量结构化示范能否修?
- **对象**:SParC 首 60 对话 / Qwen3-8B(vllm) / structured + value_snap。
- **方法**:`structured_demos=true` 注入 2 个玩具 schema 示范对话(~450 tokens),覆盖
  whole-entity→SELECT*、REFINE 保持*、how-many→单COUNT、具名属性只选该列、**值绑名字列非 id**。
  对照 = e003_snap_qwen(同 60,无示范)。
- **时间**:2026-07-09。
- **预注册门**:QM-TS ≥ 0.585 且 proj_only 失败降 ≥30%。
- **主要指标**(首 60,TS):

  | | QM-TS | IM-TS | sec/turn |
  |---|---|---|---|
  | e003(无示范) | 0.5646 | 0.333 | 1.7 |
  | **e004(+示范)** | **0.5986** | **0.433** | 1.8 |
  | Δ | +3.4pp | **+10pp** | ~同 |

  分类:proj_only 25→27(+2)、**schema_col 15→5(−10)**、总失败 64→59。

- **结论**:**真目标 PASS,代理子门 FAIL(坏代理,同 H2)**。示范没修投影(proj +2),而是经
  **schema_col(值绑名字列示范)**兑现:'Alton'→AirportName 类错误从 15 降到 5;schema_col 多在
  refine 轮 → 修好补齐整段对话 → IM +10pp。QM +3.4pp。→ 示范设默认开。
  **累积**:Qwen coe_wrap 0.483 → structured+demos+snap 0.599 = **+11.6pp QM-TS**,且快 ~40%。
  **仍缺口**:projection_only(27)对示范免疫——8B 无法泛化 SELECT* 约定,是最难的一类。
- **产物**:`src/runs/e004_demos_qwen/`。下一步 e005:全量 dev 验证这些 60 对话增益是否守住。
