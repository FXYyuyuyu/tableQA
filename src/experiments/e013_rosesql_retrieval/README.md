# e013–e016 — Rose-SQL 轨迹检索组件(C2/C/B)复刻

> Rose-SQL 论文(repo 根 PDF)复刻的第二组件:从 train 检索 GOLD 转移轨迹注入。C1(Role-State,
> e012)另见其目录。**base 已确认可比**(e001/e005 = 61.5 ≈ 论文 base 61.68),故 11pp 全是机制。

- **目的**:复现论文最大单项增益 Evolutionary Trajectories(+4.25,base 61.68→70.00),
  修 58% "结构对但链接错" 的失败。
- **对象**:SParC 全量 dev(422 对话/1203 turns) / Qwen3-8B(本地 vllm)。
- **方法(逐级叠加,唯一变量递增)**:检索 train 相邻轮 GOLD 转移(prev SQL→cur SQL),注入当前问题前。
- **模型输入(ICL 核心)** — 每轮喂给 Qwen3-8B 的信息 = e005 全部(structured system + 3 示范 +
  当前库 DDL+内容行+PKFK + 前轮完整响应历史 + 当前问题)**+ 当前问题前注入 k=2 个 gold 转移示范**。
  各级**唯一输入差异**:

  | 实验 | 转移检索/注入的输入形态 | QM-TS | vs e005 |
  |---|---|---|---|
  | e005 base | (无转移注入) | 0.6151 | — |
  | e008c' | OPERATION+词重叠选,**无同构过滤**,注 SQL 对 | 0.6052 | -1.0 |
  | **e013 C2** | +**Role-State 同构过滤**(train prev-SQL 结构==当前 from-state) | 0.6176 | +0.25 |
  | **e014 C** | +每条转移注 `Target Role-State:<roles>`(推理轨迹) | **0.6226** | **+0.75** |
  | e015 B | 检索改 **bge 嵌裸问题**语义 Sim | 0.6035 | -1.2 |
  | **e016 B'** | bge 嵌 **context-pair `prev [SEP] cur`**(修省略问题) | 0.6168 | +0.17 |

- **时间**:2026-07-11 ~ 07-13,各 ~35min。
- **预注册门**:逼近论文 trajectory 检查点 70.00。
- **结论**:**FAIL(最佳 e014 +0.75pp,远未达论文 +4.25/70.00)**。诊断链:
  ① 同构过滤(e013)修掉 e008c' 跨库结构模仿 +1.2pp——诊断正确;
  ② 推理轨迹注入(e014)+0.5pp——faithful 补 R 迹有效;
  ③ bge 裸问题(e015)-1.9pp:**省略 follow-up 无内容→嵌入噪声**(论文检索前有 M-schema 问题改写,我缺);
  ④ context-pair(e016)修好 e015 退化(+1.3),但**检索法(词重叠 vs embedding)几乎不影响总分**。
  **根因(错误审核)**:同构过滤覆盖 99%,但检索到的是**同结构却语义无关**的转移;更关键——
  **跨库转移只能教通用 operation 模式(模型已会),教不了当前 schema 的列/值**,故检索再准也捞不到
  可迁移信息 → 组件在我们 setup 下封顶 ~+0.75pp。**Rose-SQL 每组件的 faithful 逐个复刻均未复现论文
  增益(C1 -5.6/C2+C +0.75/B ~0),根因=组件深度互依**(embedding 需问题改写、Role-State 需轨迹锚定)。
- **产物**:`src/runs/e013_iso_retrieval_qwen` … `e016_ctxembed_qwen`;
  基建:`planning/transition.py`(同构+embedding 检索)、`planning/build_embeddings.py`、
  `state/rolestate.py`(10 维数字化)、bge `/data/fxy/models/bge-base-en-v1.5`。
