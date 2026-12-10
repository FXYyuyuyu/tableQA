# e200 结果先行程式(用户第 2(3) 点;针对 e198 的 A 投影决策 / C 取值落列)—— 写于跑之前(2026-10-09)
`gen_mode: resfirst`(paradigms.resfirst):输入 = DDL(含 3 行样例)+ 含对话中字面值的真实行(取值索引 → 表.列 → 整行 2 条)+ 此前问句 + 上一轮答案列 + 上一轮 SQL;
输出 RESULT COLUMNS(投影规则:只用于排序 / 筛选的聚合不入、"哪个 X"给 X、排序列不入、追问沿用上一轮列)/ VALUE CHECK(值落列、"number of"是现成列还是计数)/ EXAMPLE ROWS / SQL。
think 开、无检索示例。J7 `preview.py`(346 段 / 68 段:'PU_MAN' → employees.JOB_ID、jobs.JOB_ID)。
**train 门(用投票设计指标,`e197_style_chains/vote_metrics.py`)**:替换 e005 或 e007(及 e199 重组池中的空槽)后,争议轮入正确组 / 错误组比 ≥ 现役最好(A7 1.86),
翻对 / 翻错 精度 ≥ 71%、净 ≥ +3、库 5 折无负折;同时报单链、与池同错率、A / C 类错误轮上的改对数(e198 cases)。
**dev 一次**:过门后完整栈。
