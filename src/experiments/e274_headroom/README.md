# e274 剩余空间核算(零 GPU,dev,现役最优 e268)
`headroom.py` / `headroom.log`,`eclass.py`,`em_select.py`,`groupby_convention.log`。
| 方向 | 量 |
|---|---|
| 写法(EM) | 执行对但 EM 错 107 轮;只差写法的段 41(其中只差 1 轮 24)⇒ IM-EM 上限 +9.72(超 Rose-20B 52.40 需 +25 段);不匹配几乎都在 SELECT(多连表致列挂表不同 28 / COUNT 写法 15 / 全列 vs * 3) |
| 原库对、测试库错(E 类) | 49 轮(首轮 9),只错一轮的对话 20 段(池有测试库也对的候选 10 / 无 10);成分:GROUP BY 名字 vs id 13、INTERSECT/EXCEPT vs IN 8、多连表、MIN vs ORDER BY LIMIT、并列名次 |
| 跨模型 | 各基座池 pass@8 82.7–84.6;8B+14B / gpt-oss pass@16 +2.6/+2.8,16 链简化数票 QM +0.75/+1.16、整段 +2.37/+0.95;8B+4B 无益(总参数 >20B 的组合不合 SLM 约束) |
| 生成墙 | 8B 池无正解 178 轮:327 个历史 dev 运行中答对过 78(8B 历史配置 68,其中 19 轮只被 1 个配置、14 轮只被 2 个配置答对 = 零散命中),从未答对 100(多处 41 / 只差投影 26 / 条件 14) |
train 140 个库在 `database-testsuite` 里都只有原库、没有测试库变体 ⇒ E 类在 train 上看不见(写法类改动 train→dev 反转的结构性原因之一)。
