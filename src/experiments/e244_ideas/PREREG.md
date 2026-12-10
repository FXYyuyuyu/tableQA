# e244 历史中六行程式的冗余 / 噪声消融(用户第 1 点)—— 写于跑之前(2026-10-16)
现状:每个追问轮的提示 = 固定示例对话 + 本对话全部此前问句 + 每轮回复(Qwen3 模板自动删 think,剩六行程式 INTENT/OPERATION/COREF/LINK/PROJECTION/SQL)+ 本轮检索示例 + 问句。
已知:只给最近一轮 −0.16(e133,历史 −65%);压缩状态块 −3.66(e129);可见完整推理 −2.2(e136);只给 SQL + 执行结果预览 −10 轮(e224 H)。
观察到的噪声:模板套用(如 "PROJECTION: how many -> a single MAX column"、问句无指代却写 "COREF: these -> …")。
变体(e055fp,首轮 = e215,dev):is = 历史每轮只留 INTENT + SQL;s = 只留 SQL。对照 e215d(追问 63.89)。
