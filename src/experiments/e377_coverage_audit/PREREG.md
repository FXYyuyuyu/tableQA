# e377：e376 新覆盖与候选组合核查（2026-11-14）

先从完整 e376 缓存提取 semantic_rw 的六个 train TS 新覆盖，重新运行原库及全部冻结 train 测试库。分别报告官方规范化前/后，gold 无效跳过、未知异常不可当作正确。此处是 train 自造 suite，不冒称官方 dev。
核查 raw SQL 语义与系统合法得分的区别，另设最小内存反例（不修改 benchmark）。检查六轮是否集中同一对话，以及新增正解能否被当前池选中。
对三候选 single_contrast / lex_control / semantic_rw 做预定缓存组合：原七链、分别 add8、全部 add3，以及同预算三复制各单候选的对照。不搜位置、不修改票权、不据组合成绩改写旧实验门槛。仅 S train 探索，不是部署或 CoSQL 验证。
