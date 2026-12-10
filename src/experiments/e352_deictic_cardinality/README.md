# e352：描述性数词LIMIT单一修复（2026-11-08）

已完成，原冻结双train池级增益0，IM门未过，未跑全量dev。受e349遮蔽dev的“these three members”启发，明确披露来源；不是独立train发现。

严格条件为上一问求数量、当前these/those N、同一FROM/WHERE/JOINS无GROUP的枚举、LIMIT N；原库上一COUNT和枚举行数均N，8个候选/本链历史字面值副本两口径均行数一致且至少2副本被LIMIT截断。只删除末尾LIMIT文本，其他SQL字节保留。

S无触发；C6候选（2轮）通过。**旧冻结标签6个本来均正确；CoSQL补全suite上6个原本均错，修复后6个均对。** 这是合法候选修复收益，旧suite没覆盖的反例已由补全suite/推理库检出；不把两种标签混写。

但旧选择器在这两轮本来已有正确赢家，因此原suite和补全suite下，单独repair的池QM/IM都0；signature消融也无额外池增益。候选修好不自动增加池覆盖或整段分数。来源/副本门见PREREG/rule，标签与完整对照见report.json；e355另行登记对分组实体及修复状态的身份契约，不静默扩展本版本。

工程记录：初次驱动把worker定义在私有exec命名空间，fork任务序列化时报PicklingError，在池级成绩产生前停止；改为模块全局命名空间后用相同规则/已缓存严格标签重跑通过。该无效运行不计为策略变体，未接受部分成绩。
