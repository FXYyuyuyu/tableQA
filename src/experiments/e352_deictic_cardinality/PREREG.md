# e352：描述性数词指称的单一LIMIT修复（2026-11-08）

e351计划敏感不能当错票充分证据，双train已降，停止该版本。独立登记更窄的一族：当前问句明确these/those N对象，上一问明确求数量；本链上一预测是简单COUNT(*)或COUNT(主键)，原库数值恰为N；当前SQL投影普通列、无ORDER/GROUP/OFFSET，带LIMIT N。规范化别名后当前去LIMIT/投影与上一COUNT的FROM/WHERE/JOINS完全一致（保留内层子查询）；不凭单个共享条件改整条查询。

只去LIMIT一处。原库当前枚举恰N行，与COUNT相等；8个仅候选/历史SQL字面值的推理库中，无LIMIT枚举行数始终等于该历史COUNT，原SQL及官方预处理后均至少2个副本被LIMIT实际截断，才触发。明确任取/first/top/at most等请求拒绝。触发只见schema/数据库/当前历史问题和预测，不见gold。

此规则受e349遮蔽dev的museum病例启发，须披露dev依赖；不是纯train归纳，也不能用同一个病例验证泛化。先全体冻结双train普查，无触发不宣称收益。实际触发才评估单一repair，原选择为主、candidate预处理为已定消融；目标标签用冻结suite+CoSQL补全suite，超时unknown不判错。同一机制适用两集，未过双train门不全量dev，不扫槽位/门槛。
