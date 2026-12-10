# e380 首轮状态与 39 段共错离线审读（2026-11-15）

这是诊断，不是新生成实验；不改 gold，不删评测样本，不作为生成提示输入。

`first39.json` 保留 e367 冻结普查中的全部 39 段及原七链；`first39_review.json` 逐项记录语言/参考差异。初步分类 {"reference_conflict_review": 10, "source_output_ambiguity": 19, "semantic_or_binding": 10}。类别不是互斥错误真相：计数/输出/来源可重叠，semantic_or_binding 中也可能有参考问题。reference_conflict_review 是资源禁入审查标志，未把所有条目认证为 gold 错。39 条均不在本轮变成经验教学资源，完整保留评测。

可研究的大类是实体与关系记录的粒度、关系资格范围、输出与分组键分离、schema 绑定及极值范围。参考明显冲突（如平均年龄→MIN、全部学生→男性、事件数→参与人数）不能作为教学目标；其他输出约定仍合法计 benchmark 分数，收益须归因。

`state_changes.json` 保留首轮相同提交 SQL、不同首响应、后续结果发生变化的个案，不限首轮都正确。不能直接当作 e379 的 172 段条件子集。原 e379 172 段统计另见其 first_state_audit.json。

状态审读：did153 仅末尾句号变化即可改变后续 JOIN/IN；did58 引号变化带来姓名列与拼接字符串变化；did28 增加 in total 后追问输出变更而损分；did85 重述后 scalar subquery 转 JOIN 后续改善。故 19 赢/12 输首先证明提示敏感，不证明某种自由改写更优。

后续 e381 用独立结构化状态生成+SQL 阶段、同预算自由改写对照、首轮相同但后续不同状态使用对照，检验实际首轮新增覆盖和池 IM。没有据 39 个 gold 编写逐题修复规则，没有启动 CoSQL/dev。
