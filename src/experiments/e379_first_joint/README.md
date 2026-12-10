# e379 首轮干预与双链联合替换

用户授权首轮优先并验证多链同时改动。已启动完整SParC train四臂，实时状态见workflow_status.json，预登记见PREREG.md。不是新部署，无完整成绩前不汇总准确率。

宿主P0结构化检索与P6 chainrw保持不同原有程式。p0_control/p0_first/p6_control/p6_first均拥有独立真实预测历史，只有first臂的首轮额外注入一个正向训练示例，追问不注入。P0选最相近来源，P6选另一个源库的下一相近来源；排除目标库。不把一条新首轮答案复制给多槽投票。示例增加了输入token，这轮不声称隔离内容质量与上下文长度效应。

29个来源来自SParC train首轮，已按问句、schema、gold逐条助手审阅；拒绝医院主键计数冒充员工数、first/last name错配、无明确依据的分组/投影、日期减法等条目。此为助手审阅，非独立人工金标；执行成功不是语义证明。资源及审阅理由见bank_first.jsonl/first_resource_review.json。它是待检验资源，不是已经用独立集筛出有效性的经验库。

固定七链预算：joint_control（本次两个宿主对照）、p0_only、p6_only、joint_first。submit_only只改首轮候选提交、后续仍用对照轨迹，是输出反事实对照，不冒充真实新历史生成。继承评测器的单臂add8及复制结果仅作诊断，不据其成绩改主位置。

完整报告：四单链及各入池方案QM/IM×EM/TS/EX；首轮/追问仅报QM和oracle；新覆盖、选中数量、覆盖损失。analysis/cascade_audit.py在完整结果后自动补原七链首轮全错/有解错选/原赢家正确的分层，以及各宿主首轮改对/改错后的后续损益。这是结果条件分层描述，不当作独立随机因果估计。

S主门要求joint_first TS/EX四项不低于原池、matched control和两单宿主方案，IMTS严格高于原池与matched control；首轮池TS、追问TS及oracle不退化。过门锁双槽与方法，再同配置跑完整C；失败停止，不搜槽。双train过门才安排完整dev，不自动部署。

已通过：原API/engine进程校准身份检查；真实生成路径首轮限定、跨库及宿主异构预检；实际评测代码块的七槽保留、其余五槽不变、单宿主对照及submit_only构造测试。服务每GPU8请求上限，标签单池8工人。所有代码资源冻结校验。

注意历史反例e263：同时改首轮三槽曾降低后续覆盖。因此本实验将“首轮提升是否传递到后续”和“联合是否优于单条”作为待检验问题，而不是前提。


最终复核：S train joint_first FAIL，C/dev未跑。次要p6_first_add8为75.1014/55.2381，首轮池不增、收益来自追问。首轮同SQL/不同自足问句的172段后续19赢12输。详见[完成复核](REVIEW_COMPLETE.md)。
