# e386 状态内容消融与关系角色生成

## 2026-11-16 e385归因完成，e386内容消融/角色候选启动

S train420段1233轮e385完整。combined单链QM EM/TS/EX56.7721/69.3431/75.8313，IM33.0952/45.7143/55.4762；加八66.5045/75.3447/79.8865，IM45.7143/55.7143/63.3333。相对修复七链TS+.6488/+1.4286（轮12/4、段7/1），相对control+.3244/+.4762，相对example+.0811/+.2381（轮5/4、段4/3），相对复制P6 IM+.2381。边际净1段；对话bootstrap vs example IM95%[-.9524,+1.4286]（探索非独立跨库证明）。单链比control净少10轮/10段。主门只因新覆盖未选而FAIL，保留候选研究价值，不自动迁移。

新覆盖control1/example1/state5/combined2，均0选中。combined两条309/1,3同一段关系角色修正：投票者StuID→被投秘书Secretary_Vote，原库簇确为1:5、1:6输错误多数。第一分叉前四臂历史完全相同，但附加状态仅Student.Sex='F'、无目标FK证据，不能归因FK核验；且有无语义sql_sha256字段。309/3是前修正的继承，不是独立第二发现。内存合法投票反例JOIN COUNT1→2而女学生实体数仍1；官方TS收益保留，不能说实体粒度全解决。309/2问名字gold为COUNT，四臂均失败，两条新增即使选中也不能单独使此段全对。

combined vs example的5赢最终提交全部来自旧七链，4条新增候选自身错→对支援已有正确解，另1条新增候选仍错却改变投票；4输中3条新候选对→错，1条同错代表改变。完整证据e385/attribution.json、REVIEW_COMPLETE.md。不是所有提升纯噪声，也未证实具体状态信息造成稳定提升。

e386已在tmux e386_state_causality启动S全量四臂：combined_replay严格重放、no_hash仅去展示哈希、wrapper保留说明删除事实、role_links在no_hash上显式列同表对的不同完整FK约束。首轮完全同例同响应，追问独立真实生成；原P6/预算/固定add8/复制P6保持，不加权不搜槽。多角色不存在时role_links与no_hash提示完全相同。按完整FK约束合并复合列、去重声明后，旧813追问67轮/12库触发；初扫89轮/16库是逐列过计数已归档，不隐瞒。内容消融与提升探索均全体420段，既看覆盖也看误伤；训练启发披露，不保证dev/SOTA。首轮不设新覆盖门。

1233轮原combined提示/响应/提交SQL精确重放0新调用，6项变体/复合FK测试通过；真实无触发/有触发两轮接口测试通过；原七链及e385 combined六指标复现；服务原校准PID未变。代码资源hash冻结；单标签池<=8，完整数据前不出全量成绩。无新完整结果，不自动CoSQL/dev。进度src/experiments/e386_state_causality/workflow_status.json，登记PREREG.md。

完整生成/评测后自动生成RESULTS_SPARC_TRAIN.md与report_sparc.json；不能仅因确定性重放可复现就说排除了提示扰动。

已完整完成，小幅池收益归因见REVIEW_COMPLETE.md；新完整实验转至e387_role_decision。旧运行描述保留为历史。
