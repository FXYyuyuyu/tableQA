# e387 闭集角色判断与继承契约

## 2026-11-16 e386完成复核/e387闭集角色判定启动

用户要求在P6主干精确改造“从schema关系选项判定当前问句角色”，不称新架构，不泛加自由规划。e386 role_links完整S train：单链QM EM/TS/EX56.6099/69.5864/76.7234，IM33.3333/47.1429/56.9048；加八66.5856/75.4258/80.0487，IM45.7143/55.9524/63.3333。比no_hash池净1轮/1段，两臂新覆盖均381/2和398/4，全部未选中。唯一池TS新增319/1两个SQL均source方向，实际变化是IN→JOIN及DISTINCT预处理后的重复行口径，不能称已证实角色判定机制；合法得分保留。复核见e386/REVIEW_COMPLETE.md、role_gain_audit.json。

e387在tmux e387_role_decision启动S train420段1233轮三臂role_replay（e386严格重放）、role_only、role_contract（主臂）。仅多完整FK角色结构触发时，追加no-think1600闭集判定，原P6 think4000、词面k4、首轮正向示例固定。首轮完全相同，后续各自真实预测历史。判定器读截至当前的原始问句/schema/实际旧SQL；额外原始历史与调用成本属于方案组成，不宣称等输入/调用预算。

先判断relation_use=not_needed/uncertain/choose，前两者roles为空回退原role_links；choose只允许真实关系ID及用户逐字引用。主臂额外传真实表编号目标粒度entity_rows/relationship_rows、现存WHERE/HAVING完整子句的keep/drop/reconsider；无自由条件、SQL、值或解释字段。未知ID/伪引用/格式错误退回原提示，原始规划保存，不丢样本。引用命中不证明解释正确，模型选择真实表也可能误判目标粒度；实际SQL中角色等式是否出现仅作必要结构观测，非语义过滤，IN/EXISTS不因此误删。

冻结前smoke暴露模型能引用真实“学分”问句却选无关先修关系，归档smoke_before_need_gate.json；加入显式关系必要性判断后，该真实接口样例弃权，source用户样例能输出合法闭集选择，仍不将单例或形式接受称语义保证。10项边界测试通过，3段真实两轮路径通过；全1233对照0新调用精确重放；原七链/e386 role_links六指标复现；原vLLM校准PID保持，代码资源hash冻结。

固定add8、复制P6对照，不搜槽加权，不要求首轮新覆盖。报告完整单链/池六项、覆盖/实际选中/误伤、角色判定触发/接受/弃权/引用错误/落实观测、调用成本。池门失败但真覆盖仍保留研究价值。尚无新完整结果，无自动CoSQL/dev/部署。进度src/experiments/e387_role_decision/workflow_status.json，登记PREREG.md。

完整完成后自动输出RESULTS_SPARC_TRAIN.md和report_sparc.json。前者完整六项，后者还含role_decision_diagnostics。生成中的部分数据不汇总整体准确率。
