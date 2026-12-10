# e386 完成复核：小幅选择收益，尚未证明显式角色判定有效

SParC train420段1233轮完整自历史；四臂4932候选轮，unknown0。全部单链/池六指标见RESULTS_SPARC_TRAIN.md；无新CoSQL/dev成绩。

role_links单链QM EM/TS/EX56.6099/69.5864/76.7234，IM33.3333/47.1429/56.9048；加八66.5856/75.4258/80.0487，IM45.7143/55.9524/63.3333。相对e385 combined池QMTS+.0811/IMTS+.2381，仅净1轮/1段。相对no_hash亦净1轮/1段；两臂新增覆盖完全相同（381/2、398/4），全部未选中。因此是既有P6主干角色信息模块的小信号，不是新架构或更多新增覆盖已被证实。

逐轮复放role_links_vs_no_hash唯一池TS差异319/1：“Only show the names of source users.”。no_hash为SELECT name FROM useracct WHERE u_id IN (SELECT source_u_id FROM trust)，role_links为SELECT DISTINCT useracct.name FROM useracct JOIN trust ON useracct.u_id=trust.source_u_id。两边均选source方向，差别是半连接与JOIN、官方DISTINCT预处理后的重复行口径，不能把这条收益归因首次分清source/target。合法TS收益照计，见role_gain_audit.json。

删除无语义hash后，单链TSQM不变而IM有变化，原309新增消失，替换成381/398；仅说明文字wrapper也能产生别处3条新增，但池IM低于完整状态。这些单次训练消融不能证明全为噪声，也不能证明内容核验已形成稳定因果机制。需要更明确且有字段约束的角色判定，并分离目标粒度/旧约束继承。

下一步e387登记role_replay/role_only/role_contract三个完整历史臂。只有实际多角色结构触发时，no-think闭集判定器先判关系是否需要，再从schema关系编号选择、提供用户原文引用；主臂额外给出真实表的entity/relationship grain及现存WHERE/HAVING的keep/drop/reconsider。无自由条件/SQL/理由字段；引用仅做文本存在检查，非语义认证。首轮固定，后续真实生成，固定add8、保留单链/池六指标及覆盖误伤，不自动迁移。
