# Project Summary — Multi-Turn Table QA / Text-to-SQL on SParC

## 2026-11-16 e386完成复核/e387闭集角色判定启动

用户要求在P6主干精确改造“从schema关系选项判定当前问句角色”，不称新架构，不泛加自由规划。e386 role_links完整S train：单链QM EM/TS/EX56.6099/69.5864/76.7234，IM33.3333/47.1429/56.9048；加八66.5856/75.4258/80.0487，IM45.7143/55.9524/63.3333。比no_hash池净1轮/1段，两臂新覆盖均381/2和398/4，全部未选中。唯一池TS新增319/1两个SQL均source方向，实际变化是IN→JOIN及DISTINCT预处理后的重复行口径，不能称已证实角色判定机制；合法得分保留。复核见e386/REVIEW_COMPLETE.md、role_gain_audit.json。

e387在tmux e387_role_decision启动S train420段1233轮三臂role_replay（e386严格重放）、role_only、role_contract（主臂）。仅多完整FK角色结构触发时，追加no-think1600闭集判定，原P6 think4000、词面k4、首轮正向示例固定。首轮完全相同，后续各自真实预测历史。判定器读截至当前的原始问句/schema/实际旧SQL；额外原始历史与调用成本属于方案组成，不宣称等输入/调用预算。

先判断relation_use=not_needed/uncertain/choose，前两者roles为空回退原role_links；choose只允许真实关系ID及用户逐字引用。主臂额外传真实表编号目标粒度entity_rows/relationship_rows、现存WHERE/HAVING完整子句的keep/drop/reconsider；无自由条件、SQL、值或解释字段。未知ID/伪引用/格式错误退回原提示，原始规划保存，不丢样本。引用命中不证明解释正确，模型选择真实表也可能误判目标粒度；实际SQL中角色等式是否出现仅作必要结构观测，非语义过滤，IN/EXISTS不因此误删。

冻结前smoke暴露模型能引用真实“学分”问句却选无关先修关系，归档smoke_before_need_gate.json；加入显式关系必要性判断后，该真实接口样例弃权，source用户样例能输出合法闭集选择，仍不将单例或形式接受称语义保证。10项边界测试通过，3段真实两轮路径通过；全1233对照0新调用精确重放；原七链/e386 role_links六指标复现；原vLLM校准PID保持，代码资源hash冻结。

固定add8、复制P6对照，不搜槽加权，不要求首轮新覆盖。报告完整单链/池六项、覆盖/实际选中/误伤、角色判定触发/接受/弃权/引用错误/落实观测、调用成本。池门失败但真覆盖仍保留研究价值。尚无新完整结果，无自动CoSQL/dev/部署。进度src/experiments/e387_role_decision/workflow_status.json，登记PREREG.md。


## 2026-11-16 e385归因完成，e386内容消融/角色候选启动

S train420段1233轮e385完整。combined单链QM EM/TS/EX56.7721/69.3431/75.8313，IM33.0952/45.7143/55.4762；加八66.5045/75.3447/79.8865，IM45.7143/55.7143/63.3333。相对修复七链TS+.6488/+1.4286（轮12/4、段7/1），相对control+.3244/+.4762，相对example+.0811/+.2381（轮5/4、段4/3），相对复制P6 IM+.2381。边际净1段；对话bootstrap vs example IM95%[-.9524,+1.4286]（探索非独立跨库证明）。单链比control净少10轮/10段。主门只因新覆盖未选而FAIL，保留候选研究价值，不自动迁移。

新覆盖control1/example1/state5/combined2，均0选中。combined两条309/1,3同一段关系角色修正：投票者StuID→被投秘书Secretary_Vote，原库簇确为1:5、1:6输错误多数。第一分叉前四臂历史完全相同，但附加状态仅Student.Sex='F'、无目标FK证据，不能归因FK核验；且有无语义sql_sha256字段。309/3是前修正的继承，不是独立第二发现。内存合法投票反例JOIN COUNT1→2而女学生实体数仍1；官方TS收益保留，不能说实体粒度全解决。309/2问名字gold为COUNT，四臂均失败，两条新增即使选中也不能单独使此段全对。

combined vs example的5赢最终提交全部来自旧七链，4条新增候选自身错→对支援已有正确解，另1条新增候选仍错却改变投票；4输中3条新候选对→错，1条同错代表改变。完整证据e385/attribution.json、REVIEW_COMPLETE.md。不是所有提升纯噪声，也未证实具体状态信息造成稳定提升。

e386已在tmux e386_state_causality启动S全量四臂：combined_replay严格重放、no_hash仅去展示哈希、wrapper保留说明删除事实、role_links在no_hash上显式列同表对的不同完整FK约束。首轮完全同例同响应，追问独立真实生成；原P6/预算/固定add8/复制P6保持，不加权不搜槽。多角色不存在时role_links与no_hash提示完全相同。按完整FK约束合并复合列、去重声明后，旧813追问67轮/12库触发；初扫89轮/16库是逐列过计数已归档，不隐瞒。内容消融与提升探索均全体420段，既看覆盖也看误伤；训练启发披露，不保证dev/SOTA。首轮不设新覆盖门。

1233轮原combined提示/响应/提交SQL精确重放0新调用，6项变体/复合FK测试通过；真实无触发/有触发两轮接口测试通过；原七链及e385 combined六指标复现；服务原校准PID未变。代码资源hash冻结；单标签池<=8，完整数据前不出全量成绩。无新完整结果，不自动CoSQL/dev。进度src/experiments/e386_state_causality/workflow_status.json，登记PREREG.md。


## 2026-11-16 e385：正向首轮示例×可核验状态，完整历史实验启动

用户要求继续追踪e381有价值的孤立新解，验证正向示例与结构状态结合能否改善后续P6。e384首轮覆盖0不外推为历史状态无效；“其他链改进后一定选中新解”仍须实测，不能预设。原e381 5新增仍全在e383修复池之外：inn_1 40/1、loan_1 281/1,2,3、party_people286/1；其中3条同段，不能当5种独立突破，原静态旧历史标签与真实重生成分开。登记e381_five_registry.json，gold/标签不进生成提示。

e385已登记并在tmux e385_grounded_state启动S train420段1233轮四臂control/example/state/combined。2×2因素：首轮沿用e379已审29来源正向示例及固定跨库检索映射；追问增加实际提交SQL的确定性结构快照、唯一表列绑定、声明FK匹配、目标列值存在/是否原文出现证据。control/state和example/combined分别共享相同首轮响应/SQL；追问各自完整预测历史。逐轮重建状态，与e381规划状态脱离最终SQL不同；与e378只加文字提示不同。不硬过滤、无额外自修复调用，DB值存在与FK匹配不证明语义正确，明确未知/歧义弃权，当前问题可替换旧条件。额外输入token成本须报告，不能当等输入预算消融。

840首轮请求/响应精确重放通过，只有两臂Lewis值修复提交变化；2466历史SQL快照检查通过，4项作用域/FK/值证据测试通过，真实两轮四臂状态读回通过（2实际调用+6共享）。修复七链train六指标完整复现。服务仍原校准PID；代码/资源冻结hash。主臂combined固定add8，对比其余3臂和复制P6，不搜槽/软加权。完整单链/池六项、首轮/追问、e381五条再现、实际选中新解、同错与误伤均报告；即使池门失败，只要有真实新覆盖仍保留研究价值。主门不再要求首轮新覆盖；不自动CoSQL/dev。尚无新完整指标。状态src/experiments/e385_grounded_state/workflow_status.json；登记PREREG.md。


## 2026-11-16 e384完成：首轮新覆盖仍0，停止当前提示变体扩张

S train420首轮1260候选完整、unknown0。单链QM-EM/TS/EX：P6 72.3810/80.9524/84.2857，rewrite72.3810/79.5238/82.3810，scope70.2381/79.2857/82.6190。池原7为78.8095/85.0000/86.9048，rewrite加八持平；scope加八78.5714/84.5238/86.4286（TS1赢3输）。P6控制/复制均78.5714/84.7619/86.6667。首轮无IM。修复后38共错两新臂TS新增0；原库EX通过5条均P6已有且TS不通过。Lewis为基线修复收益，不是新生成。两新臂对P6 TS分别13赢19输、7赢14输。没有新合格候选，不运行完整历史/C/dev。

此前bound_first +0.7143 IMTS明确拆分：首轮0赢1输，追问10赢3输，整段5赢2输；5新覆盖均未选中，实际收益在原池已有正确候选处。该静态旧历史结果低于P6/复制对照，不证明首轮新解或状态质量。e384实例：did281语义资格写对但SQL仍旧COUNT DISTINCT；did182规划编造ID/年份；did404改写把精确类别变contains。38条审读原分类19来源/输出歧义、10参考冲突待审、9语义/绑定，不都视为可可靠教gold的语义错。建议下一机制必须加入可核验schema/值绑定或结构约束；自由状态、更多字段、同次双解释均有失败先例，不换名复测。完整报告src/experiments/e384_first_scope/REVIEW_COMPLETE.md。


## 2026-11-16 e383完成基线审计与重评，e384首轮筛查已启动

28个冻结基线运行、38507条候选轮次逐项对齐：缺失/重复/身份错位/终端query标签均0。e381的漏段和封装置空未污染冻结七链，但跨列value_snap确实把正确Lewis改成lewis。统一接口已修：严格主体验证前识别已知封装、全运行完整性闸门、取值仅使用可证明目标列的唯一大小写匹配；14项测试通过。31条提交受影响（S train14/C train1/S dev0/C dev16），旧来源9条全部还原验证；完整正确候选与误伤同时复评。保留旧轨迹，新结果是原模型历史上的静态输出修复+完整重选，未冒称重生成。

修复后七链train（e358契约选择代理）六项QM EM/TS/EX；IM EM/TS/EX：S 65.8556/74.6959/79.1565；44.2857/54.2857/61.4286，相对旧池TS/EX各2轮赢0输、1段赢0输；C 58.5034/70.8941/77.5024；31.3333/45.5000/54.6667，持平。单槽完整六项见e383/README.md与train_report.json。

双dev正式core/e286/final及e358均精确复现，修复前后六项全部持平：S 69.6592/74.5636/78.8030；49.5261/54.7393/60.4265，C 63.2572/70.6058/77.3585；33.1058/40.2730/50.8532。没有超越e358。dev/report.json中的strict_improvement针对旧e336基线，是原有契约收益，不能记成新修复收益。正式基线仍e358。

按用户先基线后生成的顺序，e384_first_scope已在tmux e384_first_scope启动S train全420首轮三臂：p6_control精确重放、rewrite自由改写、scope精简对象/关系资格/限制。两新臂同no-think1600规划+原P6 think4000 SQL生成器；不预定输出列、不加示例、不改检索，固定add8和复制P6对照。原39段共错中Lewis因修复退出，主新增覆盖分母38；两集合均记录。420条控制请求/响应重放通过，唯一提交变化Lewis；真实两新臂接口测试通过；原vLLM校准PID未变。代码/配置/输入hash已冻结。

尚无e384完整指标，不计算首轮IM，不自动C/dev。全420完成自动单池<=8 TS/EX/EM评测并报告单候选和实际池QM、覆盖、旧正确损失、选中新解。至少有真实新增覆盖并经语义核对后，才继续完整自历史与是否携带状态的匹配消融。状态入口src/experiments/e384_first_scope/workflow_status.json；生成/标签失败禁止不完整评分。完整基线审计src/experiments/e383_baseline_interface/README.md，首轮登记e384/PREREG.md。


## 2026-11-15 e381/e382完成审核：未找到有效新链，揭示两类接口损伤

原e381因缺evidence漏39段；r2保留未知来源补齐420段/1233轮，0未知。又发现SQL末尾</query>使rewrite2/bound_first/bound_state的520/194/408轮提交为空。e382严格解封装并配平原value_snap，静态旧历史诊断：单链TSQM/IM分别60.2595/33.8095、67.2344/43.5714、57.8264/30.9524；加八74.5337/54.2857、75.0203/54.7619、74.4526/53.8095。P6对照加八74.8581/55.0000，复制P6 74.9392/55.2381。39段首轮共错三新臂均0覆盖；全轮3/5/3新覆盖均0选中。结构状态首轮314/420，对P6 339赢15输40。静态追问/IM不是修复后真实重生成，不可冒称能力结果。

唯一未配平首轮新增Lewis实际是原P6已生成正确SQL，后被跨列全库value_snap改成lewis；非生成新解。主臂日期字符串相减的新增也不是语义突破。当前分支不扩大、不迁移C/dev，不搜槽；先统一接口与表列绑定取值修复普查，再做首轮420全量的轻量状态/强生成器对照，须真正新增覆盖后才完整历史入池。完整六指标、版本、机制证据、下一步见src/experiments/e381_bound_query_state/REVIEW_COMPLETE.md；配平静态结果e382/matched_runner/report_sparc.json。正式e358不变。

## 2026-11-15 e381审核：原运行不完整，r2恢复中（无完整新成绩）

原版381/420段、1120/1233轮；39段outputs格式失败，并非GPU卡死。缺失39段与原池首轮共错39段交集0。did3复现漏evidence；r1具体反馈重试仍遗漏已停。r2将缺引用机械标记为空/未知，向SQL阶段警告，不伪造来源；其他结构继续严格校验。原381段2621状态无空/缺引用、无格式重试，新旧处理不变，按hash精确复用；r1新增轨迹归档不混入r2。仅补39段，完整420段才给六指标；不能依据部分数据判断状态方向成败。状态见e381/workflow_status.json，协议修订见analysis/recovery_v2/PREREG.md。S train only，禁止自动CoSQL/dev。另：bound_first对bound_state后续同时改变生成器和检索，不足独立归因持久状态；下一轮应同生成器做携带状态消融。

## 2026-11-15 e380/e381：暂停迁移，首轮结构化状态候选

用户否决现在确认迁移，继续首轮状态方向，目标是补齐原七链全错的39段并产生真正有增量的候选。e380逐项审读39段：10条reference_conflict_review、19条source_output_ambiguity、10条semantic_or_binding；是初步语言/参考审读而非全部schema/data认证，类别可能重叠，评测全集不删，均未作为新教学资源。e379首SQL相同、状态不同的19赢/12输含介词/引号/句号微变，只证明措辞敏感，不足证明状态质量改善。

e381主臂bound_state每轮独立生成带语言证据/schema绑定的JSON状态，再生成SQL，持久化population/relations/filters/outputs/grouping/ordering；无原池提案、无目标gold、无新资源示例。对照p6_control精确重放、同预算rewrite2、首轮同输出后续原P6的bound_first。规划no-think2200+SQL think4000，16段并发，单池8标签工人。完整1233轮控制提示/响应/提交SQL重放通过；真实runner持久化/对照隔离通过；合成两轮真实接口4调用通过；全量原七链/P6add8六指标复现通过。服务未重启，沿原校准PID。

已在tmux e381_state启动SParC train420段/1233轮四臂及异步标签；全量完成前不报准确率。固定add8；验收要求主臂TS/EX QM/IM不退、池IM超过基线/对照/复制P6，至少1首轮新增覆盖且至少1全错轮新解被实际选中。不设单链70门。S gate无论成败均不自动启动CoSQL/dev，当前正式部署不变。状态：src/experiments/e381_bound_query_state/workflow_status.json；登记PREREG.md；e380诊断first39_review.json。最终要报告单链/池全部六指标、首轮/追问、39段逐条标签、实际新解选中和IM损益；训练合成TS不冒充官方dev。

## 2026-11-15 e379完成：双槽失败，P6第八链与首轮状态有次要线索

S train joint_first73.8037/53.0952，低于joint_control74.2092/53.5714和原池74.5337/54.0476；首轮净+1、追问净−6，后续oracle净−6。C/dev未运行。P6新候选add8为75.1014/55.2381，相对P6对照+.2433/+.2381，首轮1/1、追问6/3；段4/3。IMTS仅持平复制P6，EXIM多1段。此为诊断臂后验信号，不改写主门失败。首轮两边都正确且SQL精确相同、仅自足问句不同的172段，后续19/12；两字段都相同120段后续0差异。建议新登记P6add8跨集确认，以及保护首轮SQL的语言状态消融，未启动新实验。完整证据e379/REVIEW_COMPLETE.md及analysis/*。

## e379 首轮优先、双宿主联合替换已启动

用户要求首轮优先与多链改动验证。固定P0结构化/P6 chainrw两个不同宿主，control/first四条完整轨迹，仅首轮追加一个助手审阅的训练正向示例（共29来源），P0/P6不同源库、均排除目标库；不复制同一答案多票、不改追问提示，各自真实预测历史。固定七链：双control、只改P0、只改P6、双first；另有首轮提交变化但历史保持对照的submit_only，严格区分定义。已通过生成路径预检及实际七槽评测构造测试。S完整420段过门后锁定同配置C600段，单池8工人；无完整结果前不报准确率。当前无新部署。实时src/experiments/e379_first_joint/workflow_status.json；细节README/PREREG。历史e263多槽首轮改动损害追问覆盖，必须实测首轮收益向IM传递，不能假设必然增加。

## e378 完成复核：三个新臂未过门

S train全量0未知。history/scope/combined单链QMTS68.0454/68.3698/68.5320，低于lex69.9919；add8 IMTS55.0000/54.7619/55.0000，对照lex55.0000、复制P6 55.2381。combined相对lex仅净1轮、段1赢1输。新增覆盖4/0/3全部未选中；两例在获胜原库执行簇内代表挑错，另有1票输6–7票情况。CoSQL/dev未运行、部署未变。复核见src/experiments/e378_scope_compiler/REVIEW_COMPLETE.md及posthoc_selection.json；下一优先建议为跨数据库验证示例实际生成效用、首轮资源对照与覆盖兑现分解，尚未开跑新实验。

## 2026-11-14：e377覆盖复核完成，e378范围编译四臂运行

S train semantic_rw六覆盖全部规范化后40/40通过，无未知；分属4段，loan_1占3轮。原SQL对原gold：loan投影30/40、37/40；movie32/40；loan平均值40/40但内存反例750 vs700，显示现有测试库覆盖有限。hr候选和gold均用DATE字符串直接相减，实际年份差不是天数（5 vs2018），对应资源357从新实验库隔离；合法benchmark分保留。六个新增正解在单独add8及三候选add3均0/6被选中，semantic IM+.2381不是新覆盖兑现。

e377固定三候选组合单/池六指标见RESULTS_TRAIN.md/COMBINATIONS.md。三链一起入池QMTS74.7770/IMTS54.2857，新覆盖7，低于lex单加74.8581/55.0000。不将三候选增益相加，不自动部署。e375三来源已在bank且两种检索均0命中，拒绝重复追加充数。

e378固定lex、k4、4000token、5911资源，四臂旧提示/仅原问句历史/仅范围编译/两者；1233轮旧对照提示与SQL精确重放验证通过，双服务沿用同PID校准。完整S过门后锁C，主位置add8，与旧e376 replace3门独立。运行状态src/experiments/e378_scope_compiler/workflow_status.json；结果不完整不汇总准确率。

## 2026-11-13：e376 生成端审查与实际 chainrw+bge 对照

已复核 e373：S hidden 新覆盖3但入池IM-TS53.3333低于七链54.0476；CoSQL未跑，原门FAIL。新复核现役train：S/C七链全错175/410，失败对话193/328，首错首轮64/146，其中池无解39/95。P3留一S轮7/7净零，C10/15 QM-TS−.243pp，IM持平。旧e007不在池；不能依据89.1%旧同错率合并现役槽。

代码发现 chainrw_rwdemos 忽略 transition_embed，独立词面检索且首轮不注入。登记 e376 lex_control/semantic_rw 同库同程式 k4/4000token，主替P3，add8诊断；S完整train门后锁C。清理继承bank_v2 5995→5912，隔离已知当前/前轮资源以及有主键计数语义疑点的hospital_1共83条，不改gold/benchmark，未宣称剩余全量语义认证。拒绝“出现name便按name聚合”通则；KEEP/DROP和反推难例已有历史实验，不能包装为新方向。

服务8017/8018原来均未运行，已恢复；先旧引擎校准和实际路径预检，后才生成。当前状态/完整后自动结果：src/experiments/e376_chainrw_retrieval/workflow_status.json、RESULTS_*_TRAIN.md；审查见README.md/AUDIT.md。当前没有新部署成绩。

> **e373自动验收结局**：e373 complete_sparc_gate_failed；S选定臂=None。完整单候选与实际入池六项见src/experiments/e373_grounded_constraints/RESULTS_*_TRAIN.md，实时结局见workflow_status.json；不自动部署，e370原门FAIL保留。

> **2026-11-11最新研究**：e372完整复现e370 add8并审计324/432命中；S single相对plain段3胜1负，C0胜0负，原池新增覆盖0/2均无额外资源贡献。756盲相关性意见含2未知，模型适用137不是可靠监督。e373正向证据约束教学+减少七提案锚定已启动S完整探索；先S门、锁版本后C，最终同方法双集，不改e370原FAIL。18来源保持不扩，旧控制420段1233轮逐字重放无新调用；新5+原23项测试通过。e375另核3个定向扩库来源备用，不混入当前实验。尚无e373新候选/入池最终分数，无新dev/SOTA结论；查 `src/experiments/e373_grounded_constraints/workflow_status.json`。

> **e370完整train自动验收（2026-11-10方案）**：固定门 {"add8": {"pass_gate": false, "datasets": {"sparc": false, "cosql": false}}, "replace3": {"pass_gate": false, "datasets": {"sparc": false, "cosql": false}}}；条件dev位置 None。完整单候选/实际入池六项见 `src/experiments/e370_clause_contrast/RESULTS_TRAIN.md`；当前条件dev结局以 `train_workflow_status.json` 为准。没有自动部署，train不冒充dev或SOTA。

> **2026-11-10 最新工作 e367–e370**：准确率与差异共同诊断，**不设单链准确率准入门**。共错+gold离线反思已实测：e367 56例原因不可靠，e368 40例pilot仅1个可继续审阅；扩展389来源实际完成94后停，先核18来源再反思仍只有9个双臂SUPPORTED上界，未达原12例资源门，均未发布生成原因库、没有候选成绩。现启动 [e370四臂SQL对照](../src/experiments/e370_clause_contrast/PREREG.md)：无新资源/仅正例/单代表对照/全池对照，18个助手已核来源、13库6族，不用未经核实的原因文本；保留2611条原清洗经验。完整双train、同配置、自身预测历史，原七链不动，主追加8链/次固定换P3，以实际入池TS/EX及IM验收。3291轮q/db/gold与原train身份逐项一致，目标gold不入推理。运行与结果分别查 [状态](../src/experiments/e370_clause_contrast/train_workflow_status.json) / report.json（尚未完成，无新候选最终指标）；过固定双train门才自动e371全dev。统一dev优先点仍e358，无新SOTA结论。

> **最新完成检查点（2026-11-09 23:57）**：e364双train完整完成并统一补齐EM/TS/EX六项，8546个TS/EX准备标签与9791个EM任务unknown0。S缺段根因为6000token推理301.77秒撞非流式read300秒，原参数流式接收及原回退已解决。semantic主九链ΔQM/IM-TS：S−1.0543/−2.8571（段2/14），C+.0486/+.6667（11/7）；次八链两集IM均降。两预定位置FAIL，未进dev、七链统一优先点仍e358。单候选/入池六项、同预算/复制对照和分析见src/experiments/e364_semantic_beam/REVIEW_2026-11-09.md。


> **23:20恢复检查点**：e364 CoSQL已600/600段，SParC419/420段，剩1段因请求超时失败，已原配置补跑。另1个标签超时已定位并用原列完整结果相等证明恢复，unknown0；完整评测与发布器已恢复。当前无report、无完整单候选/入池成绩、未进dev。状态以e364/workflow_status.json为准。


> **最新检查点（2026-11-09，e363–e365）**：按用户最新优先级，TS/EX及IM为主，EM辅助；停止软权重和零散句式修复，主攻新增生成分支。parser已改为完整SQLite校验、非法返回空、保留LEFT JOIN/table.*，可选实际inner-FK等式消歧；14测试+smoke通过。e363原七链全23037槽静态train：纯filter S TS2胜0负/IM0，C5胜0负/IM+.1667；FK恢复7/44个可执行候选，其中TS正确1/20，但整池与strict同分、主门FAIL。e365完整dev相对e358两集TS持平、C IM-EX−.3413，未替换统一池。e364双解释状态生成及同预算双提案控制已启动完整双train，两集配置一致；四轨单候选、固定入池、复制对照与覆盖将自动完整报告，状态以e364/workflow_status.json为准，未完成前不报性能。固定门过后自动同位置全dev；冻结七链池/选择未改，新生成parser默认已改strict。

> **⚠️ 本文件第 1 节以下是 2026-07 的架构快照,描述的是已被取代的"势函数选择"管线,仅作历史保留。**
> **当前系统的权威记录:**
> - 部署系统完整刻画:`../src/experiments/deployment_stack/README.md`
> - 阶段性成果与计划:`STATUS_AND_PLAN.md`
> - 死方向/活信号/筛选判据:`RESEARCH_LEDGER.md`
> - 逐次实验叙事:`EXPERIMENT_LOG.md`

---

## 0. 历史系统快照(2026-09-01,配置 F)

约束:**单一 Qwen3-8B** · **免训练** · **因果口径**(历史 = 模型自身预测,非标注历史)。

```
每一轮 t:
  ① 上下文组织   历史问句 / 历史 SQL / 历史执行结果 + 数据库模式与示例取值
  ② 多视角候选生成(8 个,同一基座 × 互补推理配置)
        类比检索型 ×5  think + 轮间转移示例检索(k=2/4/6/8,词面 + bge 向量)
        直接生成型 ×2  no-think + 结构化提示 / 多重性约定规则
        级联免疫型 ×1  think + 仅历史问句(不使用历史 SQL)
      └ 旁路:问句含否定线索时,仅主候选槽改用否定示例提示词(两遍在线一致链)
  ③ 确定性约束修复(逐候选)   R1 连接路径 · R2 取值域
  ④ 在真实数据库执行 → 结果签名聚类
        非空 → (排序后行集, 列数);空 → ((), 结果列名元组)
  ⑤ 簇级证伪剪枝   5 条 train 挖掘的跨库语义规则,整簇全命中才剪
  ⑥ 选最大簇 → 若胜出簇结果为空,按 (JOIN 顺序 ∧ WHERE 结构) 细分再选
  ⑦ 簇内代表   结果列名多数票 → 形式规则打破平局 → 候选优先序
  ⑧ 提交的 SQL 写回预测历史(下一轮的输入)
```

| QM-EM | QM-TS | QM-EX | IM-EM | IM-TS | IM-EX |
|---|---|---|---|---|---|
| 64.01 | **72.07** | 76.39 | 40.50 | 49.30 | 55.20 |

理想选择上界 81.55;对标 Rose-SQL@Qwen3-8B(training-free)72.73 → 差 −0.66pp。
全流程确定性、无需标注、**gold-free 可部署**。

---

# (以下为 2026-07 历史快照)

Status snapshot (2026-07). This is an honest record: most novel mechanisms were tested and did NOT
work; the working gains are modest and come from a known baseline (self-consistency) plus one
projection-convention potential. Read the "Designed vs Effective" section carefully.

---

## 1. Evolution
Started as error-diagnosis + auto-correction (5 verifiers) on CoE-SQL multi-turn text-to-SQL (SParC).
Driven by experiments, it evolved: verifiers → LLM self-verification → deterministic checks →
**candidate generation + potential-based selection** (current form), with a corrected evaluation
substrate (real test-suite) and a teacher-forcing-free predicted-history pipeline.

## 2. Current pipeline (end-to-end, real test-suite)
```
per turn: PromptMaker prompt (CoE edit-chain + schema-enrich)
   -> llm.sample K candidates (multi-model, temp>0, parallel)
   -> executor.run + state.extract  (execution grounding)
   -> potentials/ranking/energy score -> select one
   -> carry the SELECTED sql as history (predicted history; NO teacher-forcing)
   -> official test-suite QM/IM EX/EM
```

## 3. Modules (reused vs new)
| Role | Files | Origin |
|---|---|---|
| Evaluator (test-suite EX/EM) | `eval/` | reused CoE-SQL (frozen) |
| Generation (CoE prompt/edit-chain/few-shot) | `util/prompt.py` | reused |
| Data + eval config | `util/example.py`, `data/` (+ real test-suite) | reused |
| Baseline decode / edit rules | `main.py`, `edit.py`, `asdl/` | reused |
| LLM sampling (temp>0, parallel, multi-provider) | `t2sql/llm.py` | NEW |
| L1 State (execute; parse tables/predicates/sel_cols/agg/group) | `t2sql/{executor,state,schema}.py` | NEW |
| L2 Transition (move classify + invariants) | `t2sql/transition.py` | NEW |
| Potentials (consensus/validity/grounding/cross-turn) | `t2sql/{evidence,potentials}.py` | NEW |
| L3 Trajectory (self-consistency/cross-model/Viterbi+backtrack) | `t2sql/{ranking,energy}.py` | NEW |
| DB content (value index / schema-enrich / value-snap) | `t2sql/dbcontent.py` | NEW |
| Orchestration + diagnostics | `scripts/{run_pipeline,ablate_rerank,gen_candidates,future_aware_regen,validate_potentials2}.py` | NEW |

## 4. Potentials (with true-TS discrimination)
| Family | Potential | State fields | Effect (true TS) |
|---|---|---|---|
| Consensus | self-consistency (denotation cluster) | execution | **+1.3pp (works)** |
| | cross-model agreement | source | inconclusive (qwen ran out of quota) |
| | component (from/pred/agg/proj) | tables/predicates/... | redundant (+0.3) |
| Grounding | **phi_proj** (SELECT* / "X of each"->minimal projection) | sel_cols/has_star | **+1.4pp (main win)** |
| | phi_card (how many->1 row, each->many) | result n_rows | redundant (0) |
| Validity | exist / domain / agg_group | tables/predicates/agg | ~0 (strong model rarely makes these) |
| Cross-turn | phi_trans (denotation subset) | focus set | **DEAD (0 variance)** |
| | **phi_proj_cont** (projection continuity) | has_star vs prev | +0.3 (first non-zero cross-turn) |

Embedded selection (`run_pipeline --history proj`):
`E = self_consistency + 2*phi_proj + 2*phi_proj_cont`.

## 5. DESIGNED vs IMPLEMENTED vs EFFECTIVE (the honest part)
| Layer | Designed | Coded? | Actually drives selection? |
|---|---|---|---|
| L1 State | executable dialogue state carried across turns | yes | only as INPUT to potentials (phi_proj uses sel_cols); the state object is not the selection driver |
| L2 Transition | denotation-algebra invariants | yes | **NO — dead (0 variance even w/ perfect classifier & under cascade; wrong-prior gap 0.000)**. The only live cross-turn term (phi_proj_cont) is a projection heuristic, not the designed algebra |
| L3 Trajectory | global Viterbi + backward revision | yes | **NO — inert** (trajectory == per-turn because phi_trans is inert; backward revision never fires) |

**Bottom line:** the STT three-layer novelty is BUILT but INERT. The working selection is
self-consistency (a consensus vote = the MBR-Exec baseline, NOT part of STT) + phi_proj (a
projection-convention heuristic). Neither is the designed transition-algebra / trajectory mechanism.

## 6. Experiments & findings
1. Verifier audit: V1/V2/V3 hard-checks fire on only ~5/1195 turns -> useless on a strong model.
2. LLM self-verification (2x2): same-model recall 6.7%, cross-model 16%, +exec-feedback 18% ->
   recall ceiling; the LLM RATIONALIZES 0-row results and even execution errors.
3. Error decomposition (316 EX-fail): 66% schema-linking (mostly wrong-but-valid), 29% logic, only 3% existence.
4. Cross-turn consistency: real but low coverage (12-45%), necessary-not-sufficient.
5. Cascade attribution: 63% originated, 16% inherited-shared, 21% inherited-new; backward-revision headroom ~7-10%.
6. Deterministic-potential validation: within-question they are TIED 85-96% of the time; phi_ground even anti-correlates.
7. Heterogeneous candidates (deepseek+qwen + schema-enrich + value-snap): raises UNION oracle, but pooling+selfcons HURTS vs the best single model (weak-model vote pollution).
8. phi_trans root-caused DEAD: 0 variance with a perfect (gold) move classifier over 87 turns; wrong-prior discrimination gap = +0.000.
9. TEACHER-FORCING flaw found & fixed: prior pools used gold history (no cascade -> Layer 2/3 untestable). Built the predicted-history pipeline + a history_policy assertion gate.
10. Real gap decomposition (selfcons-miss vs gold): 40% PADDING/broken-gold artifacts (uncapturable), ~60% PROJECTION/CARDINALITY convention, few genuine semantic.
11. phi_proj (projection convention): the only effective hand-designed potential, +1.4-1.7pp.
12. TEST-SUITE fix: `database-testsuite` was a single-DB copy (md5-identical) -> inflated EX. Installed the real official test-suite (20/20 SParC-dev dbs, 25-60 augmented sqlite each). Baseline QM-EX 0.731->**0.664**, IM-EX 0.531->**0.445** (EM unchanged).
13. Re-validated on true TS: all directions ROBUST; phi_proj +1.7pp holds; phi_trans/trajectory/cross-model/ground still ~0.

## 7. Current numbers (TRUE test-suite)
- Baseline (full dev, CoE-SQL greedy): **QM EM/EX 0.554 / 0.664 ; IM EM/EX 0.355 / 0.445**.
- 150-dialog predicted-history pool: greedy 54.8 -> selfcons 56.1 -> **+phi_proj/cont 57.8** (QM-EX); oracle 71.7 (per-turn), 51.3 (dialogue-path / IM ceiling).

## 8. Core conclusions
- No-gold LLM detection AND hard-rule cross-turn potentials are structurally weak (necessary-not-sufficient; LLM rationalization).
- On SParC, the capturable selection signal is mostly annotation CONVENTION (projection/cardinality) + PADDING noise; legitimate semantic selection headroom is tiny (~1-2pp).
- The only effective mechanisms are self-consistency + phi_proj (a convention heuristic), which is fragile ("order X by Y" is not always SELECT *).

## 9. Open / next
1. Run B `--history proj` full end-to-end -> official true-TS method-vs-greedy delta.
2. Fix generation base: pipeline greedy 54.8 << full-dev baseline 66.4 (SQL-only history + temp0.8 first-sample).
3. Learned reranker: use phi_proj/phi_proj_cont + consensus as FEATURES, learn weights on SParC train -> fit conventions robustly (avoid hand-rule misfires).
4. Re-test cross-model when qwen quota is restored.
