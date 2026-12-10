# 冻结比较基线与新观察结果（2026-11-09更新）

> **2026-11-16 e383复核**：双dev完整选择栈与e358精确复现；按目标列修正value_snap后两集六项均持平，没有新dev最优。S train静态输出修复TS/EX +2轮/+1段；所有单链/池六项及原始历史限制见src/experiments/e383_baseline_interface/README.md。e384只做S train首轮新生成筛查，进度见其workflow_status.json。

> **2026-11-11最新研究**：e372完整复现e370 add8并审计324/432命中；S single相对plain段3胜1负，C0胜0负，原池新增覆盖0/2均无额外资源贡献。756盲相关性意见含2未知，模型适用137不是可靠监督。e373正向证据约束教学+减少七提案锚定已启动S完整探索；先S门、锁版本后C，最终同方法双集，不改e370原FAIL。18来源保持不扩，旧控制420段1233轮逐字重放无新调用；新5+原23项测试通过。e375另核3个定向扩库来源备用，不混入当前实验。尚无e373新候选/入池最终分数，无新dev/SOTA结论；查 `src/experiments/e373_grounded_constraints/workflow_status.json`。

> **e370完整train自动验收（2026-11-10方案）**：固定门 {"add8": {"pass_gate": false, "datasets": {"sparc": false, "cosql": false}}, "replace3": {"pass_gate": false, "datasets": {"sparc": false, "cosql": false}}}；条件dev位置 None。完整单候选/实际入池六项见 `src/experiments/e370_clause_contrast/RESULTS_TRAIN.md`；当前条件dev结局以 `train_workflow_status.json` 为准。没有自动部署，train不冒充dev或SOTA。

> 2026-11-10 e370完整四臂train正在运行，尚无最终新候选/入池成绩；e367/e368资源门未过，没有新的dev结果或SOTA结论。现有优先点不变。运行入口：`src/experiments/e370_clause_contrast/train_workflow_status.json`。

> **最新完成检查点（2026-11-09 23:57）**：e364双train完整完成并统一补齐EM/TS/EX六项，8546个TS/EX准备标签与9791个EM任务unknown0。S缺段根因为6000token推理301.77秒撞非流式read300秒，原参数流式接收及原回退已解决。semantic主九链ΔQM/IM-TS：S−1.0543/−2.8571（段2/14），C+.0486/+.6667（11/7）；次八链两集IM均降。两预定位置FAIL，未进dev、七链统一优先点仍e358。单候选/入池六项、同预算/复制对照和分析见src/experiments/e364_semantic_beam/REVIEW_2026-11-09.md。


> **当前主项TS/EX及IM（用户11-09更新）**：e365纯parser合法性filter没有提高e358的TS，且C IM-EX下降1段，未形成新统一点。新parser工程代码已修复；现役冻结池未切换。新增生成e364完整双train与条件dev自动流程已启动，成绩以其workflow/report为准，未完成前不写候选性能。

> **2026-11-09最新**：e359把candidate选身份与提交写法拆开，CoSQL出现六项均不降的新观察点（IM-EM33.4471、IM-TS41.2969），但同配置SParC仍有EX损失；统一优先点仍e358。不能按数据集拼接。e362新WHERE来源单族train仅1轮增益、IM0，未进dev。

冻结比较基线为 e336/e335ng 七链，配置/历史轨迹不变。本轮 e345 完整重建基线后以同一官方函数重评所有处理。没有切换全局默认配置。后续实验应同时报告对冻结基线与对应已观察改进点的增量，避免忽略 CoSQL 已取得的进展。

## SParC（1203 轮 / 422 对话）

| 方案 | QM-EM | QM-TS | QM-EX | IM-EM | IM-TS | IM-EX |
|---|---:|---:|---:|---:|---:|---:|
| 冻结七链基线 | 69.6592 | 74.5636 | 78.8030 | 49.5261 | 54.7393 | 60.4265 |
| signature：取证时预处理 | 69.8254 | 74.4805 | 78.6367 | 50.4739 | 54.5024 | 59.9526 |
| candidate：候选预处理 | 69.6592 | 74.5636 | 78.6367 | 49.5261 | 54.7393 | 59.9526 |
| repair_coverage：补齐既有修复 | 69.6592 | 74.5636 | 78.8030 | 49.5261 | 54.7393 | 60.4265 |

## CoSQL（1007 轮 / 293 对话）

| 方案 | QM-EM | QM-TS | QM-EX | IM-EM | IM-TS | IM-EX |
|---|---:|---:|---:|---:|---:|---:|
| 冻结七链基线 | 63.2572 | 70.5065 | 77.3585 | 33.1058 | 39.9317 | 50.8532 |
| signature：取证时预处理 | 63.2572 | 70.5065 | 77.3585 | 33.1058 | 40.6143 | 51.5358 |
| candidate：候选预处理 | 63.6544 | 70.8044 | 77.3585 | 32.7645 | 41.2969 | 51.5358 |
| repair_coverage：补齐既有修复 | 63.2572 | 70.5065 | 77.3585 | 33.1058 | 39.9317 | 50.8532 |

- CoSQL `signature`：六项弱支配冻结基线，IM-TS/IM-EX 各 +0.6826，TS 新增完整正确 2 段、0 段损失。
- CoSQL `candidate`：本轮最高 IM-TS 41.2969，+1.3652，新增 4 段、0 段损失；IM-EM −0.3413，因此是有取舍的观察最优点。
- SParC 本轮没有六项均不降的新方案；signature IM-EM 上升伴随 TS/EX 损失。
- e348 二元修复+signature 与 signature 得分完全相同，没有新的得分点。

同一预选方式在双集六项均不降的严格验收没有通过。按数据集事后保留不同方式属于探索性配置，不能冒称预登记统一方法或已证明 SOTA。CoSQL signature 的 TS 整段精确双侧配对 p=0.5，candidate 为 p=0.125；点估计增益不能外推成稳健显著优势。

指标均为百分比、IM 使用完整对话数的精确值。旧表 54.7/39.9 的显示舍入与本表 54.7393/39.9317 同一基线；舍入不是增益。候选修复/预处理的合法得分完整计入系统，不修改评测器、gold 或样本。

完整定义、基线兼容处理、逐轮/逐段损益、按库置信区间与预测哈希见 [e345](../src/experiments/e345_dev_fullstack/README.md)。[e346](../src/experiments/e346_evidence_filter/README.md) 为筛选/继承审计，[e347](../src/experiments/e347_binary_set/README.md) 为单族 train 对照，[e348](../src/experiments/e348_binary_fullstack/README.md) 为组合 dev。

## 统一配置约束下的新验收点：e356（2026-11-08）

用户再次明确两集配置必须一致，不能用S基线+C单独最优拼接。e355有状态候选修复通过双train后，e356完整dev：

| 数据/方式 | QM-EM | QM-TS | QM-EX | IM-EM | IM-TS | IM-EX |
|---|---:|---:|---:|---:|---:|---:|
| SParC 统一typed_reference | 69.6592 | 74.5636 | 78.8030 | 49.5261 | 54.7393 | 60.4265 |
| CoSQL 统一typed_reference | 63.2572 | **70.6058** | 77.3585 | 33.1058 | **40.2730** | 50.8532 |

同一规则、原执行选择、原七链轨迹，两集六项相对冻结基线均不降；C新增1轮/1段TS正确、0损失，统一非下降门PASS。这是新的统一改进点，**不超过此前CoSQL41.2969的单项观察点**，也不宣称显著SOTA或已切换全局默认。仅1段收益，双侧p=1；概念受已知dev病例启发且收益恰在该病例，是探索性开发验收，不能写成独立盲测泛化证明。候选层train3个/dev2个误修也完整保留。

[完整e356](../src/experiments/e356_typed_fullstack/README.md)、[train组合与覆盖损失核账e355](../src/experiments/e355_typed_reference/README.md)。原同簇C57头寸现收回1轮；当前头寸下降部分来自丢失1轮原有覆盖，不能全部算收割。真实模型历史再生成/新链入池结果由[e350](../src/experiments/e350_normalized_history/README.md)单独完整验收，尚未与本次修复组合。

## 同分且保留原池的选择版本：e358

[e357/e358](../src/experiments/e358_select_fullstack/README.md)不覆盖原SQL，而是用完整结果契约选择池中已有答案。train S持平、C QM/IM+.0972/+.1667；C191→189为真正收割2轮，原57收回1轮，覆盖与个体错误相关性不变。完整dev六项与上方e356相同，统一非下降门PASS，优先保留此版本，避免e355覆盖原候选的损失。开发集启发、单段收益和非独立验证等限制不变，不能据此称SOTA。

e355多样性核账也已落盘：C平均个体准确率63.6957→63.8067，但覆盖80.0777→80.0292、错误phi .6390→.6419、同错条件下同答57.3474→57.4641。因此e355是小幅系统修复增益，未突破多样性；e358保持这些候选量原样，用选择端兑现同样得分。e350现已完整验收失败，见下一节。

## e350完整模型历史验收：未改善当前最优（2026-11-09）

完整冻结train S420/C600段，主臂pool_norm_normalized替换P0：S ΔQM/IM0/0、C−.0972/−.1667（补库−.1458/−.3333）；第八链S−.0811/−.4762、C−.0486/+.1667。两位置事前门均FAIL，不进dev、不切默认。单链QM增加但IM下降，不能与上述dev分数混比；原池历史+raw新SQL消融的双集小正信号也保留，不事后换主臂。

完成后诊断显示pool_norm对S/C修好27/33轮却改错10/23轮，整段5胜6负/3胜10负；新增覆盖仅2/3轮。只规范化新候选还会分裂其与旧raw候选的支持，需与生成作用分开。21原登记文件哈希核验一致、3793缓存标签unknown0。统一最佳dev点仍e358。[完整复核与建议](../src/experiments/e350_normalized_history/REVIEW_2026-11-09.md)。

## e359：选择身份与提交写法分离后的新观察点（2026-11-09）

只补e345缺的两个交叉单元，旧三臂六份预测逐字节一致，选择/取证复用封存缓存。以下两集用相同candidate身份选择、恢复确切原槽SQL后提交：

| 数据 | QM-EM | QM-TS | QM-EX | IM-EM | IM-TS | IM-EX |
|---|---:|---:|---:|---:|---:|---:|
| SParC | 69.9917 | 74.5636 | 78.6367 | 50.9479 | 54.7393 | 59.9526 |
| CoSQL | 63.5551 | 70.8044 | 77.3585 | 33.4471 | 41.2969 | 51.5358 |

CoSQL相对冻基线六项不降，并弱支配e358的C指标；旧candidate的IM-EM损失已恢复。SParC仍损QM-EX .1663/IM-EX .4739，统一门FAIL，不改默认。固定赢家后，两种提交写法的逐轮TS/EX标签完全相同，差别在EM；故S EX损失不能靠改提交表面解决。本次是已知dev上的探索性机制归因，不是独立泛化或SOTA，不能拼成S e358+C e359部署。[完整e359](../src/experiments/e359_group_submission/README.md)。

e362以WHERE条件的直接问句来源在e358之后换选已有答案，完整双train S0、C QM+.0486/IM0，补库相同，1轮胜0负；原57同簇研究分支累计收2，覆盖不丢，但IM门FAIL未进dev。因此没有新的统一完整dev点。[完整e362](../src/experiments/e362_where_provenance/README.md)。

## e363/e365：parser漏洞修复不等于新的统一得分点

原parser不再静默删尾；全候选完整合法性过滤、保留完整SQL和FK消歧已分开验收。静态train filter有小正，但FK恢复的单候选多数仍错或已有池内支持，主门未过。后续完整dev在e358基础加filter：两集QM/IM-TS均0增量；CoSQL IM-EX50.8532→50.5119，其他TS/EX项持平。按用户最新TS/EX优先标准也未过，当前优先统一点仍e358。单候选每槽与入池全表见[e363](../src/experiments/e363_parser_integrity/README.md)、正式栈见[e365](../src/experiments/e365_parser_fullstack/README.md)。

[e364新增双解释生成](../src/experiments/e364_semantic_beam/README.md)不是此处静态修复的别名：完整真实生成、同预算控制、单候选与固定硬票入池分别验收。不要将其尚未完成成绩或与parser独立结果外推相加。
