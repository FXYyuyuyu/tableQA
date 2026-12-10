# e378：固定词面检索，分离历史核对与范围编译

2026-11-14。运行状态见 [workflow_status.json](workflow_status.json)，预登记见 [PREREG.md](PREREG.md)。完整新指标尚未完成，旧e376门仍FAIL，部署不变。

四臂lex_control/history_only/scope_only/scope_history，所有臂k4、4000输出预算、同一5911条示例库、同一Qwen3-8B及各自真实预测历史。只在追问改变；首轮严格复用旧对照相同提示输出。没有新增权重、模型、按句式修复器。

资源5995→e376的5912→本轮5911：额外隔离已证实DATE减法问题source_row357（e377日期证据），该条旧两臂均0命中。完整420段/1233轮对照重放验证已通过，最终两行和提交SQL完全一致；不声称旧thinking全文重放。e375三来源已在库、旧两臂均0命中，不重复加入并虚报扩库。

双vLLM仍为e376通过六提示校准的相同API/engine进程，检查PID、启动记录、API配置和batch-invariant启动环境；见engine_identity.json。e376共享核心未改。本次进程内隔离修改提示与词面检索。

主位置add8；完整S过门后锁定arm，C同配置前瞻验证。单链70+是希望改善的诊断值，不是硬门。门检查实际入池TS/EX四项、IM改善、复制P6对照和新增覆盖。完整六指标在RESULTS_*_TRAIN.md自动生成。

工程记录：最初引擎检查误要求spawn worker的/proc环境保留launcher变量，已改为检查API启动环境并验证原engine PID。发现日期资源问题后中断初次启动，未完成任何对话；清理资源、完整重放后重新冻结。归档移动与重新启动重叠，已核实并恢复清理后资源对应的manifest及当前日志路径；未移除完成对话，未查看部分准确率。完整记录见aborted_before_resource_quarantine/reason.json。


最终结局：完整S train三个新臂均FAIL，CoSQL/dev未跑。scope_history入池QMTS净+1轮、IM不增，仍低于复制P6的IM。详见[完成复核](REVIEW_COMPLETE.md)，原运行状态描述保留为历史。
