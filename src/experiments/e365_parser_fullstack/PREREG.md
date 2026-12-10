# e365：用户轻量优先路线的完整dev验收（2026-11-09）

e363主臂fk在原冻结train代理IM门FAIL，原门不改。filter消融却在双train TS/EX的QM/IM均不降，S TS轮2胜0负/IM0、C5胜0负/IM+.1667；补库C也正。用户明确要求“轻量先、非法结构直接踢池”，本次据该授权把纯合法性filter在完整dev栈验收，属于已见train结果后的优先路线确认，不冒称e363原主臂过门。

仅三个固定方式：冻结原七链baseline、完整e358 typed_select、相同e358+parser_filter。保留既有候选SQL/票权/模型历史；只根据原始完整response是否合法把非法槽置空，不恢复LEFT JOIN或重写量词。缺失响应无法复原时保留旧候选并标未确认，不误删。主项TS/EX的QM/IM，EM辅助完整报告；同一方法用于两集，不按数据集开关，不扫过滤槽。

每层core/proxy均按其真正运行来源查原始response，并与did/tid/db/q核对；e358维护实际所选契约，不能套旧事件。baseline及typed_select分别要逐字节复现e345/e358。单个<=8工人受限池，缓存重用，unknown不计错。新点若不满足两集TS/EX均不降，不改优先统一点；这是工程过滤验收，不当生成多样性突破或SOTA证明。
