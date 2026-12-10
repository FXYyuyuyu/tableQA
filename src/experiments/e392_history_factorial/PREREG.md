# e392 同池历史机制分解

授权：用户同意补历史机制对照。先完成同一七链的接口smoke，再固定双train完整真实轨迹；本登记不自动启动dev。资源/链配置取e383审计的七条train来源，各臂同配置、同服务、同解析修复接口。重新生成独立历史对照，不能用旧缓存当同环境新基线。

为避免原先四臂混淆“是否保留推理”与“替换多少历史”，增加桥接臂共五臂：
- independent：自身历史。
- shared_all：截至上一轮全部历史替换成该臂逐轮胜者的完整carried_text和SQL，构成同一共享历史。
- block_prev：只把上一轮替换为该臂胜者完整carried_text和SQL。
- sql_prev：只把上一轮偏离共识的SQL替换为共识，保留自己的其余文本。
- gated_sql_prev：上一轮最大执行簇至少4/7票时才执行sql_prev。

预定比较：shared_all vs block_prev是替换范围；block_prev vs sql_prev是保留私有文本；sql_prev vs gated_sql_prev是置信度门。每臂共识只来自该臂因果生成的过去，执行有效候选按原库结果行多重集+列数分簇，空结果额外区分列名，票数平手最小槽。沿用原始SQL不另做选择前R4写回，以隔离历史干预；全臂统一。签名不是语义正确性证明，不读取gold/TS标签。无有效簇则不替换。

干预临时应用于生成前state，生成后恢复旧commits并保留真实新commit；shared_all通过逐轮winner archive保证每次均使用完整共享前缀。sql_state同步更新，不允许文本SQL与pred_sql不一致。只换SQL不重写SELF-CONTAINED或推理，因此潜在文本矛盾也是方法代价。first turn各臂提示完全相同，按精确请求hash重放同一次真实输出（不是跨环境复用）；其余相同请求可共享同一次确定性调用，保留请求hash和调用数。

先S train前三段接口smoke，不看准确率改门槛；检查同臂/跨臂首轮一致、gold已剥离、替换范围和恢复、每段完整、无空响应。smoke不产生准确率/IM结论。全train另在smoke通过后启动并准备统一标签/选择代理，报告各链和池六项、覆盖/同错、同步触发/误伤、实际成本。开发历史已知，不将其称新盲测；完整dev必须在train全轨迹检查后单独确认。
