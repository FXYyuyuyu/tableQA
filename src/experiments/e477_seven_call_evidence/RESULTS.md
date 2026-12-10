# e477 配对提交结果

全量训练镜像 SParC 420 段、1,233 轮，CoSQL 600 段、2,058 轮。面板两集各 24 段，分别 71 与 91 轮。除行内明确注明的消融，均对各自配对的七槽独立对照。双训练套件与 e422 提交检查。

| 方案 | 分母 | SParC QM-TS 赢/输 | SParC IM-TS 赢/输 | CoSQL QM-TS 赢/输 | CoSQL IM-TS 赢/输 |
|---|---|---:|---:|---:|---:|
| [A 组件移植](cross_full_report_sparc.json) · [CoSQL](cross_full_report_cosql.json) | 全训练镜像 | 0/0 | 0/0 | 0/0 | 0/0 |
| [A-v2 组件移植](cross_v2_report_sparc.json) · [CoSQL](cross_v2_report_cosql.json) | 全训练镜像 | 0/0 | 0/0 | 0/0 | 0/0 |
| [A 组件移植 / 次簇 / M3](cross_report_sparc.json) · [CoSQL](cross_report_cosql.json) | 面板 | 1/1 | 1/1 | 0/0 | 0/0 |
| [B 两槽更换模板加证据](waves_report_sparc.json) · [CoSQL](waves_report_cosql.json) | 面板 | 1/3 | 1/3 | 2/3 | 0/2 |
| [B 原模板按弱票差共享](native_b_report_sparc.json) · [CoSQL](native_b_report_cosql.json) | 面板 | 1/0 | 1/0 | 0/1 | 0/1 |
| [B 明确回指且前一轮两簇竞争](native_ref_report_sparc.json) · [CoSQL](native_ref_report_cosql.json) | 面板 | 1/0 | 1/0 | 0/0 | 0/0 |
| [B 明确回指时同时共享前轮两簇](native_ref_history_report_sparc.json) · [CoSQL](native_ref_history_report_cosql.json) | 面板 | 1/0 | 1/0 | 0/0 | 0/0 |
| [C 先行后列](c_report_sparc.json) · [CoSQL](c_report_cosql.json) | 全训练镜像 | 4/3 | 3/2 | 4/10 | 2/6 |
| [C 明确字段加行身份检查](c_rescue_report_sparc.json) · [CoSQL](c_rescue_report_cosql.json) | 全训练镜像 | 0/0 | 0/0 | 0/0 | 0/0 |
| [M3 加字段与行身份检查](m3_rescue_report_sparc.json) · [CoSQL](m3_rescue_report_cosql.json) | 面板 | 2/1 | 2/1 | 0/0 | 0/0 |
| [字段与行身份检查相对 M3](m3_rescue_report_sparc.json) · [CoSQL](m3_rescue_report_cosql.json) | 面板 | 1/0 | 1/0 | 0/0 | 0/0 |
| [D 两波并直接仲裁](waves_report_sparc.json) · [CoSQL](waves_report_cosql.json) | 面板 | 1/4 | 1/3 | 2/6 | 0/2 |
| [D 直接仲裁相对同池硬投票](waves_report_sparc.json) · [CoSQL](waves_report_cosql.json) | 面板 | 0/3 | 0/2 | 0/3 | 0/0 |
| [D 当前问句 / 全组件核对 / 实例](probe_report_sparc.json) · [CoSQL](probe_report_cosql.json) | 面板 | 1/2 | 1/1 | 2/4 | 0/1 |
| [D 强共识时先查字段再看共识](guided_report_sparc.json) · [CoSQL](guided_report_cosql.json) | 面板 | 1/2 | 1/1 | 2/4 | 0/1 |
| [剪除相邻两轮都重复的票](prune_report_sparc.json) · [CoSQL](prune_report_cosql.json) | 全训练镜像 | 6/10 | 3/5 | 3/8 | 2/4 |
| [只按本轮重复剪票](prune_report_sparc.json) · [CoSQL](prune_report_cosql.json) | 全训练镜像 | 4/11 | 1/6 | 4/13 | 3/7 |
| [标量回指匹配](scalar_report_sparc.json) · [CoSQL](scalar_report_cosql.json) | 全训练镜像 | 0/0 | 0/0 | 0/0 | 0/0 |

B 的原模板版本在 SParC 对话 256 的日期回指上，使正确执行簇从两票增加到四票并实际改对。同一个门在 CoSQL 对话 128 使只显示学生 ID 的错误簇从两票增加到三票。原本可正确显示 ID 和所参加运动的两票仍在，最终被错误簇超越。

C 与剪枝重放已有候选。A 每个被处理槽从首次前缀差异重跑到末轮；其余旧归档链轮复用。B、D 和 M3 比较各自实际七槽，在面板中保持相同逻辑调用预算。D 的直接仲裁和同一候选池硬投票做了配对。

SParC 对话 188 第三轮的 M3 槽生成了正确的完成日期字段。只加 M3 时，最终选择器仍返回测试发生日期。字段证据确认请求的是完成日期，原库和两个候选字面值生成的内存库验证了行身份多重集后，改为提交 M3 候选。这是方案开发所用案例。完整训练镜像的原独立池没有触发可带来改分的同一字段规则。

## 历史共享的完整开发集回查

| 数据集 | 全错追问 | 簇熵（bit） | 平均有效簇 | 平均槽对错误 φ | 同错且同执行 / 同错槽对 |
|---|---:|---:|---:|---:|---:|
| sparc | 148 → 187 | 0.730 → 0.496 | 1.743 → 1.473 | 0.559 → 0.694 | 51.3% → 65.7% |
| cosql | 157 → 173 | 0.595 → 0.426 | 1.618 → 1.416 | 0.627 → 0.723 | 55.9% → 69.4% |

熵在原库执行簇上测量，执行异常或预算未知各自视作单独未投票。错误相关性取 21 个槽对的 TS 错误指示变量 φ 均值。五槽弱票差实际可触及的样本、全覆盖和各类分母见全量回查 JSON。
