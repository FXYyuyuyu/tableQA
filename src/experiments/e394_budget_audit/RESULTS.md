# e394 固定首轮成本面板：完成

2026-11-18。每集按 dev 原顺序选前三个不同库的首轮。七链各生成一次，SC@8 用同一 P0 配置的八个历史采样种子。每集 45 条请求均有服务端 usage。下表为三个首轮合计，输出包含思考 token。

| 数据集 | 方案 | 实际调用 | 输入 token | 输出 token | 总 token |
|---|---|---:|---:|---:|---:|
| SParC dev 首轮面板 | 异质七链 | 21 | 25,085 | 11,161 | 36,246 |
| SParC dev 首轮面板 | SC@8 | 24 | 40,160 | 10,196 | 50,356 |
| CoSQL dev 首轮面板 | 异质七链 | 21 | 28,478 | 9,656 | 38,134 |
| CoSQL dev 首轮面板 | SC@8 | 24 | 48,624 | 17,134 | 65,758 |

六道题逐题总 token 均为七链较低；合计分别低 28.0% 和 42.0%。两集输入均较少，但 SParC 的七链输出 token 合计比 SC@8 多 965。结论只适用于这个固定面板；不能推断完整对话成本，也不能把 e336 的准确率差称为等 token 预算结果。日志中的请求耗时含并发排队，求和不等于用户端耗时。

面板与原始用量：`panel_manifest_{sparc,cosql}.json`、`measurements_{sparc,cosql}.jsonl`；合计：`measurement_report_{sparc,cosql}.json`。历史 30 条完整 dev 轨迹的配置审计见 `audit_report.json`，旧轨迹均无 token usage。
