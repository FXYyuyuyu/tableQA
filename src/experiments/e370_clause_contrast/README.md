# e370：完整四臂train已验收

完整冻结train选择代理，不是dev；两数据集方法一致，无单链准确率准入门。单候选、实际入池六项和复制对照见 [RESULTS_TRAIN.md](RESULTS_TRAIN.md)；逐项门、覆盖、相关性和轮段损益见 [report.json](report.json)。

## sparc train 实际入池

| 方式 | QM-EM | QM-TS | QM-EX | IM-EM | IM-TS | IM-EX |
|---|---:|---:|---:|---:|---:|---:|
| 原七链 | 65.8556 | 74.5337 | 78.9943 | 44.2857 | 54.0476 | 61.1905 |
| pool_plain_add8 | 66.1800 | 74.6959 | 79.0754 | 44.2857 | 54.2857 | 61.4286 |
| pool_plain_replace3 | 66.4234 | 74.6959 | 79.2376 | 43.8095 | 54.2857 | 61.4286 |
| positive_only_add8 | 66.1800 | 74.6959 | 79.1565 | 44.2857 | 54.2857 | 61.4286 |
| positive_only_replace3 | 66.2612 | 74.6148 | 79.3187 | 43.5714 | 54.0476 | 61.4286 |
| single_contrast_add8 | 66.3423 | 74.9392 | 79.3187 | 44.5238 | 54.7619 | 62.1429 |
| single_contrast_replace3 | 66.4234 | 74.6959 | 79.2376 | 44.0476 | 54.5238 | 61.6667 |
| pool_contrast_add8 | 65.7745 | 74.4526 | 78.9132 | 43.5714 | 53.8095 | 60.9524 |
| pool_contrast_replace3 | 66.2612 | 74.5337 | 79.1565 | 43.8095 | 54.2857 | 61.4286 |

## cosql train 实际入池

| 方式 | QM-EM | QM-TS | QM-EX | IM-EM | IM-TS | IM-EX |
|---|---:|---:|---:|---:|---:|---:|
| 原七链 | 58.4548 | 70.7969 | 77.4538 | 31.3333 | 45.3333 | 54.5000 |
| pool_plain_add8 | 58.4548 | 70.9913 | 77.6968 | 30.8333 | 45.5000 | 55.3333 |
| pool_plain_replace3 | 58.2119 | 70.9913 | 77.7940 | 31.1667 | 45.3333 | 55.3333 |
| positive_only_add8 | 58.5034 | 70.9427 | 77.6968 | 31.0000 | 45.5000 | 55.1667 |
| positive_only_replace3 | 58.2604 | 70.9427 | 77.7940 | 31.5000 | 45.3333 | 55.1667 |
| single_contrast_add8 | 58.5520 | 70.9913 | 77.7454 | 31.0000 | 45.5000 | 55.3333 |
| single_contrast_replace3 | 58.3576 | 70.9427 | 77.7454 | 31.6667 | 45.3333 | 55.3333 |
| pool_contrast_add8 | 58.4062 | 70.8455 | 77.5510 | 30.8333 | 45.3333 | 54.6667 |
| pool_contrast_replace3 | 58.2119 | 70.9427 | 77.6968 | 31.3333 | 45.1667 | 54.8333 |

固定双train门：{"add8": {"pass_gate": false, "datasets": {"sparc": false, "cosql": false}}, "replace3": {"pass_gate": false, "datasets": {"sparc": false, "cosql": false}}}

条件dev位置：None。不自动部署。运行/条件dev结局看 [train_workflow_status.json](train_workflow_status.json)。没有完整dev证据不能声称超越e358或SOTA。

[预注册](PREREG.md)、[输入审计](input_audit.json)、[来源审阅](resource_review.json)、[调用成本](generation_cost.json)。e367/e368原原因库门未过；此处是18个助手已核来源的SQL/语法对照，不是原反思门通过。
