# e510 双向分配与完整后缀验证

sparc 148 段合格，抽取 24 段；cosql 191 段合格，抽取 24 段。参考 PROTOCOL.md。所有对照在同一批对话上使用冻结 e422 选择器。逐轮和整段以配对赢/输计。熵采用自然对数。

| 数据 | 方案 | 两个接收槽 TS | 七槽覆盖 | QM-TS | IM-TS | 同错同簇对数 | 平均执行簇熵 |
|---|---|---:|---:|---:|---:|---:|---:|
| sparc | control | 0/0 | 0/0 | 0/0 | 基准 | 91 | 0.556 |
| sparc | reset | 7/3 | 0/0 | 0/1 | 0/1 | 100 | 0.488 |
| sparc | reverse | 2/4 | 0/0 | 0/0 | 0/0 | 86 | 0.560 |
| sparc | swap | 8/5 | 0/0 | 0/0 | 0/0 | 82 | 0.525 |
| sparc | hybrid | 9/7 | 0/0 | 0/1 | 0/1 | 86 | 0.518 |
| sparc | gated | 0/2 | 0/0 | 0/1 | 0/1 | 91 | 0.549 |
| cosql | control | 0/0 | 0/0 | 0/0 | 基准 | 184 | 0.444 |
| cosql | reset | 3/3 | 0/0 | 0/1 | 0/0 | 196 | 0.435 |
| cosql | reverse | 6/4 | 0/0 | 3/0 | 2/0 | 177 | 0.450 |
| cosql | swap | 10/9 | 0/0 | 1/1 | 1/0 | 177 | 0.470 |
| cosql | hybrid | 9/7 | 0/0 | 2/1 | 2/0 | 185 | 0.452 |
| cosql | gated | 2/2 | 0/0 | 1/1 | 1/0 | 181 | 0.452 |

## 双向处理的增量

以逐轮 TS 的 hybrid − reset − reverse + control 计算交互项。独有救回/破坏指 control、reset、reverse 三臂均错或均对而 hybrid 翻转。

| 数据 | 交互项（轮） | 独有救回 | 独有破坏 |
|---|---:|---:|---:|
| sparc | +0 | 0 | 0 |
| cosql | -1 | 0 | 0 |

| 数据 | 接收槽 | hybrid 相对 control 赢/输 |
|---|---|---:|
| sparc | 主簇冗余槽 | 2/4 |
| sparc | 次簇槽 | 7/3 |
| cosql | 主簇冗余槽 | 6/4 |
| cosql | 次簇槽 | 3/3 |

## 直接比较

| 数据 | 比较 | QM-TS | IM-TS |
|---|---|---:|---:|
| sparc | control-archive | 0/0 | 0/0 |
| sparc | hybrid-reset | 0/0 | 0/0 |
| sparc | hybrid-swap | 0/1 | 0/1 |
| cosql | control-archive | 0/0 | 0/0 |
| cosql | hybrid-reset | 2/0 | 2/0 |
| cosql | hybrid-swap | 1/0 | 1/0 |

## 干预边界及后续轮

| 数据 | 方案 | 第二轮赢输 / 轮数 | 后续赢输 / 轮数 |
|---|---|---:|---:|
| sparc | control | 0/0 / 24 | 0/0 / 19 |
| sparc | reset | 0/1 / 24 | 0/0 / 19 |
| sparc | reverse | 0/0 / 24 | 0/0 / 19 |
| sparc | swap | 0/0 / 24 | 0/0 / 19 |
| sparc | hybrid | 0/1 / 24 | 0/0 / 19 |
| sparc | gated | 0/1 / 24 | 0/0 / 19 |
| cosql | control | 0/0 / 24 | 0/0 / 31 |
| cosql | reset | 0/1 / 24 | 0/0 / 31 |
| cosql | reverse | 2/0 / 24 | 1/0 / 31 |
| cosql | swap | 0/1 / 24 | 1/0 / 31 |
| cosql | hybrid | 1/1 / 24 | 1/0 / 31 |
| cosql | gated | 1/1 / 24 | 0/0 / 31 |

## 按接收槽前轮状态复核

前轮错误按独立臂事后分层。连续两轮皆错按各自分支的实际 TS 计数，同段多个转移可重复计入。首问使用原生独立槽输出标签，衡量干预前轨迹。

| 数据 | 方案 | 位置 | 独立臂前轮错的槽次 | 在这些槽次本轮赢/输 | 连错对数（独立/本臂） |
|---|---|---|---:|---:|---:|
| sparc | control | boundary | 22 | 0/0 | 15/15 |
| sparc | control | later | 17 | 0/0 | 10/10 |
| sparc | reset | boundary | 22 | 5/1 | 15/11 |
| sparc | reset | later | 17 | 1/0 | 10/8 |
| sparc | reverse | boundary | 22 | 1/0 | 15/14 |
| sparc | reverse | later | 17 | 0/0 | 10/12 |
| sparc | swap | boundary | 22 | 5/0 | 15/10 |
| sparc | swap | later | 17 | 1/0 | 10/10 |
| sparc | hybrid | boundary | 22 | 6/1 | 15/10 |
| sparc | hybrid | later | 17 | 1/0 | 10/10 |
| sparc | gated | boundary | 22 | 0/1 | 15/16 |
| sparc | gated | later | 17 | 0/0 | 10/10 |
| cosql | control | boundary | 24 | 0/0 | 12/12 |
| cosql | control | later | 24 | 0/0 | 20/20 |
| cosql | reset | boundary | 24 | 2/0 | 12/10 |
| cosql | reset | later | 24 | 1/1 | 20/21 |
| cosql | reverse | boundary | 24 | 0/0 | 12/12 |
| cosql | reverse | later | 24 | 2/0 | 20/19 |
| cosql | swap | boundary | 24 | 2/2 | 12/12 |
| cosql | swap | later | 24 | 3/1 | 20/18 |
| cosql | hybrid | boundary | 24 | 2/0 | 12/10 |
| cosql | hybrid | later | 24 | 3/1 | 20/20 |
| cosql | gated | boundary | 24 | 0/0 | 12/12 |
| cosql | gated | later | 24 | 1/1 | 20/21 |

## 面板内 QM 净百分点和按对话重抽样的描述性区间

| 数据 | 方案 | 净百分点 | 95% 区间 |
|---|---|---:|---:|
| sparc | hybrid | -1.49 | [-4.48, +0.00] |
| sparc | gated | -1.49 | [-4.55, +0.00] |
| cosql | hybrid | +1.27 | [-2.70, +5.63] |
| cosql | gated | +0.00 | [-3.80, +3.61] |

## 混合方案的提交翻转

| 数据 | 库 | 对话 | 轮次（从 1 起） | TS 变化 |
|---|---|---|---:|---|
| sparc | gymnast | 156 | 2 | 1 → 0 |
| cosql | csu_1 | 209 | 2 | 1 → 0 |
| cosql | wine_1 | 272 | 2 | 0 → 1 |
| cosql | protein_institute | 343 | 3 | 0 → 1 |
