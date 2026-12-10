# e497 选择端共享与公共历史写回

逐对话回放 e422 基准及 e496 当轮组件核验。每格为相对七链的 QM 赢/输 · IM 赢/输；含 minus 的行使用指定配对对照。读取原七槽预测及既有 TS 评分，未重新生成。

| 规则 | SParC 训练 | CoSQL 训练 | SParC dev | CoSQL dev |
|---|---|---|---|---|
| seed | 2/2 · 0/1 | 2/2 · 2/1 | 2/2 · 2/1 | 2/0 · 1/0 |
| operators | 2/4 · 0/1 | 1/18 · 1/7 | 2/5 · 2/3 | 2/7 · 1/2 |
| frozen | 2/4 · 0/1 | 2/18 · 2/7 | 3/6 · 3/3 | 4/7 · 2/2 |
| rolling | 2/4 · 0/1 | 2/18 · 2/7 | 3/6 · 3/3 | 4/7 · 2/2 |
| carry_fixed | 2/2 · 0/1 | 3/2 · 3/1 | 3/3 · 3/1 | 4/0 · 2/0 |
| carry_rolling | 2/2 · 0/1 | 3/2 · 3/1 | 3/3 · 3/1 | 4/0 · 2/0 |
| carry_alone | 0/0 · 0/0 | 1/0 · 1/0 | 1/1 · 1/0 | 2/0 · 1/0 |
| grounded | 2/2 · 0/1 | 3/2 · 3/1 | 3/2 · 3/1 | 4/0 · 2/0 |
| operators minus seed | 0/2 · 0/0 | 0/17 · 0/7 | 0/3 · 0/2 | 0/7 · 0/2 |
| frozen minus operators | 0/0 · 0/0 | 1/0 · 1/0 | 1/1 · 1/0 | 2/0 · 1/0 |
| rolling minus frozen | 0/0 · 0/0 | 0/0 · 0/0 | 0/0 · 0/0 | 0/0 · 0/0 |
| carry_rolling minus seed | 0/0 · 0/0 | 1/0 · 1/0 | 1/1 · 1/0 | 2/0 · 1/0 |
| carry_rolling minus carry_fixed | 0/0 · 0/0 | 0/0 · 0/0 | 0/0 · 0/0 | 0/0 · 0/0 |
| grounded minus seed | 0/0 · 0/0 | 1/0 · 1/0 | 1/0 · 1/0 | 2/0 · 1/0 |

seed 为 e496 当轮组件多数。operators 在此基础上检查显式聚合、排序、截断与逐实体分组。carry_alone 单独使用跨轮谓词，carry_fixed 和 carry_rolling 分别在 seed 上读取基线或本策略的上一提交。frozen / rolling 同时启用操作词和谓词。grounded 额外要求继承的数字在先前问句出现，源自检查 SParC dev 59 后的探索。

有回指且上一提交和当前 SQL 可解析为简单 SELECT 时，提取带字面量的前轮筛选项，要求至少两个当前槽支持。当前提交缺失、所有合格候选在原库落入唯一结果簇且至少两槽支持才切换。候选池保持固定，按对话重置公共历史。

carry_rolling 相比 carry_fixed，在训练 SParC、CoSQL 及 dev SParC、CoSQL 分别有 6、8、5、4 个后续轮读到了改变的历史 SQL。四组均未因此改变下一提交。

逐轮事件及槽号在各 split JSON 的 changes 中。两种 SQL 在原库结果相同仍可能存在 TS 差异。所有 dev 结果均属重复使用的开发集，grounded 还使用了本次 dev 误伤设计，不能视为独立确认。

