# e251 投影规则校准 / SELECT * 习惯(train 设计)
- 六行程式 PROJECTION 四条规则与 gold(`rule_j5.log`):e055fp 投影错误里"模型守规则而 gold 不守 / 模型违规而 gold 守"每条规则只有个位数到十几轮 ⇒ 改规则作用面小。
- SELECT * 习惯(`star_j5.log`):池答案两划分都少写 *(train 漏 32 / 误 16;dev 漏 47 / 误 15);首轮 gold * train 19.2% / dev 24.2%(`split_convention.log`)。
- S* 改写(实体问句 + SELECT 单个名称/主键列 → *,`star_rule_train.log`):只首轮 1/1、首轮+追问 4/9 ⇒ train 上习惯不成立,不进 dev。
