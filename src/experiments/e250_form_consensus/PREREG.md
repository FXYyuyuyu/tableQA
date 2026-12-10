# e250 严格等价下的写法选择(只为 EM)—— 写于 dev 运行前(2026-10-17)
严格等价 = 与提交答案在原库 + 3 个自造区分小库(e154 fuzz_sig)上结果全同;换写法不改任何执行结果(train 核对 0 轮改变)。
- e250a 写法多数(e154 T2 的严格版):train 76 轮换写,EM 8/9 ⇒ 不进 dev。
- **e250b 链排序**:严格等价成员里取 train 上"结果对时 EM 也对"比例最高的链的写法(e055fp 83.6 > e170 82.3 > compedit 82.0 > e005 80.4 > opfirst 79.4 > plan2 75.6 > chainrw 73.6 > edit 69.8);
  train 41 轮换写,EM 8/2 ⇒ dev 一次。
dev:部署栈原始输出 `pred_e241_X.sql` → e250b → em_rewrite W1/W2/W4/W5/W5B/W6 → 对现部署 `pred_e241_em6.sql`。
接受:TS / EX 六项不降(应为 0 变化)、QM-EM 与 IM-EM 升、EM 赢 > 输。
