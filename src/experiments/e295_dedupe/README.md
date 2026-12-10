# e295 用户第 3 点:DISTINCT 与官方评测的重数问题(零 GPU)
- 官方评测执行比对前对 pred 与 gold 都调用 `remove_distinct`(删掉所有 distinct 词,连 COUNT(DISTINCT x) 也变成 COUNT(x));EM 设 `DISABLE_DISTINCT = True`。
  ⇒ **生成时写不写 DISTINCT 对 EX / TS / EM 都没有影响**。
- 重数问题的真正来源:我们用 DISTINCT 去重会被抹掉,gold 用集合运算 / GROUP BY 去重不会。
- J5(`j5.py`):提交里外层 SELECT DISTINCT 改写为评测抹不掉的 GROUP BY:
| 划分 | 可改写 | gold 集合运算 | gold GROUP BY | gold 只有 DISTINCT | gold 不去重 | 合计 TS 改对/改错 |
|---|---|---|---|---|---|---|
| train | 95 | 3/0 | 1/0 | 0/40 | 0/32 | 4/72 |
| dev | 90 | 2/0 | 1/0 | 0/30 | 0/33 | 3/63 |
gold 绝大多数依赖被抹掉的 DISTINCT 或本就不去重 ⇒ 不改写。剩下的重数错误来自 gold 用集合运算而我们用 IN / NOT IN,其选择线索预测不了(e281)。
