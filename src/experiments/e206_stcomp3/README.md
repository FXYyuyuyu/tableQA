# e206 状态编译 v3:显式连接 + 别名 / 自连接(用户第 2 点)
预注册 `PREREG.md`。编译器 `mtsql/gen/state_compile3.py`;程式 `gen_mode: stcomp3`。
**编译器 bug(已修)**:单表带别名时 FROM 漏写 AS 别名 → 原 train 运行 600 轮 "no such column"(单链 27.2%)。各轮输入是上一轮 STATE(不是 SQL),
故用 `recompile.py` 从已存 STATE 离线重编译 → `src/runs/e206_stcomp3_fix`(800 轮 SQL 改变,编译失败 34)。
## train(`train_eval_fix.log`、`vote_metrics_fix.log`)
单链 **73.6**(v1 70.2,+3.4:显式连接有效);与池相同率 68.8–69.9%(v1 66.5%)——变强后向池子靠拢。
作池成员:换 e005 16/12、只破平票 8/7、全对数几率 15/10、全对数几率 + A5i 23/10(70%,有 −3 折)⇒ 无配置过门,不上 dev。
