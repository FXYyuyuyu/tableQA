# e264 / e266 首轮结构检索两阶段(DAIL-SQL 骨架 / Rose-SQL Role-State 同构)
预注册 `PREREG.md`;代码:`planning/transition.py::retrieve_first(skel_ref)`、`pipeline/runner.py`(`first_skel_twostage`、`first_skel_mode`)。
J7:无参考 SQL 时提示逐字不变(`../e260_first_prog/j7_e264.log`)。零 GPU 代理见 `../e265_first_gap/demo_proxy.py`。

## train 镜像首轮(420,官方语义,`eval_train.py` / `eval_train.log`;基线 = e260 同引擎)
| 链 | 基线 | e264 骨架 Jaccard(赢/输) | e266 角色同构(赢/输) |
|---|---|---|---|
| e055fp | 84.29 | 84.29(8/8) | 84.05(7/8) |
| e170 | 82.14 | 83.33(9/4) | 83.10(11/7) |
| 池首轮(槽 0/3) | 86.43 | 86.90(3/1) | 86.90(3/1) |
train 改对 9 轮中 5 轮是投影习惯(结构相同的示例带来 `SELECT *`),改错多为重生成换表(`diff_cases.py`)。按放宽的首轮门进 dev。

## dev 首轮(422,TS,`eval_dev.py` / `eval_dev_e264.log`;基线 = e262 同引擎)
| 链 | 基线 | e264(赢/输) | e266(赢/输) |
|---|---|---|---|
| e055fp | 77.73 | 77.01(9/12) | 75.59(9/18) |
| e170 | 76.07 | 75.83(7/8) | 77.25(13/8) |
| 池首轮(槽 0/3) | 79.38 | 79.62(6/5) | 79.15(5/6) |
两划分合计:e264 单链 33/32、池 9/6;e266 单链 40/41、池 8/7 ⇒ 都无可归因增益,不进部署。`diff_dev.py`:dev 上 SQL 改变 79 轮,投影双向翻转(改成 * 而对 / 改成列名或加 Name 列而错),
与 e258 / e259 一致 —— 结构相同的 train 示例带来的是 train 的投影习惯,dev 各库习惯不同。
