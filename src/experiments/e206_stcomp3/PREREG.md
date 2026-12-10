# e206 状态编译 v3(用户第 2 点)—— 写于跑之前(2026-10-10)
编译器 `mtsql/gen/state_compile3.py`:连接路径由模型在状态里显式给出(from 带别名 + joins 条件);支持别名 / 自连接;
未给 from 时退回外键最短路,并对缺外键库按"同名且一侧为主键"补边(仅兜底;flight_2 上兜底会连错列,故提示要求多表必须给 joins)。
程式 `gen_mode: stcomp3`:v2 的分组键 / table.column 规则 + from / joins 说明 + 自连接示例。单元测试:自连接(employees / Highschooler 双别名)、flight_2 显式连接均正确。冒烟 16 轮编译失败 0。
**train 门**:作 e203 加权投票的成员(只破平票 / 对数几率)与 T1 第 9 条,精度 ≥71%、净 ≥ +3、无负折;另报单链、同错率、相对 v1 在 e201 dev 失败的三类(缺外键 / 自连接 / for each)上的 train 对应轮表现。
