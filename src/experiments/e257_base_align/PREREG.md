# e257 基线对齐(用户:各模型用同一套方法;先让裸模型与 Rose-SQL 达到同样起点;解码温度 0)—— 写于运行前(2026-10-18)
Rose-SQL 论文:"all compared reasoning backbones are evaluated under the same decoding and prompting protocol";greedy、temperature 0(我们已是 0);
基线(Table 1/2 的 Base 行)= "prompted with three random examples under standard CoT reasoning"。
本实验实现同一基线协议:纯文本 + 任务说明 + 3 段固定种子随机 train 对话示例(各带自己库的 schema、逐轮问句与 gold SQL)+ 思考开启(Qwen3 think;gpt-oss 默认 medium)。
种子 0 为主,种子 1 看抽样波动;对照零样本裸基线(e123/e256 bare)。在 gpt-oss-20b / Qwen3-8B / Qwen3-4B 上同协议各跑一次,对 Rose 各基线行:
8B 53.12/66.99/61.68/26.78/41.94/35.31;4B 54.11/66.00/58.27/28.67/40.28/31.04;gpt-oss 60.10/73.50/66.80/33.20/50.80/36.50(QM-EM/EX/TS,IM-EM/EX/TS)。
另报:官方 EM 解析失败率(表别名缺 AS 等,只影响 EM)。

## 补充(运行前):oss3 = oss2 配置 + gpt-oss 非思考链改为跳过 analysis 通道(OSS_NOTHINK=final),其余不变;对 Rose gpt-oss 行与 oss2 报六指标。
