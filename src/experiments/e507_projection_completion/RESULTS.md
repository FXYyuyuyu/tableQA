# e507 同族 Qwen 生成流程配对实验

按训练镜像选择的配置为 保留原七槽。每个面板 32 个独立对话前缀，每段一轮。逐轮和整段均为赢/输。详见 PROTOCOL.md。

| 面板 | 上轮 SQL | 当轮草稿 | 单槽正确 | 新覆盖/原池全错 | 对七槽多数票 QM · IM | 对 e498 QM · IM | 直接提交接收槽对 e498（探索）|
|---|---|---|---:|---:|---|---|---|
| train sparc | sql | direct | 17/32 | 0/5 | 0/2 · 0/2 | 1/2 · 1/2 | 3/7 · 2/5 |
| train sparc | sql | draft | 22/32 | 0/5 | 0/1 · 0/1 | 0/0 · 0/0 | 1/0 · 0/0 |
| train sparc | sql | hole | 18/32 | 0/5 | 1/1 · 1/1 | 1/0 · 1/0 | 1/4 · 1/2 |
| train sparc | questions | direct | 14/32 | 0/5 | 0/1 · 0/1 | 1/1 · 1/1 | 2/9 · 2/7 |
| train sparc | questions | draft | 20/32 | 0/5 | 0/1 · 0/1 | 0/0 · 0/0 | 0/1 · 0/0 |
| train sparc | questions | hole | 19/32 | 0/5 | 0/0 · 0/0 | 1/0 · 1/0 | 2/4 · 2/2 |
| train cosql | sql | direct | 16/32 | 0/3 | 0/2 · 0/2 | 0/4 · 0/2 | 0/10 · 0/5 |
| train cosql | sql | draft | 21/32 | 0/3 | 0/2 · 0/2 | 0/4 · 0/2 | 0/5 · 0/3 |
| train cosql | sql | hole | 19/32 | 0/3 | 0/2 · 0/2 | 0/4 · 0/2 | 0/7 · 0/3 |
| train cosql | questions | direct | 13/32 | 0/3 | 1/2 · 0/2 | 0/3 · 0/2 | 0/13 · 0/7 |
| train cosql | questions | draft | 22/32 | 0/3 | 0/2 · 0/2 | 0/4 · 0/2 | 0/4 · 0/2 |
| train cosql | questions | hole | 19/32 | 0/3 | 0/2 · 0/2 | 0/4 · 0/2 | 0/7 · 0/3 |
| dev sparc | sql | direct | 13/32 | 0/2 | 1/1 · 0/1 | 1/3 · 1/2 | 3/13 · 3/10 |
| dev sparc | sql | draft | 20/32 | 0/2 | 1/1 · 0/1 | 1/3 · 1/2 | 2/5 · 2/3 |
| dev sparc | sql | hole | 19/32 | 0/2 | 1/1 · 0/1 | 1/3 · 1/2 | 3/7 · 3/5 |
| dev sparc | questions | direct | 3/32 | 0/2 | 1/2 · 0/2 | 0/3 · 0/2 | 0/20 · 0/16 |
| dev sparc | questions | draft | 15/32 | 0/2 | 1/2 · 0/2 | 0/3 · 0/2 | 0/8 · 0/6 |
| dev sparc | questions | hole | 17/32 | 0/2 | 1/1 · 0/1 | 1/3 · 1/2 | 3/9 · 3/6 |
| dev cosql | sql | direct | 13/32 | 0/6 | 0/0 · 0/0 | 0/0 · 0/0 | 0/6 · 0/5 |
| dev cosql | sql | draft | 18/32 | 0/6 | 0/0 · 0/0 | 0/0 · 0/0 | 0/1 · 0/1 |
| dev cosql | sql | hole | 16/32 | 0/6 | 0/0 · 0/0 | 0/0 · 0/0 | 0/3 · 0/2 |
| dev cosql | questions | direct | 8/32 | 0/6 | 0/0 · 0/0 | 0/0 · 0/0 | 1/12 · 0/9 |
| dev cosql | questions | draft | 16/32 | 0/6 | 0/0 · 0/0 | 0/0 · 0/0 | 0/3 · 0/3 |
| dev cosql | questions | hole | 17/32 | 0/6 | 0/0 · 0/0 | 0/0 · 0/0 | 1/3 · 0/3 |

## 原配置在 32 个触发轮内的正确数

| 面板 | P4 | 七槽多数票 | e498 |
|---|---:|---:|---:|
| train sparc | 20 | 22 | 21 |
| train cosql | 23 | 24 | 26 |
| dev sparc | 19 | 21 | 23 |
| dev cosql | 17 | 19 | 19 |

## 六槽多数票相对七槽多数票

| 面板 | QM · IM |
|---|---|
| train sparc | 0/1 · 0/1 |
| train cosql | 0/2 · 0/2 |
| dev sparc | 1/1 · 0/1 |
| dev cosql | 0/0 · 0/0 |

## 投影补全的单槽配对效应

| 面板 | 历史 | 对照 | 赢/输 |
|---|---|---|---|
| train sparc | sql | hole 对 direct | 3/2 |
| train sparc | sql | hole 对 draft | 1/5 |
| train sparc | questions | hole 对 direct | 6/1 |
| train sparc | questions | hole 对 draft | 2/3 |
| train cosql | sql | hole 对 direct | 3/0 |
| train cosql | sql | hole 对 draft | 0/2 |
| train cosql | questions | hole 对 direct | 7/1 |
| train cosql | questions | hole 对 draft | 0/3 |
| dev sparc | sql | hole 对 direct | 8/2 |
| dev sparc | sql | hole 对 draft | 1/2 |
| dev sparc | questions | hole 对 direct | 14/0 |
| dev sparc | questions | hole 对 draft | 5/3 |
| dev cosql | sql | hole 对 direct | 3/0 |
| dev cosql | sql | hole 对 draft | 0/2 |
| dev cosql | questions | hole 对 direct | 9/0 |
| dev cosql | questions | hole 对 draft | 2/1 |

## 接收槽相对六槽供体本身的单槽 TS 赢/输

| 面板 | 历史 | 配置 | 赢/输 |
|---|---|---|---|
| train sparc | sql | direct | 3/7 |
| train sparc | sql | draft | 1/0 |
| train sparc | sql | hole | 1/4 |
| train sparc | questions | direct | 2/9 |
| train sparc | questions | draft | 0/1 |
| train sparc | questions | hole | 2/4 |
| train cosql | sql | direct | 0/6 |
| train cosql | sql | draft | 0/1 |
| train cosql | sql | hole | 0/3 |
| train cosql | questions | direct | 1/10 |
| train cosql | questions | draft | 0/0 |
| train cosql | questions | hole | 0/3 |
| dev sparc | sql | direct | 3/11 |
| dev sparc | sql | draft | 2/3 |
| dev sparc | sql | hole | 3/5 |
| dev sparc | questions | direct | 0/18 |
| dev sparc | questions | draft | 0/6 |
| dev sparc | questions | hole | 3/7 |
| dev cosql | sql | direct | 0/6 |
| dev cosql | sql | draft | 0/1 |
| dev cosql | sql | hole | 0/3 |
| dev cosql | questions | direct | 1/12 |
| dev cosql | questions | draft | 0/3 |
| dev cosql | questions | hole | 1/3 |
