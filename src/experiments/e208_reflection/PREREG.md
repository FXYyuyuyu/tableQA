# e208 失败反思经验库(用户第 2 点)—— 写于跑经验链之前(2026-10-10)
经验库 `bank.jsonl`(`build_bank.py`):train 镜像集 T1 池至少一条链答错的 717 轮,Qwen3-8B(think)读 schema、上下文(此前问句 + 此前正确 SQL)、出错链推理与错误 SQL、正确 SQL,
写 MISTAKE / CAUSE / LESSON(通用、不含本库表列名;标注习惯须写成规则)/ STEPS;659 条有效。
经验链 = e170 链(`e170_shapefirst_vhfollow`)+ `lesson_bank`(当前轮按"上一问 + 本问"词元 Jaccard 检索 3 条他库失败轮的 错误 / 教训 / 正确 SQL;train 同库排除)。J7:只多出经验段(`preview.py`)。
**train 门**:经验链替换 T1 池中 e170 槽(不增槽、不改票权)——对 T1 改对 / 改错 精度 ≥71%、净 ≥ +3、库 5 折无负折;并报单链(对 e170)、同错率、在 e198 错误类(投影 / 取值 / 继承)上的改对。
**dev**:过门后,用 train 全部 659 条经验(dev 库与 train 不交)跑 dev 经验链,完整栈一次。
注:经验库与评估同在 train 镜像集(按库排除),相当于按库交叉验证;dev 无此问题。
