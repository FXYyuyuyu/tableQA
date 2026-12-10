# e387 SParC train 完整自历史：冻结选择代理

420段1233轮；单链与实际add8六指标。无CoSQL/dev运行。

|方式|QM-EM|QM-TS|QM-EX|IM-EM|IM-TS|IM-EX|
|---|---:|---:|---:|---:|---:|---:|
|七链基线|65.8556|74.6959|79.1565|44.2857|54.2857|61.4286|
|role_replay 单链|56.6099|69.5864|76.7234|33.3333|47.1429|56.9048|
|role_only 单链|56.4477|69.5053|76.7234|33.3333|46.9048|56.9048|
|role_contract 单链|56.6099|69.5864|76.8045|33.3333|47.1429|56.9048|
|role_replay_add8|66.5856|75.4258|80.0487|45.7143|55.9524|63.3333|
|role_only_add8|66.5045|75.3447|79.9676|45.4762|55.7143|63.0952|
|role_contract_add8|66.5045|75.3447|79.9676|45.4762|55.7143|63.0952|
|复制P6|66.0989|75.1014|79.5620|45.0000|55.4762|62.8571|

新增覆盖与实际入选：{"role_replay": {"new_covered": [{"did": "381", "tid": 2, "db": "music_1", "sql": "SELECT files.duration, files.file_size, files.formats FROM song JOIN files ON song.f_id = files.f_id WHERE song.genre_is = 'pop' ORDER BY song.song_name"}, {"did": "398", "tid": 4, "db": "body_builder", "sql": "SELECT T2.Birth_Date, T2.Birth_Place FROM body_builder AS T1 JOIN people AS T2 ON T1.People_ID = T2.People_ID ORDER BY T1.Total DESC LIMIT 1"}], "selected": []}, "role_only": {"new_covered": [{"did": "381", "tid": 2, "db": "music_1", "sql": "SELECT files.duration, files.file_size, files.formats FROM song JOIN files ON song.f_id = files.f_id WHERE song.genre_is = 'pop' ORDER BY song.song_name"}, {"did": "398", "tid": 4, "db": "body_builder", "sql": "SELECT T2.Birth_Date, T2.Birth_Place FROM body_builder AS T1 JOIN people AS T2 ON T1.People_ID = T2.People_ID ORDER BY T1.Total DESC LIMIT 1"}], "selected": []}, "role_contract": {"new_covered": [{"did": "381", "tid": 2, "db": "music_1", "sql": "SELECT files.duration, files.file_size, files.formats FROM song JOIN files ON song.f_id = files.f_id WHERE song.genre_is = 'pop' ORDER BY song.song_name"}, {"did": "398", "tid": 4, "db": "body_builder", "sql": "SELECT T2.Birth_Date, T2.Birth_Place FROM body_builder AS T1 JOIN people AS T2 ON T1.People_ID = T2.People_ID ORDER BY T1.Total DESC LIMIT 1"}], "selected": []}}

主门：{"role_contract": {"pass_gate": false, "checks": {"no_ts_ex_regression": false, "higher_pool_im": false, "selected_novel_answer": false}}}

正向覆盖即使主门失败也保留为后续研究资源，语义审核前不能当已证实新能力。闭集角色判定、弃权/引用检查与e381五条跟踪见report_sparc.json。
