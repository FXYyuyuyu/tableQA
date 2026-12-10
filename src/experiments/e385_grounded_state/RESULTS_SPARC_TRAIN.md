# e385 SParC train 完整自历史：冻结选择代理

420段1233轮；单链与实际add8六指标。无CoSQL/dev运行。

|方式|QM-EM|QM-TS|QM-EX|IM-EM|IM-TS|IM-EX|
|---|---:|---:|---:|---:|---:|---:|
|七链基线|65.8556|74.6959|79.1565|44.2857|54.2857|61.4286|
|control 单链|57.2587|70.1541|76.8856|35.0000|48.0952|57.8571|
|example 单链|57.4209|69.9108|76.3990|35.2381|48.0952|57.1429|
|state 单链|57.0965|69.5864|76.2368|34.7619|48.3333|57.8571|
|combined 单链|56.7721|69.3431|75.8313|33.0952|45.7143|55.4762|
|control_add8|66.0178|75.0203|79.4809|44.7619|55.2381|62.6190|
|example_add8|66.3423|75.2636|79.8054|45.2381|55.4762|63.0952|
|state_add8|66.0178|75.0203|79.4809|44.7619|55.2381|62.6190|
|combined_add8|66.5045|75.3447|79.8865|45.7143|55.7143|63.3333|
|复制P6|66.0989|75.1014|79.5620|45.0000|55.4762|62.8571|

新增覆盖与实际入选：{"control": {"new_covered": [{"did": "381", "tid": 2, "db": "music_1", "sql": "SELECT T2.duration, T2.file_size, T2.formats FROM song AS T1 JOIN files AS T2 ON T1.f_id = T2.f_id WHERE T1.genre_is = 'pop' ORDER BY T1.song_name"}], "selected": []}, "example": {"new_covered": [{"did": "40", "tid": 1, "db": "inn_1", "sql": "SELECT * FROM Rooms WHERE bedType = 'King' GROUP BY decor"}], "selected": []}, "state": {"new_covered": [{"did": "40", "tid": 1, "db": "inn_1", "sql": "SELECT * FROM Rooms WHERE bedType = 'King' GROUP BY decor"}, {"did": "62", "tid": 1, "db": "hr_1", "sql": "SELECT JOB_ID FROM job_history WHERE (END_DATE - START_DATE) > 300 GROUP BY JOB_ID HAVING COUNT(*) > 1"}, {"did": "309", "tid": 1, "db": "voter_2", "sql": "SELECT COUNT(*) FROM Student JOIN Voting_record ON Student.StuID = Voting_record.Secretary_Vote WHERE Student.Sex = 'F'"}, {"did": "309", "tid": 3, "db": "voter_2", "sql": "SELECT AVG(Student.Age) FROM Student JOIN Voting_record ON Student.StuID = Voting_record.Secretary_Vote WHERE Student.Sex = 'F' AND Voting_record.Election_Cycle = 'Spring'"}, {"did": "381", "tid": 2, "db": "music_1", "sql": "SELECT files.duration, files.file_size, files.formats FROM song JOIN files ON song.f_id = files.f_id WHERE song.genre_is = 'pop' ORDER BY song.song_name"}], "selected": []}, "combined": {"new_covered": [{"did": "309", "tid": 1, "db": "voter_2", "sql": "SELECT COUNT(*) FROM Student JOIN Voting_record ON Student.StuID = Voting_record.Secretary_Vote WHERE Student.Sex = 'F'"}, {"did": "309", "tid": 3, "db": "voter_2", "sql": "SELECT AVG(Student.Age) FROM Student JOIN Voting_record ON Student.StuID = Voting_record.Secretary_Vote WHERE Student.Sex = 'F' AND Voting_record.Election_Cycle = 'Spring'"}], "selected": []}}

主门：{"combined": {"pass_gate": false, "checks": {"no_ts_ex_regression": true, "higher_pool_im": true, "selected_novel_answer": false}}}

正向覆盖即使主门失败也保留为后续研究资源，语义审核前不能当已证实新能力。示例×状态分解与e381五条跟踪见report_sparc.json。
