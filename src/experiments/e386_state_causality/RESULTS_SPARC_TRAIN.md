# e386 SParC train 完整自历史：冻结选择代理

420段1233轮；单链与实际add8六指标。无CoSQL/dev运行。

|方式|QM-EM|QM-TS|QM-EX|IM-EM|IM-TS|IM-EX|
|---|---:|---:|---:|---:|---:|---:|
|七链基线|65.8556|74.6959|79.1565|44.2857|54.2857|61.4286|
|combined_replay 单链|56.7721|69.3431|75.8313|33.0952|45.7143|55.4762|
|no_hash 单链|56.7721|69.3431|76.4801|33.3333|46.6667|56.4286|
|wrapper 单链|54.7445|68.6942|75.3447|31.9048|45.9524|55.4762|
|role_links 单链|56.6099|69.5864|76.7234|33.3333|47.1429|56.9048|
|combined_replay_add8|66.5045|75.3447|79.8865|45.7143|55.7143|63.3333|
|no_hash_add8|66.5045|75.3447|79.9676|45.4762|55.7143|63.0952|
|wrapper_add8|66.2612|75.3447|79.7242|45.0000|55.4762|62.6190|
|role_links_add8|66.5856|75.4258|80.0487|45.7143|55.9524|63.3333|
|复制P6|66.0989|75.1014|79.5620|45.0000|55.4762|62.8571|

新增覆盖与实际入选：{"combined_replay": {"new_covered": [{"did": "309", "tid": 1, "db": "voter_2", "sql": "SELECT COUNT(*) FROM Student JOIN Voting_record ON Student.StuID = Voting_record.Secretary_Vote WHERE Student.Sex = 'F'"}, {"did": "309", "tid": 3, "db": "voter_2", "sql": "SELECT AVG(Student.Age) FROM Student JOIN Voting_record ON Student.StuID = Voting_record.Secretary_Vote WHERE Student.Sex = 'F' AND Voting_record.Election_Cycle = 'Spring'"}], "selected": []}, "no_hash": {"new_covered": [{"did": "381", "tid": 2, "db": "music_1", "sql": "SELECT files.duration, files.file_size, files.formats FROM song JOIN files ON song.f_id = files.f_id WHERE song.genre_is = 'pop' ORDER BY song.song_name"}, {"did": "398", "tid": 4, "db": "body_builder", "sql": "SELECT T2.Birth_Date, T2.Birth_Place FROM body_builder AS T1 JOIN people AS T2 ON T1.People_ID = T2.People_ID ORDER BY T1.Total DESC LIMIT 1"}], "selected": []}, "wrapper": {"new_covered": [{"did": "118", "tid": 3, "db": "wine_1", "sql": "SELECT MAX(Price) AS MaxPrice, MAX(Score) AS MaxScore FROM wine WHERE Appelation = 'St. Helena'"}, {"did": "314", "tid": 3, "db": "movie_1", "sql": "SELECT Reviewer.name, Movie.title, Rating.stars FROM Movie JOIN Rating ON Movie.mID = Rating.mID JOIN Reviewer ON Rating.rID = Reviewer.rID WHERE Reviewer.name = Movie.director"}, {"did": "391", "tid": 1, "db": "local_govt_in_alabama", "sql": "SELECT COUNT(*) FROM Events JOIN Participants_in_Events ON Events.Event_ID = Participants_in_Events.Event_ID WHERE Participants_in_Events.Participant_ID = 66"}], "selected": []}, "role_links": {"new_covered": [{"did": "381", "tid": 2, "db": "music_1", "sql": "SELECT files.duration, files.file_size, files.formats FROM song JOIN files ON song.f_id = files.f_id WHERE song.genre_is = 'pop' ORDER BY song.song_name"}, {"did": "398", "tid": 4, "db": "body_builder", "sql": "SELECT T2.Birth_Date, T2.Birth_Place FROM body_builder AS T1 JOIN people AS T2 ON T1.People_ID = T2.People_ID ORDER BY T1.Total DESC LIMIT 1"}], "selected": []}}

主门：{"role_links": {"pass_gate": false, "checks": {"no_ts_ex_regression": true, "higher_pool_im": true, "selected_novel_answer": false}}}

正向覆盖即使主门失败也保留为后续研究资源，语义审核前不能当已证实新能力。内容消融、角色候选与e381五条跟踪见report_sparc.json。
