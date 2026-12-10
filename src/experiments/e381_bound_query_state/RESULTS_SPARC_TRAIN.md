# e381 sparc train：冻结选择代理（非 dev）

## normal

|方式|QM-EM|QM-TS|QM-EX|IM-EM|IM-TS|IM-EX|
|---|---:|---:|---:|---:|---:|---:|
|原七链|65.8556|74.5337|78.9943|44.2857|54.0476|61.1905|
|p6_control 单链|57.2587|69.9919|76.7234|35.0000|47.8571|57.6190|
|rewrite2 单链|22.3844|32.6034|36.1719|3.5714|8.8095|9.7619|
|bound_first 单链|41.3625|54.6634|61.6383|12.1429|22.3810|26.1905|
|bound_state 单链|25.3852|37.2263|40.7137|5.0000|11.1905|13.0952|
|p6_control_add8|66.0178|74.8581|79.3187|44.7619|55.0000|62.3810|
|rewrite2_add8|65.8556|74.5337|78.9943|45.0000|54.2857|61.6667|
|bound_first_add8|66.1800|75.0203|79.4809|45.0000|54.7619|62.1429|
|bound_state_add8|65.8556|74.5337|78.9132|44.2857|54.0476|61.1905|

覆盖与相关性：{"p6_control": {"new_covered_turns": 1, "mean_error_phi": 0.6550478606440934, "mean_wrong_same_given_both_wrong_pct": 63.055783162343495}, "rewrite2": {"new_covered_turns": 3, "mean_error_phi": 0.2566496573778231, "mean_wrong_same_given_both_wrong_pct": 26.346831157237975}, "bound_first": {"new_covered_turns": 5, "mean_error_phi": 0.4156344145262128, "mean_wrong_same_given_both_wrong_pct": 50.773567976894874}, "bound_state": {"new_covered_turns": 3, "mean_error_phi": 0.3116221549494192, "mean_wrong_same_given_both_wrong_pct": 31.473191513704077}}


首轮/追问分层与联合替换：{"normal": {"p6_control_add8": {"first": {"turns": 420, "correct": 355, "turn_wins": 1, "turn_losses": 2}, "follow": {"turns": 813, "correct": 568, "turn_wins": 8, "turn_losses": 3}}, "rewrite2_add8": {"first": {"turns": 420, "correct": 356, "turn_wins": 0, "turn_losses": 0}, "follow": {"turns": 813, "correct": 563, "turn_wins": 3, "turn_losses": 3}}, "bound_first_add8": {"first": {"turns": 420, "correct": 355, "turn_wins": 0, "turn_losses": 1}, "follow": {"turns": 813, "correct": 570, "turn_wins": 10, "turn_losses": 3}}, "bound_state_add8": {"first": {"turns": 420, "correct": 355, "turn_wins": 0, "turn_losses": 1}, "follow": {"turns": 813, "correct": 564, "turn_wins": 2, "turn_losses": 1}}}}
{"bound_state": {"pass_gate": false, "checks": {"no_ts_ex_regression": false, "higher_pool_im": false, "novel_first_answer": false, "selected_novel_answer": false}}}
