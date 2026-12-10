# e378 sparc train：冻结选择代理（非 dev）

## normal

|方式|QM-EM|QM-TS|QM-EX|IM-EM|IM-TS|IM-EX|
|---|---:|---:|---:|---:|---:|---:|
|原七链|65.8556|74.5337|78.9943|44.2857|54.0476|61.1905|
|lex_control 单链|57.2587|69.9919|76.7234|35.0000|47.8571|57.6190|
|history_only 单链|56.6099|68.0454|75.1014|34.2857|46.4286|55.4762|
|scope_only 单链|55.6367|68.3698|75.3447|33.5714|46.6667|55.9524|
|scope_history 单链|55.6367|68.5320|75.8313|32.3810|46.1905|56.1905|
|lex_control_add8|66.0178|74.8581|79.3187|44.7619|55.0000|62.3810|
|history_only_add8|66.0178|74.6959|79.2376|45.0000|55.0000|62.3810|
|scope_only_add8|65.9367|74.8581|79.3187|44.5238|54.7619|62.3810|
|scope_history_add8|66.2612|74.9392|79.3998|45.2381|55.0000|62.3810|

覆盖与相关性：{"lex_control": {"new_covered_turns": 1, "mean_error_phi": 0.6550478606440934, "mean_wrong_same_given_both_wrong_pct": 63.055783162343495}, "history_only": {"new_covered_turns": 4, "mean_error_phi": 0.6338163664809445, "mean_wrong_same_given_both_wrong_pct": 59.82670658912783}, "scope_only": {"new_covered_turns": 0, "mean_error_phi": 0.6382816237869511, "mean_wrong_same_given_both_wrong_pct": 58.56300498407992}, "scope_history": {"new_covered_turns": 3, "mean_error_phi": 0.6342471367621264, "mean_wrong_same_given_both_wrong_pct": 61.648032879044244}}

{"history_only": {"pass_gate": false, "datasets": {"sparc": false}}, "scope_only": {"pass_gate": false, "datasets": {"sparc": false}}, "scope_history": {"pass_gate": false, "datasets": {"sparc": false}}}
