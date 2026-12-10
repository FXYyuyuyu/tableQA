# e376 sparc train：冻结选择代理（非 dev）

## normal

|方式|QM-EM|QM-TS|QM-EX|IM-EM|IM-TS|IM-EX|
|---|---:|---:|---:|---:|---:|---:|
|原七链|65.8556|74.5337|78.9943|44.2857|54.0476|61.1905|
|lex_control 单链|57.2587|69.9919|76.7234|35.0000|47.8571|57.6190|
|semantic_rw 单链|56.5288|69.0998|76.8045|34.5238|46.6667|57.6190|
|lex_control_add8|66.0178|74.8581|79.3187|44.7619|55.0000|62.3810|
|lex_control_replace3|65.5312|74.3715|79.3187|43.3333|54.2857|62.3810|
|semantic_rw_add8|65.8556|74.5337|78.9132|44.5238|54.2857|61.6667|
|semantic_rw_replace3|65.1257|73.9659|78.8321|43.8095|54.5238|62.3810|

覆盖与相关性：{"lex_control": {"new_covered_turns": 1, "mean_error_phi": 0.6550478606440934, "mean_wrong_same_given_both_wrong_pct": 63.055783162343495}, "semantic_rw": {"new_covered_turns": 6, "mean_error_phi": 0.6260391219899618, "mean_wrong_same_given_both_wrong_pct": 62.13943885869923}}

{"semantic_rw": {"pass_gate": false, "datasets": {"sparc": false}}}
