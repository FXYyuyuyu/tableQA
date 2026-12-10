# e379 sparc train：冻结选择代理（非 dev）

## normal

|方式|QM-EM|QM-TS|QM-EX|IM-EM|IM-TS|IM-EX|
|---|---:|---:|---:|---:|---:|---:|
|原七链|65.8556|74.5337|78.9943|44.2857|54.0476|61.1905|
|p0_control 单链|62.8548|70.2352|74.8581|38.8095|46.4286|54.0476|
|p0_first 单链|61.5572|69.5864|74.2092|37.8571|47.1429|53.5714|
|p6_control 单链|57.2587|69.9919|76.7234|35.0000|47.8571|57.6190|
|p6_first 单链|57.4209|69.7486|76.2368|35.2381|47.8571|56.9048|
|p0_control_add8|66.2612|74.2092|78.7510|43.8095|52.8571|60.2381|
|p0_first_add8|65.7745|74.2092|78.7510|43.3333|53.0952|60.7143|
|p6_control_add8|66.0178|74.8581|79.3187|44.7619|55.0000|62.3810|
|p6_first_add8|66.3423|75.1014|79.6431|45.2381|55.2381|62.8571|
|joint_control|65.4501|74.2092|78.8321|43.8095|53.5714|60.9524|
|p0_only|64.8013|73.4793|78.1022|43.5714|53.0952|60.4762|
|p6_only|65.6123|74.3715|79.1565|43.5714|53.5714|61.4286|
|joint_first|65.2068|73.8037|78.5888|43.3333|53.0952|60.7143|
|submit_only|65.2068|74.2903|78.9132|43.3333|53.5714|60.9524|

覆盖与相关性：{"p0_control": {"new_covered_turns": 3, "mean_error_phi": 0.6426577072028555, "mean_wrong_same_given_both_wrong_pct": 61.74871714343703}, "p0_first": {"new_covered_turns": 4, "mean_error_phi": 0.6258281761328176, "mean_wrong_same_given_both_wrong_pct": 60.02272274189697}, "p6_control": {"new_covered_turns": 1, "mean_error_phi": 0.6550478606440934, "mean_wrong_same_given_both_wrong_pct": 63.055783162343495}, "p6_first": {"new_covered_turns": 1, "mean_error_phi": 0.6354213264389025, "mean_wrong_same_given_both_wrong_pct": 59.30540322341614}}


首轮/追问分层与联合替换：{"normal": {"joint_control": {"first": {"n": 420, "qm_ts": 84.52380952380952, "oracle_ts": 90.95238095238095, "new_covered": 1, "new_covered_selected": 0, "lost_coverage": 0}, "follow": {"n": 813, "qm_ts": 68.88068880688807, "oracle_ts": 83.39483394833948, "new_covered": 3, "new_covered_selected": 0, "lost_coverage": 2}}, "p0_only": {"first": {"n": 420, "qm_ts": 84.28571428571429, "oracle_ts": 90.23809523809524, "new_covered": 2, "new_covered_selected": 0, "lost_coverage": 4}, "follow": {"n": 813, "qm_ts": 67.89667896678966, "oracle_ts": 83.14883148831488, "new_covered": 3, "new_covered_selected": 0, "lost_coverage": 4}}, "p6_only": {"first": {"n": 420, "qm_ts": 84.52380952380952, "oracle_ts": 90.95238095238095, "new_covered": 1, "new_covered_selected": 0, "lost_coverage": 0}, "follow": {"n": 813, "qm_ts": 69.12669126691267, "oracle_ts": 83.27183271832719, "new_covered": 3, "new_covered_selected": 0, "lost_coverage": 3}}, "joint_first": {"first": {"n": 420, "qm_ts": 84.76190476190476, "oracle_ts": 90.23809523809524, "new_covered": 2, "new_covered_selected": 0, "lost_coverage": 4}, "follow": {"n": 813, "qm_ts": 68.14268142681426, "oracle_ts": 82.65682656826569, "new_covered": 3, "new_covered_selected": 0, "lost_coverage": 8}}, "submit_only": {"first": {"n": 420, "qm_ts": 84.76190476190476, "oracle_ts": 90.23809523809524, "new_covered": 2, "new_covered_selected": 0, "lost_coverage": 4}, "follow": {"n": 813, "qm_ts": 68.88068880688807, "oracle_ts": 83.39483394833948, "new_covered": 3, "new_covered_selected": 0, "lost_coverage": 2}}}}
{"joint_first": {"pass_gate": false, "datasets": {"sparc": false}}}
