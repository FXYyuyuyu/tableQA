#!/usr/bin/env python3
"""把只有脚本口径的几个 27B 池送官方评测器,补齐六指标。

与 e103 `final_report.py` 同一把尺子:同样的候选缓存(已含 R1/R2 修复后的 SQL)、同样的选择规则
(执行签名聚类 + 最大簇 + 簇内列名多数票 + 形式规则 + 位置兜底),选出的逐轮 SQL 写成官方格式后送官方评测器。
旧池 6 作为对照:它的官方六指标已在 e103 记过(QM-TS 75.73),用来校验本脚本与 final_report 口径一致。
"""
import json, os, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'src'), HERE]
import common as C
from mtsql.common import bootstrap_paths, dataset_dir
bootstrap_paths()
from mtsql.data.loader import load_dialogues
from mtsql.evaluation.official import _parse_im
from util.example import Example

POOLS = [
    ('旧池 6(对照,e103 已官方 75.73)', 'old6', C.OLD),
    ('旧池 6·锚 r8b(e103 事后探索,脚本 76.14)', 'anchor', C.OLD8B),
    ('e105 稳定核心 5 条(脚本 77.56)', 'core5', ['r6', 'e057', 'e007', 'r8b', 'r11']),
    ('e105 过渡配置 6 条(脚本 78.05)', 'trans6', ['r6', 'e057', 'e007', 'e043', 'r8b', 'r11']),
]
COLS = ['QM-EM', 'QM-TS', 'QM-EX', 'IM-EM', 'IM-TS', 'IM-EX']
Example.configuration('sparc')
dev = load_dialogues('sparc', 'dev')


def official(sqls, tag):
    by = defaultdict(dict)
    for r, s in zip(C.META, sqls):
        by[int(r['dialog_id'])][r['turn_id']] = s or 'SELECT *'
    p = os.path.join(HERE, f'pred_{tag}.sql')
    with open(p, 'w', encoding='utf-8') as f:
        for i in range(max(by) + 1):
            if i > 0:
                f.write('\n')
            for j in sorted(by.get(i, {})):
                f.write(by[i][j] + '\n')
    m = {}
    for t, dbd in (('ts', 'database-testsuite'), ('ex', 'database')):
        Example.evaluator.change_database(os.path.join(dataset_dir('sparc'), dbd))
        rpt = os.path.join(HERE, f'dev_{t}_{tag}.txt')
        qm_em, qm = Example.evaluator.accuracy(p, dev, rpt, etype='all')
        im_em, im = _parse_im(rpt)
        m[f'QM-{t.upper()}'] = 100 * qm
        m[f'IM-{t.upper()}'] = 100 * im
        m['QM-EM'] = 100 * qm_em
        m['IM-EM'] = 100 * im_em
    return m


OUT = {}
for name, tag, pool in POOLS:
    ok = C.ok_of(pool)
    sqls = [C.SQL[pool[C.pick(pool, t)[0]]][t] for t in range(C.NT)]
    m = official(sqls, tag)
    OUT[name] = dict(pool=pool, official=m, script_qm_ts=100 * float(ok.mean()), script_im_ts=C.im_of(ok))
    print(f'【{name}】{" / ".join(C.LABEL[r] for r in pool)}', flush=True)
    print('  官方:' + ' | '.join(f'{c} {m[c]:.2f}' for c in COLS), flush=True)
    print(f'  脚本口径 QM-TS {100 * ok.mean():.2f} / IM-TS {C.im_of(ok):.2f}(差值 {m["QM-TS"] - 100 * ok.mean():+.2f})', flush=True)

print('\n' + '=' * 104)
print(f'  {"池":<40}' + ''.join(f'{c:>10}' for c in COLS) + f'{"脚本QM-TS":>11}')
for name, tag, pool in POOLS:
    o = OUT[name]
    print(f'  {name:<40}' + ''.join(f'{o["official"][c]:10.2f}' for c in COLS) + f'{o["script_qm_ts"]:11.2f}')
json.dump(OUT, open(os.path.join(HERE, 'official_pools.json'), 'w'), ensure_ascii=False, indent=1)
print('\n写出', os.path.join(HERE, 'official_pools.json'))
