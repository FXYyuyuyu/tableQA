#!/usr/bin/env python3
"""e278 验证:自造测试库判对 vs 官方 test-suite 判对(dev 8 链候选,去重)。
自造判对 = 原库 + 自造副本上全部与 gold 一致(官方语义:postprocess + 删 DISTINCT、多重集、列可置换、gold 含 ORDER BY 时行序有关)。
报:一致率;官方对→自造错(误报);官方错→自造对(漏报),其中 E 类(原库对、官方错)的识别率。用法:validate.py <副本目录> [每库最多用几个副本]"""
import glob, json, os, sqlite3, sys, time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e278_train_testsuite')]
from mtsql.common import bootstrap_paths; bootstrap_paths()
from eval.exec_eval import postprocess, remove_distinct, result_eq
import tsjudge as TJ


def main():
    TJ.SUITE = sys.argv[1]; TJ.NMAX = int(sys.argv[2]) if len(sys.argv) > 2 else 999; SUITE, NMAX, judge = TJ.SUITE, TJ.NMAX, TJ.judge
    T = json.load(open(os.path.join(REPO, 'src/experiments/e273_select_train/cache_dev.json')))
    items = {}
    for t in T:
        for c in t['cands'] + ([t['route']] if t.get('route') else []):
            if c['sql']: items[(c['sql'], t['gold'], t['db'])] = c['ok']
    jobs = sorted(items)
    with ProcessPoolExecutor(20) as ex: R = dict(ex.map(judge, jobs, chunksize=8))
    cm = Counter(); dis = Counter()
    for a in jobs:
        off = items[a]; exo, mine, _ = R[a]
        cm[(off, mine)] += 1
        if exo and not off: cm['E类'] += 1; cm['E类识别'] += (not mine)
        if off and not mine: dis[a[2]] += 1
    n = len(jobs)
    print(f'dev 候选去重 {n} 条;副本 {SUITE}(每库 ≤{NMAX})')
    print(f'  一致率 {100*(cm[(True, True)] + cm[(False, False)])/n:.2f}% | 官方对·自造错(误报){cm[(True, False)]} | 官方错·自造对(漏报){cm[(False, True)]}')
    print(f'  E 类(原库对、官方错){cm["E类"]} 条,自造识别 {cm["E类识别"]}({100*cm["E类识别"]/max(cm["E类"],1):.1f}%)')
    print('  误报集中的库:', dis.most_common(8))
    json.dump({f'{s}\x1f{g}\x1f{d}': list(v) for (s, g, d), v in R.items()}, open(os.path.join(os.path.dirname(SUITE), f'verdict_{os.path.basename(SUITE)}.json'), 'w'))


if __name__ == '__main__':
    main()
