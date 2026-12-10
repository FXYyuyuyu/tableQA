#!/usr/bin/env python3
"""汇总:逐候选官方六指标 + 池的最终选择结果(官方六指标) + Pass@K / oracle 空间分解。

逐候选指标取自各 run 的 metrics.json(裸生成,未经 R1/R2 修复);
池的最终结果 = 用与部署同层级的规则(R1/R2 修复 + 收空签名 + 最大簇 + 列名多数票 + 形式规则)
选出每轮的 SQL,再送官方评测器,与逐候选指标完全同一把尺子。
"""
import json, os, sys
import numpy as np
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src'); sys.path.insert(0, HERE)
from diagnose import load, make_pick
from passk import passk_curve
from mtsql.common import bootstrap_paths, dataset_dir
bootstrap_paths()
from mtsql.data.loader import load_dialogues
from mtsql.evaluation.official import _parse_im
from util.example import Example

POOLS = {
    '新池(重组 6 条路线)': (f'{HERE}/cache27.jsonl',
                    [('标注行·用词类比', 'r1_labelled_lexical_27b'),
                     ('骨架优先·语义类比', 'r2_skeleton_semantic_27b'),
                     ('计划分解·状态历史', 'r3_plan_state_27b'),
                     ('结构蓝图·同型类比', 'r4_blueprint_iso_27b'),
                     ('执行反馈重推', 'r5_execfeedback_27b'),
                     ('不展开·仅问句', 'r6_nothink_nlonly_27b')]),
    '旧池(原 6 条候选)': (f'{HERE}/cache27_old.jsonl',
                   [('检索k6(主)', 'r1_labelled_lexical_27b'),
                    ('检索k6-向量', 'e057_retr_embed_27b'),
                    ('无think-结构化', 'e005_full_qwen_27b'),
                    ('无think-多重性', 'e007_mult_qwen_27b'),
                    ('检索k2-同构', 'e020_think_iso_retrieval_27b'),
                    ('仅问句历史', 'e043_nlonly_27b')]),
}
COLS = ['QM-EM', 'QM-TS', 'QM-EX', 'IM-EM', 'IM-TS', 'IM-EX']
Example.configuration('sparc')
dev = load_dialogues('sparc', 'dev')


def official(sqls, recs, tag):
    """把逐轮选出的 SQL 写成官方格式并评测,返回六指标。"""
    by = defaultdict(dict)
    for r, s in zip(recs, sqls):
        by[int(r['dialog_id'])][r['turn_id']] = s or 'SELECT *'
    p = f'{HERE}/pred_{tag}.sql'
    with open(p, 'w', encoding='utf-8') as f:
        for i in range(max(by) + 1):
            if i > 0:
                f.write('\n')
            for j in sorted(by.get(i, {})):
                f.write(by[i][j] + '\n')
    m = {}
    for t, dbd in (('ts', 'database-testsuite'), ('ex', 'database')):
        Example.evaluator.change_database(os.path.join(dataset_dir('sparc'), dbd))
        rpt = f'{HERE}/dev_{t}_{tag}.txt'
        qm_em, qm = Example.evaluator.accuracy(p, dev, rpt, etype='all')
        im_em, im = _parse_im(rpt)
        m[f'QM-{t.upper()}'] = 100 * qm; m[f'IM-{t.upper()}'] = 100 * im
        m['QM-EM'] = 100 * qm_em; m['IM-EM'] = 100 * im_em
    return m


def run_metrics(run):
    p = f'src/runs/{run}/metrics.json'
    if not os.path.exists(p):
        return None
    m = json.load(open(p))
    return {'QM-EM': 100 * m['ts']['qm_em'], 'QM-TS': 100 * m['ts']['qm_ts'],
            'QM-EX': 100 * m['ex']['qm_ex'], 'IM-EM': 100 * m['ts']['im_em'],
            'IM-TS': 100 * m['ts']['im_ts'], 'IM-EX': 100 * m['ex']['im_ex']}


OUT = {}
for pname, (cache, routes) in POOLS.items():
    NAMES, SIG, COL, FRM, TXT, TS, DLG = load(cache, sig_from_cache=False)
    recs = [json.loads(l) for l in open(cache, encoding='utf-8')]
    pick = make_pick(SIG, COL, FRM)
    sel = [pick(t, list(range(len(NAMES)))) for t in range(len(recs))]
    sqls = [recs[t]['cands'][sel[t]]['sql'] for t in range(len(recs))]
    pool_m = official(sqls, recs, 'new' if '新池' in pname else 'old')

    print('\n' + '=' * 104)
    print(f'【{pname}】逐候选官方六指标(裸生成) + 修复后 TS')
    print(f'  {"候选":<20}' + ''.join(f'{c:>9}' for c in COLS) + f'{"修复后TS":>10}{"独有正解":>9}')
    for i, (nm, run) in enumerate(routes):
        rm = run_metrics(run)
        only = int((TS[:, i] & ~TS[:, [j for j in range(len(NAMES)) if j != i]].any(1)).sum())
        cells = ''.join(f'{rm[c]:9.2f}' for c in COLS) if rm else ' ' * 54
        print(f'  {nm:<20}{cells}{100*TS[:, i].mean():10.2f}{only:9d}')
    print(f'  {"─"*96}')
    print(f'  {"★最终选择结果":<20}' + ''.join(f'{pool_m[c]:9.2f}' for c in COLS))

    curve = passk_curve(TS)
    p1, pk, sel_q = curve[0], curve[-1], pool_m['QM-TS']
    OUT[pname] = dict(passk=curve, pass1_random=p1, pass1_select=sel_q, oracle=pk,
                      pool=pool_m,
                      per_cand={nm: run_metrics(run) for nm, run in routes})
    print(f'\n  Pass@K  ' + '  '.join(f'@{i+1} {v:.2f}' for i, v in enumerate(curve)))
    print(f'  生成端 oracle 空间 = Pass@{len(curve)} − Pass@1(随机) = {pk:.2f} − {p1:.2f} = '
          f'{pk-p1:.2f}pp   (靠"多生成候选"能拿到的上限)')
    print(f'  选择端已收割       = Pass@1(选择) − Pass@1(随机) = {sel_q:.2f} − {p1:.2f} = '
          f'{sel_q-p1:.2f}pp')
    print(f'  选择端未收割       = Pass@{len(curve)} − Pass@1(选择) = {pk:.2f} − {sel_q:.2f} = '
          f'{pk-sel_q:.2f}pp   ← 答案在池里却没选中')
    print(f'  ★选择收割率        = {100*(sel_q-p1)/(pk-p1):.1f}%')

print('\n' + '=' * 104)
print('【两池对照(同一 27B,同规模 6,同层级规则)】')
print(f'  {"":<22}' + ''.join(f'{c:>10}' for c in COLS))
for pname in POOLS:
    print(f'  {pname:<20}' + ''.join(f'{OUT[pname]["pool"][c]:10.2f}' for c in COLS))
d = {c: OUT['新池(重组 6 条路线)']['pool'][c] - OUT['旧池(原 6 条候选)']['pool'][c] for c in COLS}
print(f'  {"差值(新−旧)":<19}' + ''.join(f'{d[c]:+10.2f}' for c in COLS))
print()
print(f'  {"":<22}{"随机Pass@1":>12}{"选择Pass@1":>12}{"覆盖Pass@6":>12}{"生成端空间":>12}{"选择端未收割":>13}{"收割率":>9}')
for pname in POOLS:
    o = OUT[pname]
    print(f'  {pname:<20}{o["pass1_random"]:12.2f}{o["pass1_select"]:12.2f}{o["oracle"]:12.2f}'
          f'{o["oracle"]-o["pass1_random"]:12.2f}{o["oracle"]-o["pass1_select"]:13.2f}'
          f'{100*(o["pass1_select"]-o["pass1_random"])/(o["oracle"]-o["pass1_random"]):8.1f}%')

json.dump(OUT, open(f'{HERE}/final_report.json', 'w'), ensure_ascii=False, indent=1)
print(f'\n写出 {HERE}/final_report.json')
