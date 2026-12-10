#!/usr/bin/env python3
"""e107:最小区分实例是否违反库声明的外键(子表值在父表中不存在)。

违反外键的实例上,"连表 vs 不连表"之类的差异在真实数据上不可能出现,属于伪区分;核验器在其上判案没有意义。
只检查父表也出现在实例里的外键(父表不在实例中说明两候选都没用到它)。
"""
import json, os, sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'e105_vote_refine'))
from common import ROOT, DB, TS

TABLES = {d['db_id']: d for d in json.load(open(os.path.join(ROOT, 'data', 'sparc', 'tables.json'), encoding='utf-8'))}


def fks(db):
    d = TABLES[db]
    tn, cn = d['table_names_original'], d['column_names_original']
    return [(tn[cn[a][0]].lower(), cn[a][1].lower(), tn[cn[b][0]].lower(), cn[b][1].lower()) for a, b in d['foreign_keys']]


def violates(db, inst):
    low = {t.lower(): ([c.lower() for c in cols], rows) for t, (cols, rows) in inst.items()}
    for ct, cc, pt, pc in fks(db):
        if ct not in low or pt not in low or cc not in low[ct][0] or pc not in low[pt][0]:
            continue
        ci, pi = low[ct][0].index(cc), low[pt][0].index(pc)
        parent = {r[pi].strip() for r in low[pt][1]}
        if any(r[ci] != 'NULL' and r[ci].strip() not in parent for r in low[ct][1]):
            return True
    return False


if __name__ == '__main__':
    pairs = [json.loads(l) for l in open(os.path.join(HERE, 'pairs_d6.jsonl'), encoding='utf-8')]
    c = defaultdict(Counter)
    for p in pairs:
        t = p['t']
        v = violates(DB[t], p['inst'])
        dec = bool(TS[p['w']][t]) != bool(TS[p['r']][t])
        for key in (p['kind'], p['kind'] + ('·票数不可信轮' if p['trig'] else '·其余轮')):
            c[key]['n'] += 1; c[key]['viol'] += v
            c[key]['dec'] += dec; c[key]['dec_viol'] += dec and v
            c[key]['dec_ok_gold'] += dec and ((p['r_eq_gold'] and TS[p['r']][t]) or (p['w_eq_gold'] and TS[p['w']][t]))
            c[key]['dec_ok_gold_noviol'] += dec and not v and ((p['r_eq_gold'] and TS[p['r']][t]) or (p['w_eq_gold'] and TS[p['w']][t]))
        p['fk_viol'] = v
    print('成对 | 违反外键 | 决定性对 | 其中违反外键 | 决定性对中 TS 正确方与 gold 一致(全部 / 不违反外键)')
    for k, v in c.items():
        print(f'  {k}: {v["n"]} | {v["viol"]}({100*v["viol"]/v["n"]:.0f}%) | {v["dec"]} | {v["dec_viol"]}'
              f'({100*v["dec_viol"]/max(v["dec"],1):.0f}%) | {v["dec_ok_gold"]} / {v["dec_ok_gold_noviol"]}(不违反的决定性对 {v["dec"]-v["dec_viol"]})')
    json.dump({f'{p["t"]}|{p["kind"]}': p['fk_viol'] for p in pairs}, open(os.path.join(HERE, 'fk_viol.json'), 'w'),
              ensure_ascii=False)
