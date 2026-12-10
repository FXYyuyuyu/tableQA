#!/usr/bin/env python3
"""e177:A3 追问轮失败诊断(train 镜像设计,dev 同构对照)。
1 追问错轮分类:级联(本链上一轮已错)/ 操作(成分集合≠gold)/ 表 / 列(投影列 · 条件等其他列)/ 取值 / 其他;对比 A1、A3、B、e055、链改。
2 继承条件丢失:gold 保留了上一轮 gold 的某条件,预测是否也有该条件(条件规范化后比较)。
3 触发短语:追问问句中触发短语出现率、出现时 gold 新引入该成分的精度、A3 / A1 是否包含该成分及对错。
4 A3 错而 B 对 / A3 对而 B 错 的追问轮按类别。"""
import json, os, re, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band', 'src/experiments/e147_train_mirror', 'src/experiments/e176_op_first', 'src/experiments/e163_first_error']
import anatomy as A
import flip_band as F
from repair_mirror import rep
from j5 import comps
from first_error import parts
import sqlglot
from sqlglot import exp
from mtsql.data.loader import load_dialogues
TOK = re.compile(r"[a-z]+(?:'[a-z]+)?")


def detail(sql):
    try: t = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None
    if t is None: return None
    s = t if isinstance(t, exp.Select) else t.find(exp.Select)
    tabs = frozenset(x.name.lower() for x in t.find_all(exp.Table))
    cols = frozenset(c.name.lower() for c in t.find_all(exp.Column))
    proj = frozenset(c.name.lower() for e in (s.expressions if s is not None else []) for c in e.find_all(exp.Column))
    vals = frozenset(str(l.this).lower() for l in t.find_all(exp.Literal))
    return dict(tabs=tabs, cols=cols, proj=proj, other=cols - proj, vals=vals)


def classify(p, g, prev_ok):
    if not prev_ok: return '级联(上一轮已错)'
    cp, cg = comps(p), comps(g)
    if cp is None or cg is None: return '无法解析'
    if cp != cg: return '操作(成分集合不同)'
    dp, dg = detail(p), detail(g)
    if dp['tabs'] != dg['tabs']: return '表'
    if dp['proj'] != dg['proj'] and dp['other'] == dg['other']: return '列·只差投影'
    if dp['other'] != dg['other']: return '列·条件/分组/排序列'
    if dp['vals'] != dg['vals']: return '取值'
    return '其他(同结构同对象)'


def conds(sql):
    p = parts(sql)
    return p['conds'] if p else frozenset()


def run_split(split):
    if split == 'train':
        V = {'A1': 'e176_opfirst_a1', 'A3': 'e176_opfirst_a3', 'B': 'e175_opsfirst', 'A': 'e176_opfirst'}
        F.VARIANTS = {v: (rn, A.NM[0], None) for v, rn in V.items()}
        keys, OK, SIG, FORM = F.load_train()
        _, META, SQL, _ = A.load('train')
        S = {}
        for v, rn in V.items():
            d = {}
            for l in open(f'src/runs/{rn}/traces.jsonl', encoding='utf-8'):
                t = json.loads(l); d[(str(t['dialog_id']), int(t['turn_id']))] = t
            with ProcessPoolExecutor(max_workers=16) as ex:
                S[v] = dict(ex.map(rep, [(k, (d[k]['pred_sql'] or '').strip(), META[k]['db']) for k in keys], chunksize=32))
        mids = json.load(open('src/experiments/e147_train_mirror/mirror_ids.json')); D = load_dialogues('sparc', 'train')
        Q = {k: D[mids[int(k[0])]]['interaction'][k[1]]['utterance'] for k in keys}
    else:
        V = {'A3': 'e176d_opfirst_a3', 'B': 'e175d_opsfirst', 'A': 'e176d_opfirst'}
        F.VARIANTS = {v: ('x', A.NM[0], rn) for v, rn in V.items()}
        keys, OK, SIG, FORM, _ = F.load_dev()
        _, META, SQL, _ = A.load('dev')
        CH = json.load(open('src/experiments/reserve_pool/chan_eval.json'))
        R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
        t_of = {(str(r['dialog_id']), r['turn_id']): t for t, r in enumerate(R)}
        S = {v: {k: CH[rn]['sql'].get(str(t_of[k]), '') or '' for k in keys} for v, rn in V.items()}
        Q = {(str(r['dialog_id']), r['turn_id']): r['question'] for r in R}
    for n in ('e055首轮池', '链式改写v2'): S[n] = {k: SQL[(n, k)] for k in keys}
    names = list(V) + ['e055首轮池', '链式改写v2']
    uk = [k for k in keys if k[1] > 0]
    print(f'\n######## {split}:追问轮 {len(uk)}')
    print('## 1 追问错轮分类')
    cats = ['级联(上一轮已错)', '操作(成分集合不同)', '表', '列·只差投影', '列·条件/分组/排序列', '取值', '其他(同结构同对象)', '无法解析']
    print(f'  {"链":<12}{"追问对":>7}' + ''.join(f'{c[:6]:>10}' for c in cats))
    CL = {}
    for n in names:
        c = Counter()
        for k in uk:
            if OK[(n, k)]: continue
            cl = classify(S[n][k], META[k]['gold'], OK[(n, (k[0], k[1] - 1))]); c[cl] += 1; CL[(n, k)] = cl
        print(f'  {n:<12}{100*sum(OK[(n,k)] for k in uk)/len(uk):>7.2f}' + ''.join(f'{c[x]:>10}' for x in cats))
    print('## 2 继承条件丢失(gold 保留上一轮 gold 的条件;以本链自己上一轮正确为前提)')
    for n in names:
        tot = drop = 0
        for k in uk:
            p = (k[0], k[1] - 1)
            if not OK[(n, p)]: continue
            inh = conds(META[k]['gold']) & conds(META[p]['gold'])
            if not inh: continue
            tot += 1; drop += bool(inh - conds(S[n][k]))
        print(f'  {n:<12} 需继承条件的追问 {tot},丢了至少一条 {drop}({100*drop/max(tot,1):.1f}%)')
    return keys, OK, S, META, Q, uk, CL


def triggers(split, keys, OK, S, META, Q, uk):
    cat = json.load(open('src/experiments/e176_op_first/catalog_v2.json'))
    print('## 3 追问触发短语')
    tot = fire = 0; pc = defaultdict(Counter)
    for k in uk:
        ws = ' ' + ' '.join(TOK.findall(Q[k].lower())) + ' '
        prevc = comps(META[(k[0], k[1] - 1)]['gold']) or frozenset(); gc = comps(META[k]['gold']) or frozenset()
        hit = []
        for c in cat['followup']:
            for ph in c['cues']:
                if f' {ph} ' in ws: hit.append(c['key']); break
        tot += 1; fire += bool(hit)
        for key in set(hit):
            x = pc[key]; x['n'] += 1; x['gold新引入'] += key in (gc - prevc); x['gold含'] += key in gc
            for v in ('A1', 'A3'):
                if v in S:
                    pv = comps(S[v][k]) or frozenset(); x[f'{v}含'] += key in pv
        if 'A1' in S:
            tag = '有触发' if hit else '无触发'
            pc[tag]['n'] += 1; pc[tag]['A1对'] += OK[('A1', k)]; pc[tag]['A3对'] += OK[('A3', k)]
    print(f'  追问 {tot} 轮中至少一个触发短语出现 {fire}({100*fire/tot:.0f}%)')
    for key, x in sorted(pc.items(), key=lambda kv: -kv[1]['n']):
        if key in ('有触发', '无触发'):
            print(f'  {key}:{x["n"]} 轮,A1 对 {100*x["A1对"]/x["n"]:.1f}% / A3 对 {100*x["A3对"]/x["n"]:.1f}%'); continue
        if x['n'] < 8: continue
        extra = ''.join(f' / {v}含 {100*x[f"{v}含"]/x["n"]:.0f}%' for v in ('A1', 'A3') if f'{v}含' in x)
        print(f'  {key:<22} 出现 {x["n"]:>4}:gold 新引入 {100*x["gold新引入"]/x["n"]:.0f}% / gold 含 {100*x["gold含"]/x["n"]:.0f}%{extra}')


def gap(OK, uk, CL):
    print('## 4 A3 与 B 在追问轮的分歧')
    a = Counter(CL[('A3', k)] for k in uk if not OK[('A3', k)] and OK[('B', k)])
    b = Counter(CL[('B', k)] for k in uk if OK[('A3', k)] and not OK[('B', k)])
    print(f'  A3 错而 B 对 {sum(a.values())}:' + ' / '.join(f'{x} {v}' for x, v in a.most_common()))
    print(f'  A3 对而 B 错 {sum(b.values())}:' + ' / '.join(f'{x} {v}' for x, v in b.most_common()))


if __name__ == '__main__':
    for sp in ('train', 'dev'):
        keys, OK, S, META, Q, uk, CL = run_split(sp)
        if sp == 'train': triggers(sp, keys, OK, S, META, Q, uk)
        gap(OK, uk, CL)
