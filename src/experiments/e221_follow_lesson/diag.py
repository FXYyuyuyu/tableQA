#!/usr/bin/env python3
"""e221 步骤 0(零 GPU):追问经验 train +2.33 → dev −2.94 的诊断,并为用户第 1 / 2 点打标签。
(1) 每条追问教训的"上下文依赖"(AST,不用正则):错误 SQL 与正确 SQL 的差异成分里,若有成分与上一轮正确 SQL 相关
    (正确 SQL 保留了上一轮的成分而错误 SQL 丢了 / 改了,或错误 SQL 沿用了上一轮成分而正确 SQL 改了)⇒ 依赖上下文;否则 = 与上下文无关(首轮式)。
(2) 转移类型:classify_op(与转移示例检索同一分桶)。
(3) 复现 e218 的追问检索(上一问 + 本问词元 Jaccard,他库,k=3),按"检索到的教训中上下文无关条数""类型对口条数"分层,
    看 e218(追问注入)相对 首轮-only 基准的改对 / 改错在 train 与 dev 上是否落在同样的层。"""
import json, os, re, sys
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.planning.transition import classify_op
import sqlglot
from sqlglot import exp

OUT = 'src/experiments/e221_follow_lesson'


def _n(e):
    e = e.copy()
    for c in e.find_all(exp.Column): c.set('table', None)
    for t in e.find_all(exp.Table): t.set('alias', None)
    return e.sql(dialect='sqlite').lower()


def comps(sql):
    try: t = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
    except Exception: return None
    if t is None: return None
    out = {}
    if isinstance(t, (exp.Union, exp.Intersect, exp.Except)):
        out['SETOP'] = t.key; t = t.this if isinstance(t.this, exp.Select) else t.find(exp.Select)
    else: out['SETOP'] = None
    if not isinstance(t, exp.Select): return None
    out['SEL'] = frozenset(_n(e) for e in t.expressions)
    out['FROM'] = frozenset(x.name.lower() for x in t.find_all(exp.Table) if x.find_ancestor(exp.Select) is t)
    w = t.args.get('where')
    conj = []
    if w is not None:
        stack = [w.this]
        while stack:
            x = stack.pop()
            if isinstance(x, exp.And): stack += [x.left, x.right]
            else: conj.append(_n(x))
    out['WHERE'] = frozenset(conj)
    out['GROUP'] = frozenset(_n(g) for g in (t.args['group'].expressions if t.args.get('group') else []))
    out['HAVING'] = _n(t.args['having']) if t.args.get('having') else None
    out['ORDER'] = _n(t.args['order']) if t.args.get('order') else None
    out['LIMIT'] = _n(t.args['limit']) if t.args.get('limit') else None
    out['NEST'] = len(list(t.find_all(exp.Select))) > 1
    return out


SETC = ('SEL', 'FROM', 'WHERE', 'GROUP')


def context_label(prev_gold, gold, wrong):
    """返回 ('free' | 'ctx' | 'none' | 'unk', 差异成分列表, 依赖上下文的成分)。"""
    P, G, W = comps(prev_gold), comps(gold), comps(wrong)
    if not G or not W: return 'unk', [], []
    diff = [c for c in G if G[c] != W[c]]
    if not diff: return 'none', [], []
    if not P: return 'unk', diff, []
    ctx = []
    for c in diff:
        if c in SETC:
            if ((G[c] & P[c]) - W[c]) or ((W[c] & P[c]) - G[c]): ctx.append(c)
        elif P[c] is not None and (P[c] == W[c] or P[c] == G[c]): ctx.append(c)
    return ('ctx' if ctx else 'free'), diff, ctx


def prev_gold_map():
    M = {}
    for p in ('a', 'b'):
        for l in open(f'src/runs/e212_e055fp_full_{p}/traces.jsonl', encoding='utf-8'):
            t = json.loads(l); M[(f'full{p}{t["dialog_id"]}', int(t['turn_id']))] = t['gold']
    for l in open('src/runs/e147_e055fp/traces.jsonl', encoding='utf-8'):
        t = json.loads(l); M[(str(t['dialog_id']), int(t['turn_id']))] = t['gold']
    return M


def label_bank(path):
    M = prev_gold_map(); B = []
    for l in open(path, encoding='utf-8'):
        x = json.loads(l)
        if not x.get('lesson'): continue
        k = (x['key'][0], int(x['key'][1]))
        pg = M.get((k[0], k[1] - 1)) if k[1] > 0 else None
        x['ctx'], x['diff'], x['ctxc'] = context_label(pg, x['gold'], x['wrong']) if k[1] > 0 else ('first', [], [])
        x['op'] = classify_op(x['q'])
        x['_t'] = set(re.findall(r'[a-z0-9]+', ((x['prev_q'][-1] if x['prev_q'] else '') + ' ' + x['q']).lower()))
        B.append(x)
    return B


def retrieve(B, db, prev_q, q, k=3):
    key = set(re.findall(r'[a-z0-9]+', (prev_q + ' ' + q).lower()))
    cand = [x for x in B if x['db'] != db]
    return sorted(cand, key=lambda x: -len(key & x['_t']) / max(len(key | x['_t']), 1))[:k]


def turns(split):
    """[(key, db, prev_q, q)];train 用 e216 运行的对话(镜像集),dev 用 e081 缓存顺序。"""
    if split == 'train':
        T = [json.loads(l) for l in open('src/runs/e216_e055fp_firstA/traces.jsonl', encoding='utf-8')]
        Q = {(t['dialog_id'], t['turn_id']): t['question'] for t in T}
        return [((t['dialog_id'], t['turn_id']), t['db_id'], Q.get((t['dialog_id'], t['turn_id'] - 1), ''), t['question']) for t in T]
    R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
    Q = {(str(r['dialog_id']), r['turn_id']): r['question'] for r in R}
    return [((str(r['dialog_id']), r['turn_id']), r['db_id'], Q.get((str(r['dialog_id']), r['turn_id'] - 1), ''), r['question'], i) for i, r in enumerate(R)]


def labels(split):
    if split == 'train':
        ND = json.load(open('src/experiments/e193_baserate/nd_labels_train.json'))
        return (lambda k: ND.get(f'e216_e055fp_firstA|{k[0]}|{k[1]}')), (lambda k: ND.get(f'e218_e055fp_followbank|{k[0]}|{k[1]}'))
    C = json.load(open('src/experiments/reserve_pool/chan_eval.json'))
    a, b = C['e215d_e055fp_lessonfirst']['ts'], C['e218d_e055fp_followbank']['ts']
    R = {(str(r['dialog_id']), r['turn_id']): str(i) for i, r in enumerate(json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8'))}
    return (lambda k: a.get(R[k])), (lambda k: b.get(R[k]))


def main():
    B = label_bank('src/experiments/e216_first_bank/bank_follow.jsonl')
    c = Counter(x['ctx'] for x in B)
    print(f'## 追问经验库 {len(B)} 条:上下文无关 {c["free"]} / 依赖上下文 {c["ctx"]} / 无差异 {c["none"]} / 解析失败 {c["unk"]}')
    dc = Counter(d for x in B for d in x['diff']); cc = Counter(d for x in B for d in x['ctxc'])
    print('   差异成分(其中依赖上下文):' + ' / '.join(f'{d} {dc[d]}({cc[d]})' for d, _ in dc.most_common()))
    print('   转移类型:' + ' / '.join(f'{o} {n}' for o, n in Counter(x['op'] for x in B).most_common()))
    json.dump([dict(key=x['key'], ctx=x['ctx'], diff=x['diff'], ctxc=x['ctxc'], op=x['op']) for x in B], open(f'{OUT}/bank_follow_labels.json', 'w'))
    for split in ('train', 'dev'):
        la, lb = labels(split)
        S = defaultdict(lambda: [0, 0, 0])
        for row in turns(split):
            k, db, pq, q = row[:4]
            if k[1] == 0: continue
            a, b = la(k), lb(k)
            if a is None or b is None: continue
            top = retrieve(B, db, pq, q)
            op = classify_op(q)
            nfree = sum(x['ctx'] == 'free' for x in top); nmatch = sum(x['op'] == op for x in top)
            for name in (f'教训中上下文无关 {nfree}/3', f'类型对口 {nmatch}/3', f'本轮类型 {op}', '全部追问'):
                s = S[name]; s[0] += 1; s[1] += (b and not a); s[2] += (a and not b)
        print(f'\n## {split}:e218 追问注入 对 首轮-only 基准(改对 / 改错)')
        for name in sorted(S):
            n, w, l = S[name]
            print(f'   {name:<22} 轮 {n:>4}  改对 {w:>3} / 改错 {l:>3}  净 {w - l:+d}')


if __name__ == '__main__':
    main()
