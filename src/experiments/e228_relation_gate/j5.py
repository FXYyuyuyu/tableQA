#!/usr/bin/env python3
"""e228 J5(零 GPU,用户三点的可行性):
A gold 关系类型分布(AST:上一轮 gold → 本轮 gold);B 生成前可判性:线索词分类(classify_op)/ 本链第一遍输出的 AST 差分 对 gold 关系的准确率;
C 锚点:第 3 轮起,与本轮 gold 最相近的此前 gold 不是上一轮的比例;D 各关系 gold 用嵌套 / 集合的比例 + 模型过度/不足嵌套;
E e226 检索到的经验关系(AST)与当前轮 gold 关系一致与否 × 改对 / 改错。"""
import json, os, re, sys
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e221_follow_lesson']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.data.loader import load_dialogues
from mtsql.planning.transition import classify_op
from diag import comps, labels
import sqlglot
from sqlglot import exp


def aggs(sql):
    try: a = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
    except Exception: return set()
    s = a.find(exp.Select) if a is not None else None
    return {f.key for e in (s.expressions if s is not None else []) for f in e.find_all(exp.AggFunc)}


def rel(prev, cur):
    P, G = comps(prev), comps(cur)
    if not (P and G): return None
    if G['SETOP'] and not P['SETOP']: return 'setop'
    if G['NEST'] and not P['NEST']: return 'nest'
    if not (P['FROM'] & G['FROM']): return 'new'
    if (G['GROUP'] and not P['GROUP']) or (aggs(cur) - aggs(prev)): return 'aggregate'
    if (G['ORDER'] and not P['ORDER']) or (G['LIMIT'] and not P['LIMIT']): return 'sort'
    if G['WHERE'] and P['WHERE'] <= G['WHERE'] and G['WHERE'] != P['WHERE']: return 'narrow'
    if P['WHERE'] and G['WHERE'] != P['WHERE']: return 'replace_cond'
    if P['SEL'] != G['SEL']: return 'attribute'
    return 'same'


def sim(a, b):
    A, B = comps(a), comps(b)
    if not (A and B): return -1
    return sum((len(A[c] & B[c]) / max(len(A[c] | B[c]), 1)) if isinstance(A[c], frozenset) else float(A[c] == B[c]) for c in A)


def main():
    OP2REL = {'AGGREGATE': {'aggregate'}, 'SORT': {'sort'}, 'SET': {'setop', 'nest'}, 'SCRATCH': {'new', 'attribute'}, 'REFINE': {'narrow', 'replace_cond', 'attribute'}}
    for split in ('train', 'dev'):
        D = load_dialogues('sparc', split)
        if split == 'train':
            mirror = set(json.load(open('src/experiments/e147_train_mirror/mirror_ids.json'))); D = [d for i, d in enumerate(D) if i in mirror]
        dist = Counter(); nest_by = defaultdict(Counter); anchor = Counter(); cue_ok = Counter()
        for d in D:
            it = d['interaction']
            for j in range(1, len(it)):
                r = rel(it[j - 1]['query'], it[j]['query'])
                if r is None: continue
                dist[r] += 1
                G = comps(it[j]['query']); nest_by[r]['nest' if G['NEST'] else 'flat'] += 1
                op = classify_op(it[j]['utterance']); cue_ok[op] += 1; cue_ok[op + '_hit'] += r in OP2REL[op]
                if j >= 2:
                    s = [sim(it[i]['query'], it[j]['query']) for i in range(j)]
                    best = max(range(j), key=lambda i: (s[i], i))
                    anchor['上一轮' if best == j - 1 else '更早轮'] += 1
        n = sum(dist.values())
        print(f'## {split}:{n} 个追问(gold)')
        print('  A 关系分布:' + ' / '.join(f'{k} {100*v/n:.1f}%' for k, v in dist.most_common()))
        print('  B1 线索词分类(classify_op)命中 gold 关系:' + ' / '.join(f'{op} {cue_ok[op]}轮 命中{100*cue_ok[op+"_hit"]/max(cue_ok[op],1):.0f}%' for op in OP2REL))
        print(f'  C 第3轮起锚点:上一轮 {anchor["上一轮"]} / 更早轮 {anchor["更早轮"]}({100*anchor["更早轮"]/max(sum(anchor.values()),1):.1f}%)')
        print('  D gold 嵌套率:' + ' / '.join(f'{r} {100*c["nest"]/max(sum(c.values()),1):.0f}%' for r, c in sorted(nest_by.items())))
    # B2 + D2:本链第一遍输出(e215d / e216A)的 AST 关系 vs gold 关系;模型过度 / 不足嵌套
    for split, run in (('train', 'e216_e055fp_firstA'), ('dev', 'e215d_e055fp_lessonfirst')):
        T = {(str(t['dialog_id']), int(t['turn_id'])): t for t in map(json.loads, open(f'src/runs/{run}/traces.jsonl'))}
        agree = Counter(); over = under = n = 0; conf = Counter()
        for (dd, j), t in T.items():
            if j == 0 or (dd, j - 1) not in T: continue
            g = rel(T[(dd, j - 1)]['gold'], t['gold']); m = rel(T[(dd, j - 1)]['pred_sql'], t['pred_sql'])
            if g is None or m is None: continue
            n += 1; agree[g == m] += 1
            if g != m: conf[(g, m)] += 1
            Gn, Mn = comps(t['gold'])['NEST'], comps(t['pred_sql'])['NEST']
            over += (Mn and not Gn); under += (Gn and not Mn)
        print(f'## {split} B2 本链第一遍输出的关系(自身上一轮 → 本轮)与 gold 关系一致 {100*agree[True]/n:.1f}%;常见混淆 ' +
              ' / '.join(f'{g}→{m} {v}' for (g, m), v in conf.most_common(6)))
        print(f'   D2 模型嵌套 vs gold:过度嵌套 {over} / 不足嵌套 {under}(共 {n} 追问)')
    # E:e226 检索到的经验关系 vs 当前 gold 关系
    sys.path.insert(0, 'src')
    from mtsql.gen.structured import _ctx_lesson_block, _CB
    bank = 'src/experiments/e226_follow_reflect/bank_final.jsonl'
    _ctx_lesson_block(bank, '', '', '', '', 1)
    for x in _CB[bank]: x['_rel'] = rel(x.get('prev_gold'), x['gold'])
    import mtsql.gen.structured as S
    for split, base, run in (('train', 'e216_e055fp_firstA', 'e226_C'), ('dev', 'e215d_e055fp_lessonfirst', 'e226d_C')):
        la, _ = labels(split)
        lb = (lambda k: json.load(open('src/experiments/e193_baserate/nd_labels_train.json')).get(f'{run}|{k[0]}|{k[1]}')) if split == 'train' else None
        if split == 'train':
            ND = json.load(open('src/experiments/e193_baserate/nd_labels_train.json')); lb = lambda k: ND.get(f'{run}|{k[0]}|{k[1]}')
        else:
            CH = json.load(open('src/experiments/reserve_pool/chan_eval.json'))
            RI = {(str(r['dialog_id']), r['turn_id']): str(i) for i, r in enumerate(json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl'))}
            lb = lambda k: CH[run]['ts'].get(RI[k])
        T = {(str(t['dialog_id']), int(t['turn_id'])): t for t in map(json.loads, open(f'src/runs/{run}/traces.jsonl'))}
        Tb = {(str(t['dialog_id']), int(t['turn_id'])): t for t in map(json.loads, open(f'src/runs/{base}/traces.jsonl'))}
        S2 = defaultdict(lambda: [0, 0, 0])
        for (dd, j), t in T.items():
            if j == 0: continue
            a, b = la((dd, j)), lb((dd, j))
            if a is None or b is None: continue
            g = rel(Tb[(dd, j - 1)]['gold'], t['gold'])
            if g is None: continue
            prev_q = T[(dd, j - 1)]['question']; prev_sql = T[(dd, j - 1)]['pred_sql']
            S._TLS_dummy = None
            blk_top = _top3(bank, t['db_id'], prev_q, t['question'], prev_sql)
            m = sum(x['_rel'] == g for x in blk_top)
            key = f'一致 {m}/3'; s = S2[key]; s[0] += 1; s[1] += (b and not a); s[2] += (a and not b)
            key = f'gold 关系 {g}'; s = S2[key]; s[0] += 1; s[1] += (b and not a); s[2] += (a and not b)
        print(f'## {split} E:e226 检索经验与当前 gold 关系一致条数 × 改对/改错')
        for k in sorted(S2): print(f'   {k:<22} 轮 {S2[k][0]:>4}  改对 {S2[k][1]:>3} / 改错 {S2[k][2]:>3}')


def _top3(bank, db, prev_q, q, prev_sql):
    """复现 e226 的检索打分,返回 top-3 条目。"""
    import mtsql.gen.structured as S
    tok = lambda s: set(re.findall(r'[a-z0-9]+', (s or '').lower()))
    key, qt, sh = tok(prev_q + ' ' + q), tok(q), S._shape(prev_sql)
    jac = lambda a, b: len(a & b) / max(len(a | b), 1)
    def score(x):
        s = jac(key, x['_t']) + 0.5 * jac(qt, x['_c'])
        if sh and x['_s']: s += 0.3 * sum(a == b for a, b in zip(sh, x['_s'])) / len(sh)
        return s
    return sorted((x for x in S._CB[bank] if x['db'] != db), key=lambda x: -score(x))[:3]


if __name__ == '__main__':
    main()
