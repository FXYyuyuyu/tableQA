#!/usr/bin/env python3
"""e327 步骤 1:CoSQL train 镜像(e326,TS 口径,复刻栈 + U/IX/NOJ2)按轮次切池错轮:池无对 / 池有对选错;上一轮提交错(级联);gold 锚点;胜者 vs gold 的组件差(集合 / 投影 / 重数)。
对照 SParC train。"""
import json, os, re, sys
from collections import defaultdict, Counter
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
os.environ.update(UNCAST='1', UGROUND='1', IXPREF='1', NOJ2='1')
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e286_em_select', 'src/experiments/e326_cosql_train_mirror', 'src/experiments/e323_anchor_infer']
import sel as S
from repr_gap import CACHES
from anchor_labels import label
import sqlglot
from sqlglot import exp


def parts(sql):
    try: a = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None
    s = sql.lower()
    setop = {k for k in ('intersect', 'union', 'except') if re.search(rf'\b{k}\b', s)}
    if re.search(r'\bnot\s+in\s*\(\s*select', s): setop.add('not in')
    elif re.search(r'\bin\s*\(\s*select', s): setop.add('in sub')
    if a.find(exp.Except) is None and a.find(exp.Union) is None:
        sel = a.find(exp.Select); proj = tuple(sorted(re.sub(r'\b\w+\.', '', e.sql().lower()) for e in sel.expressions)) if sel else ()
    else: proj = ('<set>',)
    return dict(setop=setop, proj=proj, distinct=' distinct ' in f' {s} ', count='count(' in s.replace(' ', ''),
                group=a.find(exp.Group) is not None, order=a.find(exp.Order) is not None, nsel=s.count('select'))


def kind(w, g):
    a, b = parts(w), parts(g)
    if a is None or b is None: return ['解析失败']
    k = []
    if a['setop'] != b['setop']: k.append('集合')
    if a['proj'] != b['proj']: k.append('投影')
    if a['distinct'] != b['distinct'] or a['group'] != b['group']: k.append('重数')
    if a['order'] != b['order']: k.append('排序')
    return k or ['其他(条件/连接)']


if __name__ == '__main__':
    for nm in ('CoSQL train', 'SParC train'):
        T = CACHES[nm]()
        if 'SParC' in nm: T = S.set_ctx(T)
        W = [S.select(t, prune=False, use_route=False) for t in T]
        by = defaultdict(dict)
        for i, t in enumerate(T): by[t['did']][t['tid']] = i
        st = defaultdict(Counter); ks = defaultdict(Counter); imw = Counter()
        for d, m in by.items():
            js = sorted(m); gs = [T[m[j]]['gold'] for j in js]
            wrong = [j for j in js if not W[m[j]]['ok']]
            for p, j in enumerate(js):
                i = m[j]; t = T[i]; dep = '首轮' if p == 0 else ('第2轮' if p == 1 else '第3轮+')
                anc = label(gs, p)[0] if p else '-'
                c = st[dep]; c['n'] += 1
                prev_bad = p > 0 and not W[m[js[p - 1]]]['ok']; c['上轮错'] += prev_bad
                if W[i]['ok']: c['对·上轮错'] += prev_bad; continue
                c['错'] += 1; c['错·上轮错'] += prev_bad
                nor = not any(x['ok'] for x in t['cands']); c['池无对'] += nor; c['池无对·上轮错'] += nor and prev_bad
                c['池错·唯一错轮'] += len(wrong) == 1; c['池无对·唯一错轮'] += nor and len(wrong) == 1
                c['锚' + anc] += 1
                for k in kind(W[i]['sql'], t['gold']): ks[(dep, '池无对' if nor else '池有对')][k] += 1
        print(f'===== {nm}  轮 {len(T)} 段 {len(by)}')
        for dep in ('首轮', '第2轮', '第3轮+'):
            c = st[dep]; n = c['n']; e = max(1, c['错']); ok_n = n - c['错']
            perr = c['错·上轮错'] / max(1, c['上轮错']); pok = (c['错'] - c['错·上轮错']) / max(1, n - c['上轮错'])
            print(f"{dep}: n {n} 错 {c['错']} ({100*c['错']/n:.1f}%) | 池无对 {c['池无对']} ({100*c['池无对']/e:.0f}% of 错) | 唯一错轮 {c['池错·唯一错轮']}(其中池无对 {c['池无对·唯一错轮']})"
                  f" | 错率 上轮错时 {100*perr:.0f}% vs 上轮对时 {100*pok:.0f}%;错中上轮错 {100*c['错·上轮错']/e:.0f}%,池无对中上轮错 {100*c['池无对·上轮错']/max(1,c['池无对']):.0f}%"
                  + (f" | 错的锚点 上一轮 {c['锚上一轮']} 更早 {c['锚更早轮']} 无依赖 {c['锚无依赖']}" if dep != '首轮' else ''))
        for key in sorted(ks):
            v = ks[key]; tot = sum(v.values())
            print(f'   {key[0]} {key[1]}(多标签,{tot}):', ' '.join(f'{k} {x}' for k, x in v.most_common()))
