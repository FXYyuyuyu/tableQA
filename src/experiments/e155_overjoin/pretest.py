#!/usr/bin/env python3
"""e155 预测试(train 镜像,零 GPU;gold 只用于打分):"多连一张表"分歧的开火面、基率与词面证据的判准。

对每轮:现役规则数票选出簇与代表;若另有一个簇,其代表与选中代表的"用表集合"恰差一张表 X(一方是另一方的真超集),
且 X 的列只出现在 JOIN 条件里(不输出、不过滤)——即 X 只起半连接过滤 / 制造重复的作用——记为一个"多连表分歧"。
证据(gold-free):X 的表名词(按 _ 拆词、去复数)是否出现在当前问句或本对话此前问句中。
  证据"提到 X" → 倾向连 X 的一方;"没提到" → 倾向不连的一方。
报:分歧轮数、恰一方对的轮数、其中"不连"一方对的比例(基率)、证据的判准与按证据改选的净胜负。
"""
import json, os, re, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, 'src/experiments/e149_oracle_anatomy')
import anatomy as A
from transform_probe import canon, run
import sqlglot
from sqlglot import exp
from mtsql.data.loader import load_dialogues


def table_use(sql):
    """返回 (用表集合, {表: 是否只出现在 JOIN ON 中})。"""
    try: t = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None
    if t is None: return None
    alias = {}
    for tb in t.find_all(exp.Table): alias[(tb.alias or tb.name).lower()] = tb.name.lower()
    tabs = set(alias.values())
    on_cols = set()
    for j in t.find_all(exp.Join):
        on = j.args.get('on')
        if on is not None:
            for c in on.find_all(exp.Column): on_cols.add(id(c))
    used_outside = set()
    for c in t.find_all(exp.Column):
        if id(c) in on_cols: continue
        if c.table: used_outside.add(alias.get(c.table.lower(), c.table.lower()))
    return tabs, {x: x not in used_outside for x in tabs}


def words(name):
    ws = [w for w in re.split(r'[_\s]+', name.lower()) if w]
    out = set()
    for w in ws:
        out.add(w); out.add(w[:-1] if w.endswith('s') else w)
        if w.endswith('ies'): out.add(w[:-3] + 'y')
    return {w for w in out if len(w) >= 3}


def main():
    keys, META, SQL, _ = A.load('train')
    mids = json.load(open('src/experiments/e147_train_mirror/mirror_ids.json'))
    D = load_dialogues('sparc', 'train')
    Q = {k: [t['utterance'] for t in D[mids[int(k[0])]]['interaction'][:k[1] + 1]] for k in keys}
    jobs = sorted({(SQL[(n, k)], META[k]['db']) for n in A.NM for k in keys} | {(META[k]['gold'], META[k]['db']) for k in keys})
    with ProcessPoolExecutor(max_workers=20) as ex: RAW = dict(ex.map(run, jobs, chunksize=64))
    CAN = {a: canon(r) for a, r in RAW.items()}

    def ok(s, k):
        g = (META[k]['gold'], META[k]['db']); c = CAN.get((s, META[k]['db']))
        if c is None or c != CAN[g]: return False
        return canon(RAW[(s, META[k]['db'])], True) == canon(RAW[g], True) if 'order by' in META[k]['gold'].lower() else True

    N = len(keys); rows = []
    for k in keys:
        g = defaultdict(list)
        for n in A.NM:
            c = CAN.get((SQL[(n, k)], META[k]['db']))
            if c is not None: g[c].append(n)
        if len(g) < 2: continue
        order = sorted(g, key=lambda c: (-len(g[c]), min(A.NM.index(n) for n in g[c])))
        rep = lambda c: max(g[c], key=lambda n: (float(A.E.SIGN @ A.E.form(SQL[(n, k)])), -A.NM.index(n)))
        top = rep(order[0]); tu = table_use(SQL[(top, k)])
        if tu is None: continue
        for c in order[1:]:
            other = rep(c); ou = table_use(SQL[(other, k)])
            if ou is None: continue
            big, small, bigu = (tu, ou, tu) if tu[0] > ou[0] else ((ou, tu, ou) if ou[0] > tu[0] else (None, None, None))
            if big is None or len(big[0] - small[0]) != 1: continue
            x = next(iter(big[0] - small[0]))
            if not bigu[1].get(x): continue                     # X 只在 JOIN 条件中出现
            joined_is_top = tu[0] > ou[0]
            ment = bool(words(x) & set(re.findall(r'[a-z]+', ' '.join(Q[k]).lower())))
            rows.append(dict(k=k, x=x, joined_is_top=joined_is_top, mention=ment,
                             ok_top=ok(SQL[(top, k)], k), ok_other=ok(SQL[(other, k)], k), v_top=len(g[order[0]]), v_other=len(g[c])))
            break
    dec = [r for r in rows if r['ok_top'] != r['ok_other']]
    nojoin_right = [r for r in dec if (r['ok_other'] if r['joined_is_top'] else r['ok_top'])]
    print(f'train 镜像 {N} 轮;"多连一张表(只在 JOIN 中)"分歧 {len(rows)} 轮({100*len(rows)/N:.1f}%),恰一方对 {len(dec)}')
    print(f'  恰一方对时,"不连"的一方对 {len(nojoin_right)}/{len(dec)}({100*len(nojoin_right)/max(len(dec),1):.0f}%);'
          f'选中簇是"连"的一方 {sum(r["joined_is_top"] for r in dec)} 轮')
    acc = sum(1 for r in dec if r['mention'] == ((r['ok_top'] if r['joined_is_top'] else r['ok_other']))) / max(len(dec), 1)
    print(f'  词面证据(提到 X → 该连)在恰一方对的轮上判准 {100*acc:.0f}%(需 > 基率才有用)')
    print(f'  {"证据":<10}{"轮":>4}{"连的一方对":>10}')
    for m in (True, False):
        s = [r for r in dec if r['mention'] == m]
        print(f'  {"提到 X" if m else "没提到 X":<10}{len(s):>4}{sum((r["ok_top"] if r["joined_is_top"] else r["ok_other"]) for r in s):>10}')
    # 按证据改选:证据与选中簇相反时改选
    win = loss = fire = 0
    for r in rows:
        want_join = r['mention']
        if want_join == r['joined_is_top']: continue
        fire += 1; win += (r['ok_other'] and not r['ok_top']); loss += (r['ok_top'] and not r['ok_other'])
    print(f'  按证据改选:开火 {fire},改对 {win},改错 {loss},净 {win-loss:+d}({100*(win-loss)/N:+.2f}pp)')
    print(f'  其中"只在票数相差 ≤1 时改选":', end=' ')
    win = loss = fire = 0
    for r in rows:
        if r['mention'] == r['joined_is_top'] or r['v_top'] - r['v_other'] > 1: continue
        fire += 1; win += (r['ok_other'] and not r['ok_top']); loss += (r['ok_top'] and not r['ok_other'])
    print(f'开火 {fire},改对 {win},改错 {loss},净 {win-loss:+d}')
    for r in dec[:8]:
        print(f'    {r["k"]} X={r["x"]:<22} 提到={r["mention"]!s:<5} 选中=连{"表" if r["joined_is_top"] else "×"} 选中对={r["ok_top"]}  '
              f'问句: {Q[r["k"]][-1][:80]}')


if __name__ == '__main__':
    main()
