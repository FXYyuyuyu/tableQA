#!/usr/bin/env python3
"""e174 J5(用户第 3 点:单轮机制迁移到首轮):首轮"SELECT * vs 具体列"与"每组计数是否带分组键"两个习惯决定,
比较 部署答案 / SParC 首轮近邻多数票 / SParC+CoSQL 首轮近邻多数票 与 gold 的一致率(train 镜像首轮,近邻排除同库)。"""
import json, os, re, sys
from collections import Counter
sys.path[:0] = [os.getcwd(), 'src']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import sqlglot
from sqlglot import exp
TOK = re.compile(r"[a-z0-9']+")
STOP = set('the a an of for and or in on to is are what which who show list give me all each with by that their its how many number find'.split())


def feats(sql):
    try: t = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None
    s = t if isinstance(t, exp.Select) else t.find(exp.Select)
    if s is None: return None
    star = any(isinstance(e, exp.Star) or (isinstance(e, exp.Column) and isinstance(e.this, exp.Star)) for e in s.expressions)
    grpkey = None
    if s.args.get('group') and any(e.find(exp.Count) for e in s.expressions):
        gk = {g.sql().lower().split('.')[-1] for g in s.args['group'].expressions}
        grpkey = any((e.sql().lower().split('.')[-1] in gk) for e in s.expressions if not e.find(exp.AggFunc))
    return dict(star=star, grpkey=grpkey)


def toks(q): return {w for w in TOK.findall(q.lower()) if w not in STOP}


def pool(name):
    D = json.load(open(f'data/{name}/train.json'))
    out = []
    for d in D:
        if not d['interaction']: continue
        t = d['interaction'][0]; f = feats(t['query'])
        if f: out.append((toks(t['utterance']), d['database_id'], f))
    return out


def predict(q, db, P, key, k=6):
    qt = toks(q)
    cand = [(len(qt & t) / max(len(qt | t), 1), f[key]) for t, d, f in P if d != db and f[key] is not None]
    top = sorted(cand, key=lambda x: -x[0])[:k]
    if not top: return None
    c = Counter(v for _, v in top)
    return c[True] > c[False]


def main():
    SP, CO = pool('sparc'), pool('cosql')
    Mprev = json.load(open('src/experiments/e172_pool_shape/pool_prev_train.json'))
    mids = json.load(open('src/experiments/e147_train_mirror/mirror_ids.json'))
    from mtsql.data.loader import load_dialogues
    D = load_dialogues('sparc', 'train')
    rows = []
    for m in mids:
        d = D[m]; t = d['interaction'][0]; key = d['database_id'] + '\x1f' + t['utterance']
        if key not in Mprev: continue
        g, p = feats(t['query']), feats(Mprev[key])
        if g and p: rows.append((t['utterance'], d['database_id'], g, p))
    print(f'train 镜像首轮 {len(rows)};检索池:SParC 首轮 {len(SP)} / CoSQL 首轮 {len(CO)}')
    for key in ('star', 'grpkey'):
        R = [r for r in rows if r[2][key] is not None and r[3][key] is not None]
        c = Counter()
        for q, db, g, p in R:
            a = predict(q, db, SP, key); b = predict(q, db, SP + CO, key)
            c['n'] += 1; c['部署'] += p[key] == g[key]; c['SParC近邻'] += a == g[key]; c['合并近邻'] += b == g[key]
            if p[key] != g[key]:
                c['部署错'] += 1; c['部署错·SParC近邻对'] += a == g[key]; c['部署错·合并近邻对'] += b == g[key]
            else:
                c['部署对·SParC近邻错'] += a != g[key]; c['部署对·合并近邻错'] += b != g[key]
        n = c['n']
        print(f'\n## {"SELECT * vs 具体列" if key == "star" else "每组计数是否带分组键"}(n={n},gold 为真 {sum(r[2][key] for r in R)})')
        print(f'  一致率:部署 {100*c["部署"]/n:.1f}% / SParC 近邻 {100*c["SParC近邻"]/n:.1f}% / SParC+CoSQL 近邻 {100*c["合并近邻"]/n:.1f}%')
        print(f'  部署错 {c["部署错"]} 轮:SParC 近邻能改对 {c["部署错·SParC近邻对"]} / 合并近邻能改对 {c["部署错·合并近邻对"]};'
              f'部署对的轮上近邻给反:SParC {c["部署对·SParC近邻错"]} / 合并 {c["部署对·合并近邻错"]}')


if __name__ == '__main__':
    main()
