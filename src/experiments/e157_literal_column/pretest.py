#!/usr/bin/env python3
"""e157 预测试(零 GPU):字面量挂列的库内证据。

对 SQL 中每个 `列 = '字符串'`(含 IN 列表)字面量:查原库里**哪些列**含该值(大小写不敏感、去首尾空白)。
  唯一列  :库里只有一列含该值;
  多列歧义:两列及以上含该值(如 City 与 AirportName 都有 'Alton')。
证据 E = 在"含该值的列"中,选列名(按 _ 与驼峰拆词、去复数)与问句词重叠最多的那列;无重叠或并列 → 不表态。

A. train(全部 9025 轮 gold):gold 字面量里多列歧义的比例;在歧义字面量上证据 E 选中 gold 所用列的判准(= 证据可信度)。
B. train 镜像 / dev 现役候选:候选字面量挂在**不含该值的列**上(可证伪)与挂在"歧义但证据反对"的列上各有多少;
   dev 上与"EX 对 TS 错"的 73 轮的交集。
"""
import json, os, re, sqlite3, sys
from collections import Counter, defaultdict
sys.path.insert(0, 'src/experiments/e149_oracle_anatomy')
import anatomy as A
import sqlglot
from sqlglot import exp
from mtsql.data.loader import load_dialogues

ORIG = lambda db: os.path.join(A.DD, 'database', db, db + '.sqlite')
_IDX = {}


def value_index(db):
    """{小写去空白的值: {(表小写, 列小写)}}(只收字符串值)。"""
    if db in _IDX: return _IDX[db]
    idx = defaultdict(set)
    try:
        con = sqlite3.connect(f'file:{ORIG(db)}?mode=ro', uri=True); con.text_factory = lambda b: b.decode(errors='ignore')
        for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
            for c in [r[1] for r in con.execute(f'PRAGMA table_info("{t}")').fetchall()]:
                for (v,) in con.execute(f'SELECT DISTINCT "{c}" FROM "{t}" LIMIT 5000').fetchall():
                    if isinstance(v, str) and v.strip(): idx[v.strip().lower()].add((t.lower(), c.lower()))
        con.close()
    except Exception: pass
    _IDX[db] = idx
    return idx


def split_words(name):
    s = re.sub(r'([a-z])([A-Z])', r'\1 \2', name)
    out = set()
    for w in re.split(r'[_\s]+', s.lower()):
        if len(w) >= 3: out |= {w, w[:-1] if w.endswith('s') else w}
    return out


def literals(sql):
    """[(表或别名 小写 / None, 列小写, 值)]。"""
    try: t = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None
    if t is None: return None
    alias = {}
    for tb in t.find_all(exp.Table): alias[(tb.alias or tb.name).lower()] = tb.name.lower()
    tabs = {tb.name.lower() for tb in t.find_all(exp.Table)}
    out = []
    def add(col, lit):
        tb = alias.get(col.table.lower(), col.table.lower()) if col.table else None
        out.append((tb, col.name.lower(), lit.this, tabs))
    for node in list(t.find_all(exp.EQ)):
        l, r = node.left, node.right
        if isinstance(l, exp.Column) and isinstance(r, exp.Literal) and r.is_string: add(l, r)
        elif isinstance(r, exp.Column) and isinstance(l, exp.Literal) and l.is_string: add(r, l)
    for node in t.find_all(exp.In):
        if isinstance(node.this, exp.Column):
            for lit in node.expressions:
                if isinstance(lit, exp.Literal) and lit.is_string: add(node.this, lit)
    return out


def evidence(question_text, holders):
    q = set(re.findall(r'[a-z]+', question_text.lower()))
    q |= {w[:-1] for w in q if w.endswith('s')}
    sc = {h: len(split_words(h[1]) & q) + 0.5 * len(split_words(h[0]) & q) for h in holders}
    best = max(sc.values()) if sc else 0
    tops = [h for h, v in sc.items() if v == best]
    return tops[0] if best > 0 and len(tops) == 1 else None


def classify(sql, db, qtext):
    """每个字面量:'唯一列·挂对' / '唯一列·挂错(可证伪)' / '歧义·证据支持' / '歧义·证据反对' / '歧义·证据不表态' / '库中无此值'。"""
    lits = literals(sql)
    if lits is None: return None
    idx = value_index(db); res = []
    for tb, col, val, tabs in lits:
        holders = idx.get(val.strip().lower(), set())
        if not holders: res.append('库中无此值'); continue
        mine = {h for h in holders if h[1] == col and (tb is None or h[0] == tb)}
        if len({h[1] for h in holders}) == 1:
            res.append('唯一列·挂对' if mine else '唯一列·挂错(可证伪)'); continue
        e = evidence(qtext, holders)
        if e is None: res.append('歧义·证据不表态')
        else: res.append('歧义·证据支持' if e in mine else '歧义·证据反对')
    return res


def main():
    # A. train gold:证据在歧义字面量上的判准
    D = load_dialogues('sparc', 'train'); stat = Counter()
    for d in D:
        hist = []
        for t in d['interaction']:
            hist.append(t['utterance'])
            r = classify(t['query'], d['database_id'], ' '.join(hist))
            if r: stat.update(r)
    tot = sum(stat.values()); amb = stat['歧义·证据支持'] + stat['歧义·证据反对'] + stat['歧义·证据不表态']
    print(f'A. train gold 字符串字面量 {tot} 个:' + ' / '.join(f'{k} {v}({100*v/tot:.1f}%)' for k, v in stat.most_common()))
    print(f'   歧义 {amb} 个;证据表态时判准(选中 gold 所用列){100*stat["歧义·证据支持"]/max(stat["歧义·证据支持"]+stat["歧义·证据反对"],1):.1f}%,'
          f'表态率 {100*(stat["歧义·证据支持"]+stat["歧义·证据反对"])/max(amb,1):.0f}%')
    # B. 候选
    for split in ('train', 'dev'):
        keys, META, SQL, TSL = A.load(split)
        if split == 'train':
            mids = json.load(open('src/experiments/e147_train_mirror/mirror_ids.json'))
            Q = {k: ' '.join(t['utterance'] for t in D[mids[int(k[0])]]['interaction'][:k[1] + 1]) for k in keys}
        else:
            Dv = load_dialogues('sparc', 'dev')
            Q = {k: ' '.join(t['utterance'] for t in Dv[int(k[0])]['interaction'][:k[1] + 1]) for k in keys}
        st = Counter(); turns = Counter()
        for k in keys:
            flags = set()
            for n in A.NM:
                r = classify(SQL[(n, k)], META[k]['db'], Q[k])
                if r: st.update(r); flags |= set(r)
            for f in flags: turns[f] += 1
        tot = sum(st.values())
        print(f'\nB. {split} 8 候选字面量 {tot} 个:' + ' / '.join(f'{k} {v}({100*v/tot:.1f}%)' for k, v in st.most_common()))
        print(f'   含"唯一列·挂错"的轮 {turns["唯一列·挂错(可证伪)"]};含"歧义·证据反对"的轮 {turns["歧义·证据反对"]}')
        if split == 'dev':
            DEP = {(x.split('|')[0], int(x.split('|')[1])): v for x, v in json.load(open('src/experiments/e156_im_anatomy/deploy_ts.json')).items()}
            R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
            from collections import defaultdict as dd
            by = dd(dict)
            for r in R: by[int(r['dialog_id'])][r['turn_id']] = None
            lines = [l.rstrip('\n') for l in open('src/experiments/e154_ts_hedge/out/pred_e154_X.sql', encoding='utf-8')]
            it = iter(lines); pred = {}
            for i in range(max(by) + 1):
                if i > 0: next(it)
                for j in sorted(by.get(i, {})): pred[(str(i), j)] = next(it)
            wrong = [k for k in keys if not DEP[k]]
            c = Counter()
            for k in wrong:
                r = classify(pred[k], META[k]['db'], Q[k]) or []
                for f in set(r): c[f] += 1
            print(f'   现役部署 TS 错 {len(wrong)} 轮中:' + ' / '.join(f'含 {f} {v}' for f, v in c.most_common()))


if __name__ == '__main__':
    main()
