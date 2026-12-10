"""e008c': train GOLD transition-pattern retrieval.

The only untested lever that injects EXTERNAL CORRECT information (train gold transitions), rather
than re-encoding the model's own prediction (state/edit/temperature candidates — all inert or
negative). Reverse-explains Rose-SQL: it retrieves clean gold transition patterns, not dirty self
state.

Index: every adjacent train turn pair -> (operation, prev_utterance, prev_sql, cur_utterance,
cur_sql), bucketed by operation. Retrieve k same-operation examples ranked by current-question token
overlap. Inject as demonstrations of "previous SQL + this kind of follow-up -> current SQL"."""
import json
import os
import re
import threading
from collections import defaultdict

_TLS = threading.local()
import hashlib as _hl


def db_part(db, n):
    """e272:train 库按 md5 分成 n 个互不相交的组。"""
    return int(_hl.md5((db or '').encode()).hexdigest(), 16) % n


_DROP = set()          # e330:示例池剔除集("问句\x1fgold" 规范键;由 runner 按 cfg.demo_drop 载入)


def _dk(q, sql):
    import re as _r
    return ' '.join((q or '').lower().split()) + '\x1f' + ' '.join(_r.sub(r'([!<>])\s+=', r'\1=', sql or '').lower().split())


def keep_db(db):
    """e272:检索 / 经验来源是否可用 —— 排除当前库(e147),且(若配置 retrieval_partition = g/n)只保留第 g 组的库。"""
    ex = getattr(_TLS, 'exclude_db', None)
    if ex and db == ex: return False
    p = getattr(_TLS, 'partition', None)
    return not p or db_part(db, p[1]) == p[0]   # per-thread oracle target_shape for the box-embedding ceiling test (e061)

from mtsql.common import REPO_ROOT
from mtsql.data.loader import load_dialogues
from mtsql.state.rolestate import vector as rs_vector

_BACKREF = re.compile(r'\b(these|those|them|the above|the ones?|it|that|there|same)\b')
_STOP = set('what which who whose how many the a an of in on for to is are was list show give '
            'find all and or with by name names number'.split())


def classify_op(cur_q):
    q = ' ' + cur_q.lower().strip() + ' '
    back = bool(_BACKREF.search(q))
    if re.search(r'how many|number of|count of|total number', q):
        return 'AGGREGATE'
    if re.search(r'\border by|\bsort|highest|lowest|most|least|maximum|minimum|top ', q):
        return 'SORT'
    if re.search(r'\balso\b|as well|in addition|\btoo\b|other than|except|not (in|one of)', q):
        return 'SET'
    if not back:
        return 'SCRATCH'
    return 'REFINE'


def _toks(s):
    return {w for w in re.findall(r'[a-z][a-z0-9]+', s.lower()) if w not in _STOP and len(w) > 2}


_FORM = set('what which who whose how many list show give find all name names number'.split())


def _form_toks(q):
    """e075: QUESTION-FORM tokens — the opening phrasing plus the wh/list/all/names words that the
    normal _STOP list DELIBERATELY strips. These words carry the PROJECTION CONVENTION signal
    (SELECT * vs named columns vs DISTINCT name), which is the largest first-turn error class
    (54% of 'structure right, details wrong'). Lexical ranking alone is blind to them."""
    w = re.findall(r'[a-z]+', (q or '').lower())
    return set(w[:3]) | (set(w) & _FORM)


def _toks_list(s):
    return [w for w in re.findall(r'[a-z][a-z0-9]+', s.lower()) if w not in _STOP and len(w) > 2]


def pair_key(prev_q, cur_q):
    """Context-pair embedding key: makes elliptical follow-ups content-ful (e015 audit fix)."""
    return f'{(prev_q or "").strip()} [SEP] {(cur_q or "").strip()}'


class TransitionIndex:
    """v2 (C2): each train transition also stores the gold cur-SQL Role-State vector, enabling the
    ISOMORPHISM CHECK that e008c' lacked (its absence caused cross-DB structure mimicry, -1pp TS)."""

    def __init__(self, dataset='sparc'):
        self.dataset = dataset
        self.path = os.path.join(REPO_ROOT, 'src', 'runs', f'_transition_index_{dataset}_v2.json')
        self.buckets = self._load_or_build(dataset)
        self._emb = None

    def _load_or_build(self, dataset):
        if os.path.exists(self.path):
            return json.load(open(self.path, encoding='utf-8'))
        buckets = defaultdict(list)
        for d in load_dialogues(dataset, 'train'):
            turns = d['interaction']
            for j in range(1, len(turns)):
                op = classify_op(turns[j]['utterance'])
                pv = rs_vector(turns[j - 1]['query'])       # gold PREV-SQL Role-State (the "from" state)
                cv = rs_vector(turns[j]['query'])           # gold CUR-SQL Role-State
                buckets[op].append({'prev_q': turns[j - 1]['utterance'], 'prev_sql': turns[j - 1]['query'],
                                    'cur_q': turns[j]['utterance'], 'cur_sql': turns[j]['query'],
                                    'prev_rs': list(pv) if pv is not None else None,
                                    'rs': list(cv) if cv is not None else None})
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        json.dump(buckets, open(self.path, 'w', encoding='utf-8'), ensure_ascii=False)
        return buckets

    def first_turns(self):
        """e067: train FIRST turns (j=0) as SELF-CONTAINED single-turn examples. The transition index
        deliberately skips j=0, so a dev FIRST turn currently retrieves FOLLOW-UP examples (elliptical,
        context-dependent) = wrong pool. This builds the matching pool for turn-0."""
        if getattr(self, '_first', None) is not None:
            return self._first
        path = os.path.join(REPO_ROOT, 'src', 'runs', f'_first_turn_index_{self.dataset}.json')
        if os.path.exists(path):
            self._first = json.load(open(path, encoding='utf-8'))
            return self._first
        out = []
        for d in load_dialogues(self.dataset, 'train'):
            t0 = d['interaction'][0]
            out.append({'cur_q': t0['utterance'], 'cur_sql': t0['query']})
        json.dump(out, open(path, 'w', encoding='utf-8'), ensure_ascii=False)
        self._first = out
        return out

    def _first_emb(self):
        """e120: bge 向量索引(训练集首轮问句,与 dev 缓存同一编码口径 ' [SEP] 问句')。缺文件则返回 None。"""
        if getattr(self, '_femb', None) is not None:
            return self._femb if self._femb is not False else None
        import numpy as np
        p = os.path.join(REPO_ROOT, 'src', 'runs', f'_emb_first_train_{self.dataset}.npy')
        self._femb = np.load(p) if os.path.exists(p) else False
        return self._femb if self._femb is not False else None

    def retrieve_first(self, cur_q, k=6, by_op=False, op_bonus=0.25, form_bonus=0.0, embed=False, skel_ref=None):
        """e264:skel_ref = 本链首轮初版 SQL 时,DAIL-SQL 式两阶段 —— 先按原方式取前 30,再按 gold 骨架与初版骨架的词元 Jaccard 重排(同分保持原名次)。"""
        if skel_ref and getattr(_TLS, 'first_skel_mode', 'jaccard') == 'role':
            # e266:Rose-SQL 式 Role-State 同构 —— 原排序前 200 中只留 gold 角色向量 = 初版角色向量者(保持原名次),不足 k 用原名次补齐
            ref = rs_vector(skel_ref)
            pool200 = self._retrieve_first0(cur_q, 200, by_op, op_bonus, form_bonus, embed)
            iso = [e for e in pool200 if ref is not None and rs_vector(e['cur_sql']) == ref]
            return (iso + [e for e in pool200 if e not in iso])[:k]
        if skel_ref:
            pool30 = self.retrieve_first(cur_q, 30, by_op=by_op, op_bonus=op_bonus, form_bonus=form_bonus, embed=embed)
            ref = set(re.findall(r'[a-z_]+|[<>=!]+|\(|\)|\*', skeletonize(skel_ref).lower()))
            def sim(e):
                t = set(re.findall(r'[a-z_]+|[<>=!]+|\(|\)|\*', skeletonize(e['cur_sql']).lower()))
                return len(ref & t) / max(len(ref | t), 1)
            order = sorted(range(len(pool30)), key=lambda i: (-sim(pool30[i]), i))
            return [pool30[i] for i in order[:k]]
        return self._retrieve_first0(cur_q, k, by_op, op_bonus, form_bonus, embed)

    def _retrieve_first0(self, cur_q, k=6, by_op=False, op_bonus=0.25, form_bonus=0.0, embed=False):
        """rank train FIRST turns by token overlap with the current (self-contained) question.

        e120 修正:原实现**只按词面重叠**排序,忽略调用方的检索器设置 —— 于是"向量检索"通道在首轮
        退化成与词面通道完全相同的示例(实测 Jaccard 1.000),四个检索通道的首轮输入塌缩成同一条排序的
        嵌套子集(而追问轮 retrieve() 下向量与词面只重合 0.05)。embed=True 时改用 bge 余弦排序。
        by_op (e072, user's spec): first BUCKET by the question's operation (classify_op), so the
        demos share the query's operation type; falls back to the global pool if the bucket is thin.
        Measured motivation: without bucketing only 63% of top-6 share the query's operation."""
        pool = self.first_turns()
        excl = getattr(_TLS, 'exclude_db', None) or getattr(_TLS, 'partition', None)   # e147 同库排除 / e272 分组
        keep = None
        if excl:
            fdb = self._db_lists()[1]
            keep = [i for i in range(len(pool)) if keep_db(fdb[i])]
        if _DROP:                                              # e330:剔除示例
            keep = [i for i in (keep if keep is not None else range(len(pool))) if _dk(pool[i]['cur_q'], pool[i]['cur_sql']) not in _DROP]
            if not excl: fdb = self._db_lists()[1]
        if embed:
            V = self._first_emb(); qv = self._qvec(pair_key('', cur_q))
            if V is not None and qv is not None:
                import numpy as np
                sims = V @ np.asarray(qv, dtype='float32')
                _ks = set(keep) if keep is not None else None
                order = [i for i in np.argsort(-sims) if _ks is None or i in _ks]
                return [pool[i] for i in order[:k]]
        if keep is not None:
            pool = [pool[i] for i in keep]
        qt = _toks(cur_q)
        if form_bonus:
            # e075: FORM-AWARE ranking. Keeps lexical ranking primary (measured: at bonus<=0.2 the
            # mean lexical overlap is UNCHANGED at 1.320) while raising demo/gold projection-form
            # agreement 51% -> 64%. Unlike the operation axis (model already 95.7% correct on first
            # turns), projection convention is what the model actually gets wrong.
            qf = _form_toks(cur_q)
            return sorted(pool, key=lambda e: -(len(qt & _toks(e['cur_q'])) +
                                                form_bonus * len(qf & _form_toks(e['cur_q']))))[:k]
        if by_op == 'soft':
            # e073: SOFT op preference — keep LEXICAL ranking primary, add a small same-op bonus as a
            # tie-breaker. Avoids the two measured failure modes of hard bucketing: (a) classify_op is
            # only 88% faithful so a hard filter EXCLUDES correct demos, (b) thin buckets (SORT 125,
            # SET 6) force much worse lexical matches (overlap 1.32 -> 1.22 words, 27% of turns worse).
            op = classify_op(cur_q)
            return sorted(pool, key=lambda e: -(len(qt & _toks(e['cur_q'])) +
                                                (op_bonus if classify_op(e['cur_q']) == op else 0.0)))[:k]
        if by_op == 'mix':
            # e074: PARALLEL union — keep the pure-lexical top-(k-m) intact AND add the top-m examples
            # from the same-op subset. Guarantees both channels are present without letting the op
            # filter displace the best lexical matches (which is what hard bucketing does).
            m = max(1, k // 3)
            lex = sorted(pool, key=lambda e: -len(qt & _toks(e['cur_q'])))
            op = classify_op(cur_q)
            same = [e for e in lex if classify_op(e['cur_q']) == op]
            out = lex[:k - m]
            for e in same:
                if len(out) >= k:
                    break
                if e not in out:
                    out.append(e)
            for e in lex:
                if len(out) >= k:
                    break
                if e not in out:
                    out.append(e)
            return out[:k]
        if by_op:
            op = classify_op(cur_q)
            sub = [e for e in pool if classify_op(e['cur_q']) == op]
            if len(sub) >= k:
                pool = sub
        return sorted(pool, key=lambda e: -len(qt & _toks(e['cur_q'])))[:k]


    # ---- e147:train 镜像集支持(同库排除 + train 问句向量)----
    def _db_lists(self):
        """按建库顺序回放 train 对话,得到每个桶条目 / 首轮条目的数据库 id(并逐条核对问句,确保对齐)。"""
        if getattr(self, '_dbl', None) is not None:
            return self._dbl
        bdb = defaultdict(list); fdb = []
        for d in load_dialogues(self.dataset, 'train'):
            turns = d['interaction']; db = d['database_id']
            fdb.append((db, turns[0]['utterance']))
            for j in range(1, len(turns)):
                bdb[classify_op(turns[j]['utterance'])].append((db, turns[j]['utterance']))
        for op, items in self.buckets.items():
            assert len(items) == len(bdb[op]) and all(a['cur_q'] == b[1] for a, b in zip(items, bdb[op])), f'桶 {op} 未对齐'
        ft = self.first_turns()
        assert len(ft) == len(fdb) and all(a['cur_q'] == b[1] for a, b in zip(ft, fdb)), '首轮池未对齐'
        self._dbl = ({op: [x[0] for x in v] for op, v in bdb.items()}, [x[0] for x in fdb])
        return self._dbl

    def _qvec(self, key):
        """查询向量:先查 dev 缓存;查不到(train 镜像集)则用 train 库里同一 (上一轮问句, 当前问句) 的向量。"""
        E = self._load_embeddings()
        if not E:
            return None
        if key in E['dev']:
            return E['dev'][key]
        if getattr(self, '_trainq', None) is None:
            import numpy as np
            m = {}
            for op, items in self.buckets.items():
                if op in E['train']:
                    for e, v in zip(items, E['train'][op]): m[pair_key(e['prev_q'], e['cur_q'])] = v
            V = self._first_emb()
            if V is not None:
                for e, v in zip(self.first_turns(), V): m[pair_key('', e['cur_q'])] = np.asarray(v, dtype='float32')
            self._trainq = m
        return self._trainq.get(key)

    def _load_embeddings(self):
        """Lazy-load precomputed bge embeddings (B). train per-op .npy + dev {q: vec} json.
        Returns False if not built (falls back to token overlap)."""
        if self._emb is not None:
            return self._emb
        import numpy as np
        base = os.path.join(REPO_ROOT, 'src', 'runs')
        dev_path = os.path.join(base, f'_emb_dev_{self.dataset}.json')
        if not os.path.exists(dev_path):
            self._emb = False
            return False
        dev = json.load(open(dev_path))
        train = {}
        for op in self.buckets:
            p = os.path.join(base, f'_emb_train_{self.dataset}_{op}.npy')
            if os.path.exists(p):
                train[op] = np.load(p)
        self._emb = {'dev': {k: np.asarray(v, dtype='float32') for k, v in dev.items()}, 'train': train}
        return self._emb

    def _ensure_bm25(self, op):
        """Lazy per-bucket BM25 stats over the CONTEXT-PAIR tokens (prev_q + cur_q). IDF up-weights rare
        tokens = exact table/column/value names, the strongest structural signal (user's hybrid insight)."""
        import math
        if not hasattr(self, '_bm25'):
            self._bm25 = {}
        if op in self._bm25:
            return self._bm25[op]
        pool = self.buckets.get(op, [])
        docs = [_toks_list(f"{e['prev_q']} {e['cur_q']}") for e in pool]
        N = max(len(docs), 1)
        df = defaultdict(int)
        for d in docs:
            for t in set(d):
                df[t] += 1
        idf = {t: math.log(1 + (N - n + 0.5) / (n + 0.5)) for t, n in df.items()}
        avgdl = sum(len(d) for d in docs) / N
        self._bm25[op] = (docs, idf, avgdl or 1.0)
        return self._bm25[op]

    def _bm25_scores(self, op, q_toks, k1=1.5, b=0.75):
        from collections import Counter
        docs, idf, avgdl = self._ensure_bm25(op)
        qset = set(q_toks)
        out = []
        for d in docs:
            tf = Counter(d); dl = len(d) or 1
            s = 0.0
            for t in qset:
                f = tf.get(t, 0)
                if f:
                    s += idf.get(t, 0.0) * (f * (k1 + 1)) / (f + k1 * (1 - b + b * dl / avgdl))
            out.append(s)
        return out

    def retrieve(self, cur_q, k=2, from_rs=None, embed=False, prev_q='', hybrid=False, bm25=False):
        """Retrieve k same-operation transitions. Ranking: bge cosine over CONTEXT-PAIR embeddings
        (embed=True, B; keyed by "<prev_q> [SEP] <cur_q>" so elliptical follow-ups are content-ful)
        else token overlap. C2 iso filter: if from_rs given, keep ONLY transitions whose train
        prev-SQL Role-State is isomorphic to the current 'from' state (fixes e008c' cross-DB mimicry)."""
        op = classify_op(cur_q)
        pool = self.buckets.get(op, [])
        if not pool:
            return []
        order = None
        if bm25:                                        # pure BM25 lexical ranking (IDF-weighted; no rerank)
            q_toks = _toks_list(cur_q) + _toks_list(prev_q)
            bm = self._bm25_scores(op, q_toks)
            order = sorted(range(len(pool)), key=lambda i: -bm[i])
        elif hybrid:
            # Layer 1: BM25 lexical recall (exact table/col/value names dominate); Layer 2: embedding
            # rerank of the shortlist (semantic tie-break). Falls back to BM25-only if no embeddings.
            q_toks = _toks_list(cur_q) + _toks_list(prev_q)
            bm = self._bm25_scores(op, q_toks)
            shortlist = sorted(range(len(pool)), key=lambda i: -bm[i])[:max(k * 4, 24)]
            E = self._load_embeddings()
            key = pair_key(prev_q, cur_q)
            if E and key in E['dev'] and op in E['train']:
                import numpy as np
                qv = E['dev'][key]
                sims = E['train'][op] @ qv
                order = sorted(shortlist, key=lambda i: -sims[i]) + \
                        [i for i in range(len(pool)) if i not in set(shortlist)]
            else:
                order = shortlist + [i for i in range(len(pool)) if i not in set(shortlist)]
        elif embed:
            E = self._load_embeddings()
            qv = self._qvec(pair_key(prev_q, cur_q))
            if E and qv is not None and op in E['train']:
                import numpy as np
                sims = E['train'][op] @ qv                      # both L2-normalized -> cosine
                order = list(np.argsort(-sims))
        if order is None:
            qt = _toks(cur_q) | _toks(prev_q)                  # token fallback also uses context
            order = sorted(range(len(pool)),
                           key=lambda i: -len(qt & (_toks(pool[i]['cur_q']) | _toks(pool[i]['prev_q']))))
        excl = getattr(_TLS, 'exclude_db', None) or getattr(_TLS, 'partition', None)   # e147 同库排除 / e272 分组
        if excl:
            bdb = self._db_lists()[0].get(op, [])
            order = [i for i in order if keep_db(bdb[i])]
        if _DROP: order = [i for i in order if _dk(pool[i]['cur_q'], pool[i]['cur_sql']) not in _DROP]   # e330
        ranked = [pool[i] for i in order]
        if from_rs is not None:
            tgt = list(from_rs)
            ranked = [e for e in ranked if e.get('prev_rs') == tgt]
        sh = getattr(_TLS, 'target_shape', None)        # oracle-shape ceiling test (box-embedding gate)
        if sh:
            filt = [e for e in ranked if _shape_of(e['cur_sql']) == sh]
            ranked = filt or ranked                     # fall back if no same-shape example
        tops = getattr(_TLS, 'target_ops', None)        # oracle operator SET-COVER ceiling (box design)
        if tops:
            need = set(tops)
            ncore = getattr(_TLS, 'core_keep', 0)       # KEEP top-ncore lexical cores (relevance), then
            chosen = list(ranked[:ncore])               # supplement with set-cover of the MISSED operators
            covered = set().union(*[_ops_of(e['cur_sql']) for e in chosen]) & need if chosen else set()
            rest = [e for e in ranked[:40] if e not in chosen]
            while rest and len(chosen) < k and (need - covered):
                best = max(rest, key=lambda e: len((_ops_of(e['cur_sql']) & need) - covered))
                if len((_ops_of(best['cur_sql']) & need) - covered) == 0:
                    break
                covered |= _ops_of(best['cur_sql']) & need
                chosen.append(best); rest.remove(best)
            for e in ranked:                            # fill remaining slots with top lexical matches
                if len(chosen) >= k:
                    break
                if e not in chosen:
                    chosen.append(e)
            return chosen[:k]
        return ranked[:k]


def _shape_of(sql):
    try:
        import sqlglot
        from sqlglot import exp
        a = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
    except Exception:
        return 'flat'
    if any(a.find(x) for x in (exp.Union, exp.Intersect, exp.Except)):
        return 'set-operation'
    if len(list(a.find_all(exp.Select))) > 1:
        return 'nested subquery'
    if a.find(exp.Group):
        return 'group-by'
    if list(a.find_all(exp.AggFunc)):
        return 'aggregate'
    return 'flat'


def _ops_of(sql):
    """operator vocabulary set for the box-design set-cover ceiling (e061b)."""
    try:
        import sqlglot
        from sqlglot import exp
        a = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
    except Exception:
        return frozenset()
    s = set()
    j = len(list(a.find_all(exp.Join)))
    if j >= 1: s.add('J1')
    if j >= 2: s.add('J2')
    if a.find(exp.Group): s.add('GRP')
    if a.find(exp.Having): s.add('HAV')
    if a.find(exp.Order): s.add('ORD')
    if a.find(exp.Limit): s.add('LIM')
    if len(list(a.find_all(exp.Select))) > 1: s.add('SUBQ')
    for x, nm in [(exp.Union, 'UNI'), (exp.Intersect, 'INT'), (exp.Except, 'EXC')]:
        if a.find(x): s.add(nm)
    if a.find(exp.Distinct): s.add('DIST')
    for fn in a.find_all(exp.AggFunc): s.add(fn.key.upper())
    if a.find(exp.Where): s.add('WH')
    s.add('T' + str(min(len({t.name for t in a.find_all(exp.Table)}), 3)))
    return frozenset(s)


def describe_transition(prev_sql, cur_sql):
    """A short DERIVATION trace: how the current SQL is obtained from the previous one (structure-level).
    Teaches the model to CHANGE structure across turns instead of blindly inheriting the prior shape."""
    ps, cs = _shape_of(prev_sql), _shape_of(cur_sql)
    p, c = ' '.join((prev_sql or '').split()).lower(), ' '.join((cur_sql or '').split()).lower()
    parts = []
    if ps != cs:
        parts.append(f'restructure {ps} -> {cs}')
    if 'where' in c and 'where' not in p:
        parts.append('add a WHERE filter')
    elif 'where' in p and 'where' not in c:
        parts.append('drop the WHERE filter')
    if 'group by' in c and 'group by' not in p:
        parts.append('add GROUP BY')
    if 'count(' in c and 'count(' not in p:
        parts.append('wrap in COUNT')
    if c.split('from')[0] != p.split('from')[0]:
        parts.append('change the SELECT columns')
    if 'order by' in c and 'order by' not in p:
        parts.append('add ORDER BY/LIMIT')
    return '; '.join(parts) if parts else 'keep the same structure, adjust the referenced entity'


def skeletonize(sql):
    """abstract a SQL to a STRUCTURE-ONLY skeleton: table/column/value names -> placeholders, operators
    and clause layout kept. Severs the lexical channel, keeps the structure channel (user mechanism A)."""
    try:
        import sqlglot
        from sqlglot import exp
        a = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
    except Exception:
        return sql
    for t in a.find_all(exp.Table):
        t.set('this', exp.to_identifier('T')); t.set('db', None); t.set('catalog', None)
        if t.alias: t.set('alias', None)
    for c in a.find_all(exp.Column):
        c.set('this', exp.to_identifier('col')); c.set('table', None)
    for lit in a.find_all(exp.Literal):
        lit.set('this', 'val'); lit.set('is_string', True)
    try:
        return a.sql(dialect='sqlite')
    except Exception:
        return sql


def render_demos(examples, with_reasoning=False, derive=False, skeleton=False, single_turn=False, show_prev_q=False):
    """with_reasoning (C): also show the target SQL's Role-State blueprint derived from the gold
    cur-SQL (the paper's trajectory carries reasoning traces R, not just SQL pairs)."""
    if not examples:
        return ''
    from mtsql.state.rolestate import ROLES
    if single_turn:            # e065: FIRST turn has no previous turn -> show single-turn Q->SQL demos
        lines = ['Similar gold examples (question -> correct SQL):']
        for i, e in enumerate(examples, 1):
            if e.get('_prog'):                         # e260:首轮示例附以 gold 为目标反推的六行程式(推理示范)
                p = e['_prog']
                lines.append(f'Example {i}:\n  Question: {e["cur_q"]}\n  INTENT: {p["intent"]}\n  OPERATION: {p["operation"]}\n'
                             f'  COREF: {p["coref"]}\n  LINK: {p["link"]}\n  PROJECTION: {p["projection"]}\n  Correct SQL: {e["cur_sql"]}')
            else:
                lines.append(f'Example {i}:\n  Question: {e["cur_q"]}\n  Correct SQL: {e["cur_sql"]}')
        return '\n'.join(lines) + '\n'
    lines = ['Similar gold transition examples (how the SQL changes for this kind of follow-up):']
    for i, e in enumerate(examples, 1):
        if skeleton:
            blk = [f'Reference structure {i} (from a similar question; placeholders for tables/columns):',
                   f'  {skeletonize(e["cur_sql"])}']
            lines.append('\n'.join(blk)); continue
        blk = [f'Example {i}:']
        if show_prev_q:                    # e066: the transition is semantically incomplete without the
            blk.append(f'  Previous question: {e["prev_q"]}')   # question that produced the previous SQL
        blk += [f'  Previous SQL: {e["prev_sql"]}', f'  Follow-up question: {e["cur_q"]}']
        if derive:                                     # e060: explicit derivation trace prev-SQL -> cur-SQL
            blk.append(f'  Derivation: {describe_transition(e["prev_sql"], e["cur_sql"])}')
        if with_reasoning and e.get('rs'):
            active = ', '.join(r for r, on in zip(ROLES, e['rs']) if on) or '(none)'
            blk.append(f'  Target Role-State: {active}')
        if e.get('_prog'):                             # e246:从正确 SQL 反推的六行程式(推理示范)
            p = e['_prog']
            blk += [f'  INTENT: {p["intent"]}', f'  OPERATION: {p["operation"]}', f'  COREF: {p["coref"]}',
                    f'  LINK: {p["link"]}', f'  PROJECTION: {p["projection"]}']
        blk.append(f'  Correct SQL: {e["cur_sql"]}')
        if e.get('_lesson'):                           # e224 B1:该 train 轮上系统曾犯的错与教训
            blk.append(f'  A system once got this follow-up wrong: {e["_lesson"]["mistake"]}')
            blk.append(f'  Lesson: {e["_lesson"]["lesson"]}')
        lines.append('\n'.join(blk))
    return '\n'.join(lines) + '\n'
