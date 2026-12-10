"""Construct a bounded history from utterance spans and scope-resolved predicted SQL."""
from collections import defaultdict
from contextlib import closing
from functools import lru_cache
import json
from pathlib import Path
import re
import sqlite3

from sqlglot import exp, parse, errors
from sqlglot.optimizer.scope import traverse_scope

CUES = {
    'reference': r'\b(?:them|those|these|their|they|its|his|her|it|same|again|previous|the list|the results?|of the above|which ones?)\b',
    'revision': r'\b(?:instead|what about|how about|rather than|also|only|sort|sorted|order by)\b',
    'exclusion': r"\b(?:no|not|never|except|without|excluding|exclude|other than|neither|none)\b|n['’]t\b",
    'aggregation': r'\b(?:each|per|grouped|ranked|highest|lowest|most|least|above average|below average|more than|fewer than|at least|how many)\b',
}
CUES = {k: re.compile(v,re.I) for k,v in CUES.items()}
GUIDE = ("Resolve the follow-up against the user's wording. Identify what is being counted or displayed, "
         "and whether it refers to the prior rows, a prior attribute, or a new population. Decide whether "
         "a restriction remains, is replaced, or is negated, and at what level (entity, projected value, "
         "or group). A prior SQL structure records a prediction only. Use a historical binding only if "
         "the current wording calls for it. You may disregard all records. Keep the original output format.")
OPS = (exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.Like)
SET_TYPES = (exp.Union, exp.Intersect, exp.Except)


def cues(question):
    return {kind: m.group() for kind,pattern in CUES.items() if (m:=pattern.search(question))}


def words(s):
    return tuple(re.findall(r'[a-z0-9]+',s.lower()))


def span(question, phrase):
    match = re.search(r'(?<!\w)'+re.escape(phrase)+r'(?!\w)',question,re.I) if phrase else None
    return match.group() if match else None


class Schema:
    def __init__(self, meta, database):
        self.database = Path(database)
        self.columns = defaultdict(dict)
        aliases = defaultdict(set)
        for (table,name),(_,human) in zip(meta['column_names_original'],meta['column_names']):
            if table < 0:
                continue
            tbl = meta['table_names_original'][table]
            key = tbl+'.'+name
            self.columns[tbl.lower()][name.lower()] = key
            for phrase in (name,human):
                if tokens:=words(phrase):
                    aliases[' '.join(tokens)].add(key)
        self.aliases = {p:next(iter(cols)) for p,cols in aliases.items() if len(cols)==1}
        self.original = [(meta['table_names_original'][i],n) for i,n in meta['column_names_original'] if i>=0]

    @lru_cache(maxsize=8192)
    def field_quotes(self, question):
        return {k:s for p,k in self.aliases.items() if (s:=span(question,p))}

    @lru_cache(maxsize=8192)
    def unique_value(self, value):
        # Decline repeated scans on large databases and strings with non-ASCII case folding.
        if not value.isascii() or not re.search(r'[a-z]',value,re.I) or len(value)<3 or self.database.stat().st_size>3_000_000:
            return None
        def ident(s):
            return '"'+s.replace('"','""')+'"'
        found = None
        try:
            with closing(sqlite3.connect(self.database.resolve().as_uri()+'?mode=ro',uri=True)) as con:
                for table,col in self.original:
                    statement=f'SELECT 1 FROM {ident(table)} WHERE {ident(col)} COLLATE NOCASE = ? LIMIT 1'
                    if con.execute(statement,(value,)).fetchone():
                        if found is not None:
                            return None
                        found=table+'.'+col
        except sqlite3.Error:
            return None
        return found

    @lru_cache(maxsize=50000)
    def snapshot(self, sql, question):
        try:
            roots=parse(sql,read='sqlite') if sql else []
            if len(roots)!=1 or not isinstance(roots[0],(exp.Select,*SET_TYPES)):
                return {},()
            root=roots[0]
            scopes=list(traverse_scope(root))
        except (errors.SqlglotError,ValueError,RecursionError):
            return {},()
        facts=set()
        field_quotes=self.field_quotes(question)
        shape={}
        for scope in scopes:
            sel=scope.expression
            if not isinstance(sel,exp.Select):
                continue
            try:
                sources={a.casefold():src for a,(_,src) in scope.selected_sources.items()}
            except errors.OptimizeError:
                continue
            def bind(col):
                if not isinstance(col,exp.Column) or col.is_star:
                    return None
                hits=[]
                for alias,source in sources.items():
                    if col.table and alias!=col.table.casefold():
                        continue
                    if not isinstance(source,exp.Table) or source.db or source.catalog:
                        return None
                    cols=self.columns.get(source.name.lower())
                    if cols is None:
                        return None
                    if col.name.lower() in cols:
                        hits.append(cols[col.name.lower()])
                return hits[0] if len(hits)==1 else None
            def fields(nodes):
                return sorted({k for n in nodes for col in n.find_all(exp.Column)
                               if col.find_ancestor(exp.Select) is sel and (k:=bind(col))})
            for col in sel.find_all(exp.Column):
                if col.find_ancestor(exp.Select) is sel and (k:=bind(col)) and k in field_quotes:
                    facts.add(('field',field_quotes[k],k,'unique schema name'))
            for op in sel.find_all(*OPS):
                if op.find_ancestor(exp.Select) is not sel:
                    continue
                for col,lit in ((op.this,op.expression),(op.expression,op.this)):
                    if not isinstance(lit,exp.Literal) or not (key:=bind(col)):
                        continue
                    value=str(lit.this)
                    quote=span(question,value)
                    if not quote:
                        continue
                    if key in field_quotes:
                        facts.add(('literal',quote,key,'named '+field_quotes[key]))
                    elif lit.is_string and self.unique_value(value)==key:
                        facts.add(('literal',quote,key,'unique original-database column'))
            if sel is root:
                outputs=[]
                for node in sel.expressions:
                    fn=node.this if isinstance(node,exp.Alias) else node
                    operation='all columns' if isinstance(fn,exp.Star) or fn.is_star else fn.key
                    outputs.append([operation,fields([node])])
                shape['outputs']=outputs
                shape['group_keys']=fields([sel.args['group']]) if sel.args.get('group') else []
                shape['outer_clauses']=[c for c in ('distinct','where','having','order','limit') if sel.args.get(c)]
                shape['outer_sources']=[s.name if isinstance(s,exp.Table) else 'derived rows' for s in sources.values()]
        shape['boundaries']=sorted({label for cls,label in ((exp.Select,'nested query'),(exp.Window,'window'),
                    (exp.Except,'set difference'),(exp.Union,'union'),(exp.Intersect,'intersection'),
                    (exp.Not,'negation')) if (len(list(root.find_all(cls)))>1 if cls is exp.Select else root.find(cls) is not None)})
        return shape,tuple(sorted(facts))


def make_delta(schema, question, own, peers, turn):
    shape,own_facts=schema.snapshot(own,question)
    known={(typ,quote.lower(),field) for typ,quote,field,_ in own_facts}
    candidates=defaultdict(dict)
    for slot,sql in peers:
        for typ,quote,field,proof in schema.snapshot(sql,question)[1]:
            candidates[typ,quote.lower()].setdefault(field,(typ,quote,field,proof,slot))
    # A conflicting binding from any verified source (own included) withholds that quote.
    for typ,quote,field,proof in own_facts:
        candidates[typ,quote.lower()].setdefault(field,(typ,quote,field,proof,'P3'))
    extra=[]
    for choices in candidates.values():
        if len(choices)==1:
            item=next(iter(choices.values()))
            if (item[0],item[1].lower(),item[2]) not in known:
                extra.append(item)
    local=dict(turn=turn,user_spans=cues(question),own_sql_shape=shape,own_bindings=own_facts)
    return dict(local=local,peer=sorted(extra))


def render(history, current, mode):
    if not history or not cues(current) or mode=='plain':
        return ''
    note=GUIDE
    if mode!='masked':
        records=[]
        for d in history[-2:]:
            item=dict(d['local'])
            if mode=='shared' and d['peer']:
                item['extra_bindings_with_source']=d['peer']
            records.append(item)
        note+='\nRecords, oldest first. Bindings give kind, exact past words, field, check, and optionally source chain.\n'+json.dumps(records,ensure_ascii=False,separators=(',',':'))
    return note+'\n\n'
