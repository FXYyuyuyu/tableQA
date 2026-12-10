#!/usr/bin/env python3
"""Audit shared parser literal corruption and whether existing repair already covers it.

No gold values, correctness labels or development data enter detection. Read only.
"""
import json
import os
import re
import sqlite3
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
os.chdir(ROOT)
sys.path.insert(0,str(ROOT/'src'))
from mtsql.gen.parser import extract_sql_block
import sqlglot
from sqlglot import exp

QUOTED=re.compile(r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"")
RUNS=dict(sparc='e216_e055fp_firstA e318t_plan1 e147_edit e170_shapefirst_vhfollow e147_e005 e318t_a7ng e147_chainrw_v2'.split(),
          cosql='e326t_e055fp_lesson e326t_plan1 e326t_edit e326t_e170fix e326t_e005 e326t_a7ng e326t_chainrw'.split())


def shield_extract(response):
    tail=re.sub(r'(?is)^.*</think>','',response or '')
    fenced=re.findall(r'(?is)```(?:sql)?\s*((?:SELECT|WITH)\b.*?)```',tail)
    if fenced:tail=fenced[-1]
    else:
        starts=list(re.finditer(r'(?im)(?:^\s*|\bSQL\s*:\s*)(?=(?:SELECT|WITH)\b)',tail))
        if not starts:return ''
        tail=tail[starts[-1].end():]
    saved=[]
    def sub(match):
        saved.append(match.group());return f'__E343_LITERAL_{len(saved)-1}__'
    masked=QUOTED.sub(sub,tail)
    sql=extract_sql_block(masked)
    for i,s in enumerate(saved):sql=sql.replace(f'__E343_LITERAL_{i}__',s)
    return sql


def normalized_literal(token):
    return ' '.join(token.replace('==','=').replace('<>','!=').split()).replace('INNER JOIN','JOIN').replace('inner join','join').replace('LEFT JOIN','JOIN').replace('left join','join')


@lru_cache(None)
def metadata(db):
    with sqlite3.connect(f'file:{ROOT}/data/sparc/database/{db}/{db}.sqlite?mode=ro',uri=True) as con:
        return {t[0].lower():{c[1].lower() for c in con.execute('PRAGMA table_info("'+t[0].replace('"','""')+'")')}
                for t in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def domain_match(db,sql,token):
    """Only bind simple column=value string comparisons, no question/gold guessing."""
    try:
        tree=sqlglot.parse_one(sql,read='sqlite')
        # Scalar values only; no wide fetches.
        con=sqlite3.connect(f'file:{ROOT}/data/sparc/database/{db}/{db}.sqlite?mode=ro',uri=True)
        import time
        start=time.monotonic()
        con.set_progress_handler(lambda:int(time.monotonic()-start>2),10000)
        try:
            value=token[1:-1].replace(token[0]*2,token[0])
            for sel in tree.find_all(exp.Select):
                aliases={t.alias_or_name.lower():t.name.lower() for t in sel.find_all(exp.Table)}
                for eq in sel.find_all(exp.EQ):
                    c,v=eq.left,eq.right
                    if not isinstance(c,exp.Column) or not isinstance(v,exp.Literal) or not v.is_string or v.this!=value:continue
                    tabs=([aliases.get(c.table.lower())] if c.table else [t for t in set(aliases.values()) if c.name.lower() in metadata(db).get(t,set())])
                    if len(tabs)!=1 or not tabs[0] or c.name.lower() not in metadata(db).get(tabs[0],set()):continue
                    table=tabs[0].replace('"','""');column=c.name.replace('"','""')
                    raw=con.execute(f'SELECT 1 FROM "{table}" WHERE "{column}"=? LIMIT 1',(value,)).fetchone() is not None
                    norm=normalized_literal(token)[1:-1].replace(token[0]*2,token[0])
                    changed=con.execute(f'SELECT 1 FROM "{table}" WHERE "{column}"=? LIMIT 1',(norm,)).fetchone() is not None
                    if raw and not changed:return dict(table=tabs[0],column=c.name,raw_exists=True,normalized_exists=False)
        finally:con.close()
    except (sqlglot.errors.SqlglotError,sqlite3.Error):return None
    return None


def main():
    reports={};cases=[]
    for ds,runs in RUNS.items():
        counts=Counter();cache=json.loads((ROOT/f'src/experiments/e273_select_train/cache_train_{"e335ng_st" if ds=="sparc" else "e335ng_ct"}.json').read_text())
        prepared={(str(t['did']),int(t['tid'])):t for t in cache}
        for slot,run in enumerate(runs):
            for row in map(json.loads,(ROOT/f'src/runs/{run}/traces.jsonl').read_text().splitlines()):
                counts['responses']+=1
                sql=shield_extract(row['response'])
                if not sql:continue
                counts['extracted_final_sql']+=1
                tokens=QUOTED.findall(sql)
                damaged=[t for t in tokens if normalized_literal(t)!=t]
                if not damaged:continue
                counts['responses_with_potential_literal_change']+=1
                base=prepared[(str(row['dialog_id']),int(row['turn_id']))]['cands'][slot]
                for token in damaged:
                    counts['literal_changes']+=1
                    norm=normalized_literal(token)
                    proof=domain_match(row['db_id'],sql,token)
                    covered=token in QUOTED.findall(base['sql'])
                    actionable=bool(proof) and not covered and norm in QUOTED.findall(base['sql'])
                    counts['domain_proven']+=bool(proof)
                    counts['already_repaired']+=bool(proof) and covered
                    counts['remaining_actionable']+=actionable
                    cases.append(dict(dataset=ds,slot=slot,did=row['dialog_id'],tid=row['turn_id'],db=row['db_id'],q=row['question'],
                                      raw_literal=token,normalized_literal=norm,domain_proof=proof,already_repaired=covered,
                                      actionable=actionable,raw_sql=sql,prepared_sql=base['sql']))
        for key in ('responses_with_potential_literal_change','literal_changes','domain_proven','already_repaired','remaining_actionable'):
            counts[key]+=0
        reports[ds]=dict(counts)
        print(ds,dict(counts),flush=True)
    (HERE/'report.json').write_text(json.dumps(dict(datasets=reports,note='Detection and domain evidence only; no new metric claim or code deployment.'),ensure_ascii=False,indent=2))
    (HERE/'cases.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in cases))


if __name__=='__main__':main()
