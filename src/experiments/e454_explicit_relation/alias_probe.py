"""Same-reply diagnostic for unquoted placeholder spelling in a SQL relation position."""
from contextlib import closing
from pathlib import Path
import json
import os
import re
import sqlite3
import sys

from sqlglot import Dialect
HERE = Path(__file__).resolve().parent
EXPS = HERE.parent
sys.path.insert(0,str(EXPS/'e450_relation_compiler'))
from compiler import compile_answer
sys.path.insert(0,str(EXPS/'e434_field_roles'))
from score_experiments import trial
from mtsql.gen.parser import structured_postprocess
from mtsql.schema.value_index import build_value_map, snap_literals

os.environ.update(MTSQL_PARSER_POLICY='fk',MTSQL_VALUE_SNAP_POLICY='scoped')
trial.SETDIRS.extend(EXPS/e/'suite_extra' for e in ('e436_display_history','e437_sort_contract','e438_rowset_generation'))


def normalize_outer(line, physical_tables):
    tokens=Dialect.get_or_raise('sqlite').tokenize(line)
    words=[line[t.start:t.end+1].upper() for t in tokens]
    edits=[]
    for i,word in enumerate(words):
        if word not in ('INNER','INNER_QUERY') or word.lower() in physical_tables:
            continue
        if i>=2 and i+1<len(words) and words[i-1]=='(' and words[i+1]==')':
            op=words[i-2]
            if op=='IN':
                edits.append((tokens[i].start,tokens[i].end+1,'SELECT * FROM __scope'))
            elif op in ('FROM','JOIN'):
                edits.append((tokens[i-1].start,tokens[i+1].end+1,'__scope'))
        elif i>0 and words[i-1] in ('FROM','JOIN') and words[i+1:i+2]!=['JOIN']:
            edits.append((tokens[i].start,tokens[i].end+1,'__scope'))
    if len(edits)!=1:
        return
    i,j,new=edits[0]
    return line[:i]+new+line[j:]


def main():
    report={}
    for ds in ('sparc','cosql'):
        pairs={(r['did'],r['tid']):r for r in trial.di.read(HERE/f'paired_{ds}.json')}
        events=[]
        for filename in sorted((HERE/'dialogs').glob(f'mirror-{ds}-*.json')):
            for row in trial.di.read(filename):
                a=row['arms']['compiled']
                if a['reason'] not in ('parse','reference','not_select','unbound'):
                    continue
                reply=trial.di.read(HERE/'requests'/(a['request']+'.json'))['response'].split('</think>')[-1]
                fields=re.findall(r'^\s*OUTER:\s*(.+?)\s*$',reply,re.M|re.I)
                if len(fields)!=1:
                    continue
                db=row['db']
                path=HERE.parents[2]/'data'/ds/'database'/db/(db+'.sqlite')
                with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as con:
                    tables={s.lower() for s, in con.execute("SELECT name FROM sqlite_master WHERE type IN ('table','view')")}
                spelling=normalize_outer(fields[0],tables)
                if not spelling:
                    continue
                lines=reply.splitlines()
                lines=['OUTER: '+spelling if re.match(r'^\s*OUTER:',s,re.I) else s for s in lines]
                query,reason=compile_answer('\n'.join(lines),path)
                r=pairs[row['did'],row['tid']]
                sql=snap_literals(structured_postprocess('SQL: '+query,str(path)),build_value_map(str(path))) if query else None
                def ts(s):
                    return trial.labels(('train',ds,db,s,r['gold']))[1]['ts']
                events.append(dict(did=row['did'],tid=row['tid'],db=db,q=row['q'],reason=reason,sql=sql,
                                   original=a['sql'],after_ts=ts(sql) if sql else None,before_ts=ts(a['sql'])))
        report[ds]=events
    trial.di.write(HERE/'alias_probe.json',report)

if __name__=='__main__':
    main()
