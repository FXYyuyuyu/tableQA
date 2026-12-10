"""Projection edits supported by question spans and the role of each column in SQL."""
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import time

import requests
from sqlglot import exp

HERE = Path(__file__).resolve().parent
EXPS = HERE.parent


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prior = load_module('projection_predictor', EXPS/'e433_projection_generation/run.py')
di = prior.di
SYSTEM = """Review the output of a SQLite query for the current conversational question. Keep the row selection fixed. Identify only changes that the user explicitly requested. A column used to describe a condition, a threshold or an ordering is not necessarily requested as an output. Only mark an existing output as filter_only or order_only if it is used solely in that role and should not be displayed. Mark a missing column return only if the latest question explicitly asks to see it. Preserve a requested output even when it is also filtered. Do not guess the identity or display column for a generic entity. A previous answer is context, not by itself evidence that an attribute should be displayed. For clarification turns separated by |, respect the final clarification. Return a JSON array of changes, each with keys field (exact field from available_fields), role (return, filter_only, order_only) and quote (a verbatim substring of current_question naming that attribute). Use [] if there is no supported change."""
FILLER = set('the a an of this those their all is which what that by for and from to in'.split())


def keywords(text):
    text = re.sub(r'(?<=[A-Z])(?=[A-Z][a-z])', ' ', text)
    return set(di.words(text)) - FILLER


def model_request(folder, port, instruction, content, seed):
    payload = dict(model='Qwen3-8B', temperature=0, seed=seed, max_tokens=256,
                   chat_template_kwargs=dict(enable_thinking=False),
                   messages=[dict(role='system',content=instruction),
                             dict(role='user',content=json.dumps(content,ensure_ascii=False))])
    signature = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    path = folder / (signature+'.json')
    if not path.exists():
        for attempt in range(3):
            try:
                res = requests.post(f'http://127.0.0.1:{port}/v1/chat/completions',json=payload,timeout=120)
                res.raise_for_status()
                break
            except requests.RequestException:
                if attempt==2:
                    raise
                time.sleep(1)
        packet = res.json()
        assert packet['model']=='Qwen3-8B',packet['model']
        choice = packet['choices'][0]
        raw = choice['message']['content'] or ''
        try:
            answer = json.loads(raw) if choice['finish_reason']=='stop' else None
        except ValueError:
            answer = None
        result = dict(request=payload, raw=raw, parsed=answer, usage=packet['usage'], finish=choice['finish_reason'])
        # A repeated payload may occur across dialogues.
        import tempfile
        with tempfile.NamedTemporaryFile('w', dir=folder, delete=False) as out:
            json.dump(result,out,ensure_ascii=False)
        Path(out.name).replace(path)
    result = di.read(path)
    assert result['request']==payload
    return signature,result['parsed']


def resolve(column, fields):
    if not isinstance(column, exp.Column) or column.is_star:
        return None
    matches = [name for name,(alias,col) in fields.items() if col.casefold()==column.name.casefold()
               and (not column.table or column.table.casefold()==alias.casefold())]
    return matches[0] if len(matches)==1 else None


def prepare(case):
    q = di.simple(case['sql'])
    fields = case['fields']
    old = [resolve(c,fields) for c in q.expressions]
    if not all(old) or len(set(old))!=len(old):
        return None
    roles = {}
    for clause,role in [('where','filter_only'),('order','order_only')]:
        node = q.args.get(clause)
        if node:
            for col in node.find_all(exp.Column):
                if col.find_ancestor(exp.Select) is q:
                    name = resolve(col,fields)
                    if name:
                        roles.setdefault(name,set()).add(role)
    current = case['qs'][-1].split('|')[-1].strip()
    possibles = {f for f,(_,col) in fields.items() if keywords(col)&keywords(current)}
    if not any(f not in old or roles.get(f) for f in possibles):
        return None
    return q, old, roles, current


def amend(case, context, answer):
    q,old,roles,current = context
    if not isinstance(answer,list):
        return case['sql'],'invalid'
    if not answer:
        return case['sql'],'abstained'
    removed,added,seen = set(),[],set()
    for item in answer:
        if not isinstance(item,dict) or not all(isinstance(item.get(k),str) for k in ('field','role','quote')):
            return case['sql'],'invalid'
        field,role,quote = (item[k].strip() for k in ('field','role','quote'))
        if field not in case['fields'] or field in seen or not quote or quote.casefold() not in current.casefold():
            return case['sql'],'unsupported'
        seen.add(field)
        if not keywords(quote)&keywords(case['fields'][field][1]):
            return case['sql'],'unsupported'
        if role=='return' and field not in old:
            added.append((current.casefold().index(quote.casefold()),field))
        elif role in roles.get(field,()) and field in old:
            removed.add(field)
        else:
            return case['sql'],'unsupported'
    picks = [f for f in old if f not in removed] + [f for _,f in sorted(added,key=lambda x:x[0])]
    if not picks:
        return case['sql'],'unsupported'
    return prior.propose(case['sql'],q,case['fields'],tuple(picks)),'edited'


def display(sql):
    q = di.parse(sql)
    if isinstance(q, exp.Select):
        return [p.sql(dialect='sqlite') for p in q.expressions]
    return []


def dialogue(task):
    ds,did,records,panel = task
    port = 8017+int(hashlib.sha256(f'{ds}|{did}'.encode()).hexdigest(),16)%2
    previous = []
    result = []
    for row in records:
        tid = row['tid']
        assert tid==len(result)
        sql = row['sql']
        case = panel.get((did,tid))
        context = prepare(case) if case else None
        output = {}
        for arm in ('masked','history'):
            prediction,reason,signature = sql,'ineligible',None
            if context:
                _,old,_,_ = context
                body = dict(prior_questions=case['qs'][:-1],current_question=case['qs'][-1],
                            row_selection=case['skeleton'],current_outputs=old,available_fields=list(case['fields']))
                if arm=='history' and previous:
                    body['previous_submitted_outputs']=previous
                signature,answer = model_request(HERE/'answers',port,SYSTEM,body,434)
                prediction,reason = amend(case,context,answer)
            output[arm] = dict(sql=prediction,reason=reason,request=signature)
        previous = display(output['history']['sql'])
        result.append(dict(did=did,tid=tid,db=row['db'],arms=output))
    return result


def main():
    from collections import defaultdict
    from concurrent.futures import ThreadPoolExecutor
    (HERE/'answers').mkdir(exist_ok=True)
    for ds in ('sparc','cosql'):
        panel = {(c['did'],c['tid']):c for c in di.read(EXPS/'e433_projection_generation'/f'panel_train_{ds}.json')}
        groups = defaultdict(list)
        for row in di.read(EXPS/'e422_observed_exclusion'/f'paired_train_{ds}.json'):
            groups[row['did']].append(row)
        with ThreadPoolExecutor(26) as pool:
            output = list(pool.map(dialogue,[(ds,d,rs,panel) for d,rs in groups.items()]))
        di.write(HERE/f'pred_train_{ds}.json',[r for g in output for r in g])
        print(ds,len(groups),flush=True)


if __name__=='__main__':
    main()
