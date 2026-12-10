"""Frozen, cross-database intervention on e392 independent train trajectories."""
import hashlib
import json
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import requests
import sqlglot
from sqlglot import exp
from sklearn.feature_extraction.text import TfidfVectorizer

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(OUT.parent / 'e398_followup_ties'))
from review import dialogues, load

DATASETS = ('sparc', 'cosql')
SYSTEM = ('Predict the SQL structure a database user is asking for. Only describe the outer SELECT. '
          'Return exactly six binary digits, in order: COUNT in an output expression, '
          'SUM/AVG/MIN/MAX in an output expression, GROUP BY, HAVING, ORDER BY, LIMIT. '
          '1 means present, 0 absent. Ignore nested queries. Output only the six digits.')


def fold(db):
    return int.from_bytes(hashlib.sha256(db.encode()).digest()[:8], 'big') % 5


@lru_cache(None)
def structure(sql):
    try:
        query = sqlglot.parse_one(sql, read='sqlite')
    except sqlglot.errors.SqlglotError:
        return None
    if not isinstance(query, exp.Select):
        return None
    nodes = [n for item in query.expressions for n in item.walk(
        prune=lambda n: isinstance(n, (exp.Subquery, exp.Select)))]
    flags = [any(isinstance(n, exp.Count) for n in nodes),
             any(isinstance(n, (exp.Sum, exp.Avg, exp.Min, exp.Max)) for n in nodes)]
    flags.extend(query.args.get(key) is not None for key in ('group', 'having', 'order', 'limit'))
    return ''.join(str(int(x)) for x in flags)


def challenger(row):
    base = row['k']
    sigs = row['sig']
    if sigs[base] is None:
        return None
    groups = defaultdict(list)
    for idx, sig in enumerate(sigs):
        if sig is not None:
            groups[sig].append(idx)
    leader = groups.pop(sigs[base])
    ranked = sorted(groups.values(), key=lambda group: -len(group))
    if not ranked or len(ranked[0]) < 2 or len(leader) - len(ranked[0]) not in (0, 1):
        return None
    if len(ranked) > 1 and len(ranked[0]) == len(ranked[1]):
        return None
    other = ranked[0][0]
    profile = [structure(row['sql'][i]) for i in (base, other)]
    if None not in profile and profile[0] != profile[1]:
        return other, profile


def norm(s):
    return ' '.join(re.findall(r'\w+', s.lower()))


def source_examples():
    bank = []
    for ds in DATASETS:
        for d in json.loads((ROOT/'data'/ds/'train.json').read_text()):
            for prev, t in zip(d['interaction'], d['interaction'][1:]):
                bits = structure(t['query'])
                if bits and norm(t['utterance']):
                    bank.append(dict(db=d['database_id'], prev=prev['utterance'], q=t['utterance'], bits=bits))
    return bank


def messages(demos, item, use_history):
    def utterances(r):
        return (('Previous user question: ' + r['prev'] + '\n') if use_history else '') + 'Current user question: ' + r['q']
    chat = [dict(role='system', content=SYSTEM)]
    for ex in demos:
        chat.extend([dict(role='user', content=utterances(ex)), dict(role='assistant', content=ex['bits'])])
    chat.append(dict(role='user', content=utterances(item)))
    return chat


def generate(job):
    name, arm, port, chat = job
    body = dict(model='Qwen3-8B', messages=chat, temperature=0, max_tokens=20, seed=404,
                chat_template_kwargs=dict(enable_thinking=False))
    digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    dest = OUT/'answers'/f'{name}-{arm}.json'
    if dest.exists():
        answer = json.loads(dest.read_text())
        assert answer['prompt_hash'] == digest
        return
    for attempt in range(3):
        try:
            res = requests.post(f'http://127.0.0.1:{port}/v1/chat/completions', json=body, timeout=90)
            res.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 2:
                raise
    result = res.json()
    choice = result['choices'][0]
    raw = choice['message']['content'].strip()
    bits = raw if re.fullmatch('[01]{6}', raw) and choice['finish_reason'] == 'stop' else None
    temp = dest.with_suffix('.tmp')
    temp.write_text(json.dumps(dict(arm=arm, prompt_hash=digest, text=raw, bits=bits, usage=result['usage'])))
    temp.replace(dest)


def main():
    (OUT/'answers').mkdir(exist_ok=True)
    cache, em = load()
    cases = []
    for ds in DATASETS:
        for rows in dialogues(ds, cache, em):
            for prev, row in zip(rows, rows[1:]):
                result = challenger(row)
                if result:
                    k, profile = result
                    cases.append(dict(ds=ds, did=row['did'], tid=row['j'], db=row['db'], q=row['q'],
                                      prev=prev['q'], base=row['k'], alt=k, profile=profile))
    bank = source_examples()
    jobs = []
    for f in range(5):
        examples = [r for r in bank if fold(r['db']) != f]
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        matrix = vec.fit_transform([r['q'] for r in examples])
        for item in (r for r in cases if fold(r['db']) == f):
            scores = (matrix @ vec.transform([item['q']]).T).toarray().ravel()
            demos, seen = [], {norm(item['q'])}
            for i in np.argsort(-scores, kind='stable'):
                ex = examples[i]
                key = norm(ex['q'])
                if key in seen:
                    continue
                demos.append(ex)
                seen.add(key)
                if len(demos) == 6:
                    break
            assert len(demos) == 6 and all(fold(x['db']) != f for x in demos)
            item['demos'] = demos
            name = f"{item['ds']}-{item['did']}-{item['tid']}"
            for arm in ('context', 'question'):
                jobs.append((name, arm, 8017 + (len(jobs)//2 + int(arm == 'context')) % 2,
                             messages(demos, item, arm == 'context')))
    (OUT/'panel.json').write_text(json.dumps(cases, ensure_ascii=False))
    print('cases', {ds: sum(x['ds'] == ds for x in cases) for ds in DATASETS}, flush=True)
    with ThreadPoolExecutor(12) as workers:
        for _ in workers.map(generate, jobs):
            pass
    print('complete', len(jobs), flush=True)


if __name__ == '__main__':
    main()
