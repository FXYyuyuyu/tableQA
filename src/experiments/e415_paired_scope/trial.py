from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import itertools
from pathlib import Path
import sys

import requests

OUT = Path(__file__).resolve().parent
EXPS = OUT.parent
sys.path.insert(0, str(EXPS / 'e411_scope_recovery'))
from recover import extract
from run_generate import ROOT, SETS, read, schema, transcript, write

PLAIN = 'Answer the last user question with exactly one SQLite query. Return only the SQL.'
SCOPE = ('Read the previous predicted SQL as a hypothesis about the earlier row set. Decide which entity, '
         'joins and restrictions the current question inherits, replaces or resets. If it refers to that '
         'set, carry forward the necessary restrictions and recompute the requested attributes or aggregate '
         'at the requested level. Check for errors in the previous prediction. ' + PLAIN)


def normalized(text):
    return ' '.join(text.casefold().split()).rstrip('?.! ')


def layout(meta):
    tables = meta['table_names_original']
    fields = [f'{tables[i]}.{name}' for i, name in meta['column_names_original']]
    return ', '.join(f'{fields[a]} = {fields[b]}' for a, b in meta['foreign_keys'])


def panel(ds, dialogs):
    source = read(EXPS / 'e407_local_editor/direction_audit.json')[ds]['train_pairs']['cases']
    pairs = [dict(db=r['db'], question=r['question'], ends=r['turns'], kind='different') for r in source]
    index = defaultdict(list)
    for i, d in enumerate(dialogs):
        for j, t in enumerate(d['interaction'][1:], 1):
            q = normalized(t['utterance'])
            if q and 'left the chat' not in q:
                index[d['database_id'], q].append((i, j))
    controls = []
    for (db, q), group in index.items():
        for (a, i), (b, j) in itertools.combinations(group, 2):
            ta, tb = dialogs[a]['interaction'], dialogs[b]['interaction']
            if a == b or normalized(ta[i-1]['utterance']) == normalized(tb[j-1]['utterance']):
                continue
            # Exact SQL identity preserves case-sensitive literals and quoted identifiers.
            if ta[i]['query'].strip() == tb[j]['query'].strip():
                controls.append(dict(db=db, question=q, ends=[[a, i], [b, j]], kind='same'))
    ordered = sorted(controls, key=lambda c: hashlib.sha256(repr(c).encode()).digest())
    seen = set()
    for case in ordered:
        key = case['db'], case['question']
        if key not in seen and len(seen) < len(source):
            seen.add(key)
            pairs.append(case)
    return pairs


def generate(task):
    name, prompt, user = task
    path = OUT / 'answers' / (name + '.json')
    if path.exists():
        existing = read(path)
        assert [prompt, user] == existing['input']
        return
    port = 8017 + int(hashlib.sha256(name.encode()).hexdigest(), 16) % 2
    payload = dict(model='Qwen3-8B', temperature=0, seed=415, max_tokens=512,
                   chat_template_kwargs=dict(enable_thinking=False),
                   messages=[dict(role='system', content=prompt), dict(role='user', content=user)])
    for attempt in range(3):
        try:
            response = requests.post(f'http://127.0.0.1:{port}/v1/chat/completions', json=payload, timeout=150)
            response.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 2:
                raise
    packet = response.json()
    choice = packet['choices'][0]
    answer = choice['message']['content'] or ''
    sql = extract(answer) if choice['finish_reason'] == 'stop' else ''
    write(path, dict(sql=sql, response=answer, finish=choice['finish_reason'], usage=packet['usage'], input=[prompt,user]))


def key(ds, db, question):
    return ds + '-masked-' + hashlib.sha256((db + '|' + question).encode()).hexdigest()[:20]


def main():
    (OUT / 'answers').mkdir(exist_ok=True)
    first, contexts = {}, []
    for ds in SETS:
        dialogs = read(ROOT / 'data' / ds / 'train.json')
        fks = {s['db_id']: layout(s) for s in read(ROOT / 'data' / ds / 'tables.json')}
        pairs = panel(ds, dialogs)
        write(OUT / f'pairs_{ds}.json', pairs)
        ends = sorted({tuple(e) for p in pairs for e in p['ends']})
        print(ds, Counter(p['kind'] for p in pairs), len(ends), flush=True)
        for i, j in ends:
            d = dialogs[i]
            db = d['database_id']
            header = 'SQLite schema:\n' + schema(ds, db)[0] + '\nForeign keys: ' + fks[db] + '\n'
            qs = [t['utterance'] for t in d['interaction'][:j+1]]
            name = f'{ds}-{i}-{j}'
            first[name+'-prev'] = (PLAIN, header + transcript(qs[:-1]))
            first[key(ds, db, normalized(qs[-1]))] = (PLAIN, header + 'User: ' + normalized(qs[-1]))
            contexts.append((name, header, qs))
    with ThreadPoolExecutor(28) as pool:
        list(pool.map(generate, [(n, *p) for n,p in first.items()]))
        second = []
        for name, header, qs in contexts:
            previous = read(OUT / 'answers' / (name+'-prev.json'))['sql']
            user = header + transcript(qs) + '\nPredicted SQL for preceding question:\n' + (previous or '(unavailable)')
            second.extend([(name+'-direct', PLAIN, user), (name+'-scope', SCOPE, user)])
        list(pool.map(generate, second))
    print('generation complete', len(first), len(second), flush=True)


if __name__ == '__main__':
    main()
