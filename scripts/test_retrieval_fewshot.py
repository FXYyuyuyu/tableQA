#!/usr/bin/env python3
"""[NEW] Retrieval-augmented few-shot: teach SParC's arbitrary CONVENTIONS by example.

CoT fixes genuine schema-linking but CANNOT fix arbitrary gold conventions (SELECT * vs specific,
country-by-name vs -code, return FK-id vs resolved-name) -- they have no semantic basis, only
annotation habit. Those must be LEARNED from data. Here we retrieve, per turn, the most lexically
similar TRAIN questions + their gold SQL (cross-db: train/dev dbs are disjoint, so this transfers the
question-phrasing -> projection/representation CONVENTION, not schema) and few-shot the model with them.

Test: on baseline error turns, does convention-demonstrating retrieval fix the convention cases the
CoT couldn't? Split fixed-rate by convention vs genuine.

Usage: DEEPSEEK_API_KEY=sk-... python scripts/test_retrieval_fewshot.py --n 60 --k 8
"""
import argparse, json, math, os, re, sys
from collections import defaultdict, Counter
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import scripts.analyze_error_types as A
from sqlglot import exp
from t2sql import schema as schema_mod, llm, genutil
from scripts.test_indep_linking import schema_str

D = 'log/sparc/deepseek-v4-pro__seed_42__eot_pf__content_3__db_4__shot_per_db_4__coe'
TOK = re.compile(r'[a-z]+')


def toks(s):
    return TOK.findall(s.lower())


class Retriever:
    """Tiny TF-IDF cosine over train questions with an inverted index."""
    def __init__(self, docs):
        self.docs = docs                                   # list of (utt, query, db)
        df = Counter()
        self.tf = []
        for utt, _, _ in docs:
            c = Counter(toks(utt)); self.tf.append(c)
            for t in c: df[t] += 1
        N = len(docs)
        self.idf = {t: math.log(N / (1 + n)) for t, n in df.items()}
        self.norm = []
        self.inv = defaultdict(list)                       # token -> [(doc_id, weight)]
        for i, c in enumerate(self.tf):
            s = 0.0
            for t, f in c.items():
                w = (1 + math.log(f)) * self.idf.get(t, 0.0)
                self.inv[t].append((i, w)); s += w * w
            self.norm.append(math.sqrt(s) or 1.0)

    def top(self, q, k, ban_db=None):
        c = Counter(toks(q)); score = defaultdict(float)
        qn = 0.0
        for t, f in c.items():
            w = (1 + math.log(f)) * self.idf.get(t, 0.0); qn += w * w
            for i, dw in self.inv.get(t, ()):
                score[i] += w * dw
        qn = math.sqrt(qn) or 1.0
        ranked = sorted(((s / (self.norm[i] * qn), i) for i, s in score.items()), reverse=True)
        out, seen = [], set()
        for _, i in ranked:
            utt, query, db = self.docs[i]
            key = (utt, query)
            if key in seen or (ban_db and db == ban_db):
                continue
            seen.add(key); out.append(self.docs[i])
            if len(out) >= k:
                break
        return out


def load_train():
    tr = json.load(open('data/sparc/train.json'))
    docs = []
    for d in tr:
        for t in d['interaction']:
            if t.get('utterance') and t.get('query'):
                docs.append((t['utterance'], ' '.join(t['query'].split()), d['database_id']))
    return docs


def error_turns():
    txt = open(D + '/dev_ts.txt', encoding='utf-8').read()
    fails = re.findall(r'EX fail\nid: (\d+)-(\d+)\n\w+ pred: (.*?)\n\w+ gold: (.*?)\n', txt)
    det = json.load(open(D + '/detailed.json'))
    out = []
    for i, j, pred, gold in fails:
        i, j = int(i), int(j)
        dlg = det.get(str(i))
        if dlg is None or j >= len(dlg['turns']):
            continue
        t = dlg['turns'][j]
        out.append({'id': f'{i}-{j}', 'db': dlg['db_id'], 'q': t['utterance'],
                    'hist': [h['utterance'] for h in t.get('history', [])],
                    'pred': pred, 'gold': gold})
    return out


def is_convention(t):
    gt, gc = A.elements(t['gold']); pt, pc = A.elements(t['pred'])
    if gt is None or pt is None:
        return False
    a = A._ast(t['gold']); s = a.find(exp.Select) if a else None
    star = bool(s) and any(isinstance(e, exp.Star) or (isinstance(e, exp.Column) and isinstance(e.this, exp.Star)) for e in s.expressions)
    return star or (pt == gt and pc != gc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=60)
    ap.add_argument('--k', type=int, default=8)
    ap.add_argument('--model', default='deepseek-v4-pro')
    ap.add_argument('--api_key', default=os.environ.get('DEEPSEEK_API_KEY', ''))
    ap.add_argument('--base_url', default='https://api.deepseek.com')
    a = ap.parse_args()
    if not a.api_key:
        sys.exit('set DEEPSEEK_API_KEY or pass --api_key')
    SCH = schema_mod.load()
    print('building retriever over train ...')
    R = Retriever(load_train())
    turns = error_turns()[:a.n]
    print(f'testing {len(turns)} error turns, k={a.k}\n')
    tot = Counter(); fix = Counter()
    for t in turns:
        ex = R.top(t['q'], a.k)
        shots = '\n'.join(f"Question: {u}\nSQL: {q}" for u, q, _ in ex)
        prompt = ("Translate the question into a SQLite SQL query. Follow the SAME conventions "
                  "(which columns to SELECT, how to identify entities) as these examples:\n\n"
                  f"{shots}\n\n{schema_str(t['db'], SCH[t['db']])}\n\n"
                  + (f"Conversation so far:\n" + '\n'.join(f'  - {h}' for h in t['hist']) + '\n' if t['hist'] else '')
                  + f"Question: {t['q']}\nSQL:")
        out = llm.sample([{'role': 'user', 'content': prompt}], a.model, a.api_key, a.base_url,
                         n=1, temperature=0.0, max_tokens=400)[0]
        m = re.findall(r'(?is)\bselect\b.+?(?:;|`|$)', out)
        sql = genutil.postprocess((m[-1] if m else out).strip().strip('`').rstrip(';'))
        ok = genutil.ex_correct(sql, t['gold'], t['db'])
        cat = 'convention' if is_convention(t) else 'genuine'
        tot[cat] += 1; fix[cat] += int(ok)
        print(f"[{t['id']}] {'FIXED' if ok else 'wrong'} [{cat}] Q: {t['q'][:50]}")
        print(f"    gold: {t['gold'][:75]}\n    ret : {sql[:75]}")
    N = len(turns); F = sum(fix.values())
    print(f"\n=== retrieval few-shot on {N} error turns: FIXED {F}/{N} ({100*F/N:.0f}%) ===")
    for c in tot:
        print(f"  {c:<12} {fix[c]}/{tot[c]} ({100*fix[c]/tot[c]:.0f}%)")
    print("  (compare CoT: genuine 43%, convention 15%)")


if __name__ == '__main__':
    main()
