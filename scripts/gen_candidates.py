#!/usr/bin/env python3
"""
[NEW] Generate a REAL K-candidate pool per turn, now HETEROGENEOUS (multi-model) with optional
schema-enrichment (generation-side) and V2 value-snapping (candidate-side).

  * --models a,b with --keys k1,k2 --base_urls u1,u2  -> sample K from EACH model (raises ORACLE,
    revives pairwise φ_trans because heterogeneous candidates actually disagree).
  * --schema_enrich : inject representative column values into the prompt (helps schema linking +
    exact-casing filters; attacks first-turn / schema-linking errors at the source).
  * --value_snap    : add a value-snapped variant of each candidate ('Jetblue'->'JetBlue').
  Each candidate is tagged with its 'source' model.

Teacher-forces GOLD history by default (isolates per-turn quality from cascade).

Usage (deepseek + qwen):
    python scripts/gen_candidates.py --k 8 --temperature 0.8 --n_dialogs 60 --resume \
      --models deepseek-v4-pro,qwen3.7-max \
      --keys  sk-DEEPSEEK,sk-QWEN \
      --base_urls https://api.deepseek.com,https://dashscope.aliyuncs.com/compatible-mode/v1
Output: <coe_log>/candidates_k<K>.json
"""
import argparse
import json
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from util.prompt import PromptMaker
from util.example import Example
from t2sql import llm, schema as schema_mod, dbcontent
from t2sql.genutil import postprocess, ex_correct       # shared with run_pipeline.py

COE_LOG = 'log/sparc/deepseek-v4-pro__seed_42__eot_pf__content_3__db_4__shot_per_db_4__coe'


def build_args(model, api_key, base_url):
    return SimpleNamespace(dataset='sparc', api_doc=False, pf='eot', content=3, dca=False,
                           db=4, shot_per_db=4, static=16, coe=True, seed=42,
                           gpt=model, api_key=api_key, base_url=base_url, log_path=COE_LOG)


def inject_enrich(messages, block):
    """Append the value-hint block to the CURRENT db's schema message (last 'Database schema:')."""
    if not block:
        return messages
    for m in reversed(messages):
        if 'Database schema:' in m.get('content', ''):
            m['content'] += '\n' + block
            break
    return messages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default='deepseek-v4-pro', help='comma-separated model ids')
    ap.add_argument('--keys', default=os.environ.get('DEEPSEEK_API_KEY', ''),
                    help='comma-separated api keys, parallel to --models')
    ap.add_argument('--base_urls', default='https://api.deepseek.com',
                    help='comma-separated base urls, parallel to --models')
    ap.add_argument('--k', type=int, default=8, help='candidates per turn PER MODEL')
    ap.add_argument('--temperature', type=float, default=0.8)
    ap.add_argument('--n_dialogs', type=int, default=60)
    ap.add_argument('--history', choices=['gold', 'pred'], default='gold')
    ap.add_argument('--schema_enrich', action='store_true', default=True)
    ap.add_argument('--no_schema_enrich', dest='schema_enrich', action='store_false')
    ap.add_argument('--value_snap', action='store_true', default=True)
    ap.add_argument('--no_value_snap', dest='value_snap', action='store_false')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--fill_missing', action='store_true',
                    help='for dialogs already in the pool, only generate the models that are MISSING '
                         'per turn (e.g. backfill qwen after it failed); keeps existing candidates')
    a = ap.parse_args()

    models = [m.strip() for m in a.models.split(',') if m.strip()]
    keys = [k.strip() for k in a.keys.split(',')]
    urls = [u.strip() for u in a.base_urls.split(',')]
    if not (len(models) == len(keys) == len(urls)):
        sys.exit(f'--models/--keys/--base_urls must be parallel; got {len(models)}/{len(keys)}/{len(urls)}')
    print(f'models: {models}  schema_enrich={a.schema_enrich}  value_snap={a.value_snap}  k/model={a.k}')

    # PromptMaker config follows the first (base) model; few-shot shots are model-agnostic text
    args = build_args(models[0], keys[0], urls[0])
    Example.configuration('sparc')
    train = Example.load_dataset('sparc', 'train')
    dev = Example.load_dataset('sparc', 'dev')
    pm = PromptMaker(args)
    shots = pm.get_static_shots(train, args)
    SCH = schema_mod.load()

    # encode config in the filename so heterogeneous/enriched runs don't collide with old pools
    tag = f'_{len(models)}m' + ('_enrich' if a.schema_enrich else '') + ('_snap' if a.value_snap else '')
    out_path = os.path.join(COE_LOG, f'candidates_k{a.k}{tag}.json')
    pool = {}
    if a.resume and os.path.exists(out_path):
        pool = json.load(open(out_path, encoding='utf-8'))
        print(f'resume: {len(pool)} dialogs done')

    for i, ex in enumerate(dev[:a.n_dialogs]):
        if str(i) in pool and not a.fill_missing:
            continue
        db = ex['database_id']
        sch = SCH.get(db, {'by_tab': {}, 'col_type': {}})
        block = dbcontent.enrich_block(db, sch) if a.schema_enrich else ''
        existing = pool.get(str(i), {}).get('turns', [])    # for --fill_missing backfill
        interaction, turns = [], []
        for j, turn in enumerate(ex['interaction']):
            interaction.append({'utterance': turn['utterance']})
            prompt = pm.get_prompt(args, db, interaction, shots)
            prompt = inject_enrich(prompt, block)

            prior = existing[j]['candidates'] if j < len(existing) else []
            cands = list(prior)                              # keep already-generated candidates
            present = {str(c['source']).split('+')[0] for c in prior}
            by_src = {}
            for model, key, url in zip(models, keys, urls):
                if model in present:                         # backfill: skip models we already have
                    by_src[model] = 'kept'
                    continue
                try:
                    resps = llm.sample(prompt, model, key, url, n=a.k,
                                       temperature=a.temperature, max_tokens=2000)
                except Exception as e:
                    print(f'  warn: {model} failed on {i}-{j}: {str(e)[:80]}')
                    resps = []
                ok = 0
                for r in resps:
                    sql = postprocess(r)
                    corr = ex_correct(sql, turn['query'], db)
                    cands.append({'sql': sql, 'source': model, 'correct': corr})
                    ok += corr
                    if a.value_snap:
                        ssql = dbcontent.snap_literals(sql, db, sch)
                        if ssql != sql:
                            cands.append({'sql': ssql, 'source': model + '+snap',
                                          'correct': ex_correct(ssql, turn['query'], db)})
                by_src[model] = f'{ok}/{len(resps)}'
            nc = sum(c['correct'] for c in cands)
            print(f'[{i}-{j}] {db}  N={len(cands)} correct={nc} by_model={by_src}  :: {turn["utterance"][:45]}')
            turns.append({'turn_id': j, 'utterance': turn['utterance'],
                          'gold': turn['query'], 'candidates': cands})
            best = max(cands, key=lambda c: c['correct']) if cands else {'sql': turn['query']}
            interaction[-1]['query'] = turn['query'] if a.history == 'gold' else (best['sql'] or turn['query'])
        pool[str(i)] = {'db_id': db, 'turns': turns}
        json.dump(pool, open(out_path, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)

    print(f'\nSaved candidate pool -> {out_path}')
    print(f'Next: python scripts/rank_eval.py --pool {out_path} --k 3')


if __name__ == '__main__':
    main()
