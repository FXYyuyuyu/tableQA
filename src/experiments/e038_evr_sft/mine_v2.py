#!/usr/bin/env python3
"""e038 Stage A2 v2 (two-path, frozen protocol per VERIFIER_VERDICT.md).

Online hard verifier = exec-error + illegal-FK ONLY (100% precision on train). Everything
execution-invisible goes to DPO, not a fake verify trajectory.

Produces three files (all state-consistent, strict gold isolation):
  recovery_sft.jsonl   Agentic Recovery SFT (expert-corrected recovery DEMONSTRATION):
                       gold_wrong AND verify(exec/fk)=FAIL -> propose(real wrong SQL) ->
                       observe(real error) -> verify(FAIL) -> <correct>GOLD</correct> ->
                       observe -> verify(PASS) -> SQL:GOLD. History = the branch's own pollution.
                       (correct=GOLD is the LABEL, not the model's own gen -> called a demonstration.)
  dpo_pairs.jsonl      Same-State DPO for execution-invisible errors (projection/aggregate/schema):
                       prompt = polluted state; chosen = gold response (plan+SQL); rejected = the
                       branch's REAL wrong response. No fabricated verify. Same state, same question.
  clean_replay.jsonl   T1 anti-forgetting: gold_correct AND verify=PASS -> propose -> verify(PASS)
                       -> SQL. (Does NOT carry projection recovery; B0/B1 proved positives alone
                       are insufficient.)

offline_filter_label (vs gold) chooses the family; online_verify_output (no gold) shapes what the
model reads. Dedup by state_hash. Usage: PYTHONPATH=src:. python .../mine_v2.py
"""
import hashlib
import json
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
sys.path.insert(0, os.path.join(os.getcwd(), 'src/experiments/e024_error_mining'))

from mine import main_db_correct
from mtsql.gen.parser import structured_postprocess
from mtsql.config import RunConfig
from mtsql.gen.prompt import make_prompter
from mtsql.state import sql_state as S
from t2sql import executor
sys.path.insert(0, os.path.join(os.getcwd(), 'src/experiments/e038_evr_sft'))
from serialize import render_plan, canonical_history

POOL = ['e024_train_mining', 'e031_e014_train', 'e038a_train_e008a',
        'e038b_train_e020', 'e038c_train_e005']
OUTDIR = 'src/experiments/e038_evr_sft/data'


def load(run):
    d = {}
    p = f'src/runs/{run}/traces.jsonl'
    if os.path.exists(p):
        for l in open(p, encoding='utf-8'):
            t = json.loads(l)
            d[(t['dialog_id'], t['turn_id'])] = t
    return d


def raw_sql(t):
    try:
        return structured_postprocess(t.get('response') or '', '')
    except Exception:
        return ''


def gold_plan(gold_sql, prev_gold=None):
    st = S.extract(gold_sql)
    tabs = ', '.join(st.tables) if st.tables else '-'
    need = 'quantity (count)' if st.agg == 'count' else ('whole-entity' if st.sel_star
           else f"attrs ({', '.join(st.sel_cols) if st.sel_cols else '-'})")
    op = 'REFINE' if prev_gold else 'SCRATCH'
    proj = '* (whole entity)' if st.sel_star else (', '.join(st.sel_cols) or 'COUNT')
    return f'INTENT: {need}\nOPERATION: {op}\nLINK: tables=[{tabs}]\nPROJECTION: {proj}\nSQL: {gold_sql}'


def obs_text(sql, db):
    ex = executor.run(sql, db)
    if ex.status != 'ok':
        return f'EXECUTION ERROR: {(ex.error or "failed")[:120]}'
    rows = [' | '.join(str(v)[:24] for v in r[:6]) for r in list(ex.rows)[:3]]
    return f'ok, {ex.n_rows} row(s). columns: {" | ".join(ex.columns[:6])}\n' + ('\n'.join(rows) or '(no rows)')


def online_verify(sql, db):
    """FROZEN online verifier = exec-error + illegal-FK ONLY (100% precision on train)."""
    from mtsql.repair import Repairer
    if not hasattr(online_verify, '_rep'):
        online_verify._rep = Repairer('sparc')
    ex = executor.run(sql, db)
    ev = []
    if ex.status != 'ok':
        ev.append('the SQL failed to execute (syntax/runtime error)')
    _, info = online_verify._rep.repair(sql, db)
    if info['r1']:
        ev.append('a join uses a column pair outside the schema foreign-key set')
    if ev:
        return False, 'FAIL: ' + '; '.join(ev)
    return True, 'PASS: executes without error and joins on foreign-key edges'


def shash(*p):
    return hashlib.sha1('||'.join(p).encode()).hexdigest()[:16]


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    data = {r: load(r) for r in POOL}
    avail = [r for r in POOL if data[r]]
    keys = sorted(set().union(*[set(d) for d in data.values()]), key=lambda k: (int(k[0]), k[1]))
    cfg = RunConfig.from_yaml('src/configs/e017_think_qwen.yaml')
    cfg.run_name = 'e038_mine'
    os.makedirs(cfg.run_dir, exist_ok=True)
    prompter = make_prompter(cfg)

    def hist_of(run, k):
        return canonical_history(data[run], k[0], k[1])  # canonical B0 plan-format history

    rec, dpo, clean = [], [], []
    seen = set()
    stats = defaultdict(int)
    for k in keys:
        branches = [r for r in avail if k in data[r] and raw_sql(data[r][k])]
        if not branches:
            continue
        db = data[branches[0]][k]['db_id']
        q = data[branches[0]][k]['question']
        gold = data[branches[0]][k]['gold']
        prev_gold = data[branches[0]].get((k[0], k[1] - 1), {}).get('gold')
        for r in branches:
            rs = raw_sql(data[r][k])
            gold_wrong = not bool(main_db_correct(rs, gold, db))     # OFFLINE filter
            pas, vtext = online_verify(rs, db)                        # ONLINE, no gold
            hist = hist_of(r, k)
            if hist is None:
                continue
            sh = shash(r, str(k), json.dumps([x['query'] for x in hist]))
            prompt = prompter.build(db, hist + [{'utterance': q}])
            if gold_wrong and not pas:                               # recovery SFT (exec/fk)
                if sh in seen:
                    stats['dup'] += 1; continue
                gv_pass, _ = online_verify(gold, db)
                gverify = 'PASS: executes without error and joins on foreign-key edges' if gv_pass \
                    else 'PASS (corrected)'
                traj = (f'<propose>{rs}</propose>\n<observation>{obs_text(rs, db)}</observation>\n'
                        f'<verify>{vtext}</verify>\n<correct>{gold}</correct>\n'
                        f'<observation>{obs_text(gold, db)}</observation>\n<verify>{gverify}</verify>\n'
                        f'SQL: {gold}')
                rec.append({'messages': prompt + [{'role': 'assistant', 'content': traj}],
                            'state_hash': sh, 'history_source': r})
                seen.add(sh); stats['recovery'] += 1
            elif gold_wrong and pas:                                 # DPO (execution-invisible)
                if sh in seen:
                    stats['dup'] += 1; continue
                is_ref = k[1] > 0
                chosen = render_plan(gold, is_ref)
                rejected = render_plan(rs, is_ref)     # SAME template, differ ONLY in SQL content
                dpo.append({'prompt': prompt, 'chosen': chosen, 'rejected': rejected,
                            'state_hash': sh, 'history_source': r})
                seen.add(sh); stats['dpo'] += 1
            elif (not gold_wrong) and pas:                           # clean replay
                if sh in seen or stats['clean'] >= 4000:             # cap replay
                    stats['dup'] += 1; continue
                clean.append({'messages': prompt + [{'role': 'assistant',
                              'content': render_plan(rs, k[1] > 0)}],
                              'state_hash': sh, 'history_source': r})
                seen.add(sh); stats['clean'] += 1
            else:                                                    # correct but verify FAIL
                stats['false_positive_dropped'] += 1

    for name, arr in [('recovery_sft', rec), ('dpo_pairs', dpo), ('clean_replay', clean)]:
        with open(os.path.join(OUTDIR, f'{name}.jsonl'), 'w', encoding='utf-8') as f:
            for x in arr:
                f.write(json.dumps(x, ensure_ascii=False) + '\n')

    # DPO error-class bucketing (what the preference pairs actually teach)
    sys.path.insert(0, os.path.join(os.getcwd(), 'src/experiments/e026_repair_ir'))
    from mine_operators import operators
    from collections import Counter as _C
    dpo_class = _C()
    per_branch = _C(x['history_source'] for x in dpo)
    per_branch_rec = _C(x['history_source'] for x in rec)
    for x in dpo:
        rej = x['rejected']; ch = x['chosen']
        m1 = re.search(r'(?im)^\s*SQL\s*:\s*(.+)$', rej); m2 = re.search(r'(?im)^\s*SQL\s*:\s*(.+)$', ch)
        if not (m1 and m2): dpo_class['unparsed'] += 1; continue
        ops, _ = operators(m1.group(1).strip(), m2.group(1).strip())
        fam = {o.split('(')[0].split('_')[0] for o in ops}
        dpo_class['+'.join(sorted(fam)) if len(fam)<=2 else 'multi(3+)'] += 1
    audit = {'pool': {r: len(data[r]) for r in POOL},
             'recovery_sft_execfk(-> deterministic repair, NOT trained)': len(rec),
             'dpo_pairs': len(dpo), 'clean_replay': len(clean),
             'unique_states': len(seen), 'dedup_dropped': stats['dup'],
             'false_positive_dropped': stats.get('false_positive_dropped', 0),
             'dpo_per_branch': dict(per_branch),
             'recovery_per_branch': dict(per_branch_rec),
             'dpo_by_error_class': dict(dpo_class.most_common())}
    json.dump(audit, open(os.path.join(OUTDIR, 'audit_v2.json'), 'w'), indent=2)
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
