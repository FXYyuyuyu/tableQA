"""Materialize the unchanged cache-label machinery with a new registered gate."""
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];P=R/'src/experiments/e370_clause_contrast'
s=(P/'evaluate.py').read_text();s=s.replace("MODES=['pool_plain','positive_only','single_contrast','pool_contrast']","STAGE=sys.argv[1]\nMODES=['legacy_single','relevant_single','grounded_single','grounded_pool_hidden']")
a=s.index('    gates={}');b=s.index('\ndef main():',a)
s=s[:a]+'''    gates={}
    for mode in ['relevant_single','grounded_single','grounded_pool_hidden']:
        checks={}
        for ds,protocols in out['datasets'].items():
            d=protocols['normal'];m=d['pools'][mode+'_add8']['metrics'];old=d['pools']['legacy_single_add8']['metrics'];base=d['baseline'];clone=next(x['metrics'] for x in d['copies']['add8'] if x['slot']==6)
            good=all(m[k][j]>=c[k][j]-1e-8 for c in [base,old] for k in ['ts','ex'] for j in ['qm','im'])
            good=good and m['ts']['im']>old['ts']['im']+1e-8 and m['ts']['im']>=clone['ts']['im']-1e-8
            if ds=='cosql':
                ext=protocols['extended']['pools'][mode+'_add8']['metrics'];good=good and all(ext[k]['delta_qm']>=-1e-8 and ext[k]['delta_im']>=-1e-8 for k in ['ts','ex'])
            checks[ds]=bool(good)
        gates[mode]=dict(pass_gate=all(checks.values()),datasets=checks)
    out['candidate_gates']=gates;out['recommended_arm']=next((m for m in ['grounded_pool_hidden','grounded_single','relevant_single'] if gates[m]['pass_gate']),None);out['dev_position']=None;save(f'report_{STAGE}.json',out);return out
''' + s[b:]
s=s.replace('nses=E.load_frozen();meta=',"nses={STAGE:E.load_frozen()[STAGE]};meta=").replace("for ds in ['sparc','cosql']:","for ds in [STAGE]:")
s=s.replace("seed=R/'src/experiments/e364_semantic_beam/candidate_cache.pkl'","seed=R/'src/experiments/e370_clause_contrast/candidate_cache.pkl'").replace("R/'src/experiments/e364_semantic_beam/em_cache.pkl'","R/'src/experiments/e370_clause_contrast/em_cache.pkl'")
s=s.replace("save('evaluation_status.json'","save(f'evaluation_status_{STAGE}.json'").replace("gates=report['gates'],dev_position=report['dev_position']","candidate_gates=report['candidate_gates'],recommended_arm=report['recommended_arm']")
# add8 is the only new decision position; keep replace3 as a declared diagnostic,
# never use it for selecting the arm or continuing to CoSQL.
s=s.replace("for position in ['add8','replace3']:","for position in ['add8']:")
(H/'evaluate.py').write_text(s)
print('Bounded stage evaluator materialized; gate is on actual add8 IM, not single accuracy')
