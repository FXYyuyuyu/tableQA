import sys,json,pickle,copy
sys.argv=['check','sparc']
import evaluate as V
T=json.loads((V.H.parent/'e383_baseline_interface/pool_sparc_scoped_values.json').read_text());S=V.E.load_frozen()['sparc']['S'];S.set_ctx(T);sel=V.C.Selector(S);cs=[sel.choose(t) for t in T]
m={k:V.E.metrics(T,[c['labels'][k] for c in cs]) for k in ['em','ts','ex']};expected=json.loads((V.H.parent/'e383_baseline_interface/train_report.json').read_text())['datasets']['sparc']['scoped_values']['selectors']['typed_select']['metrics'];assert m==expected
H=V.H.parent/'e386_state_causality';cache=pickle.loads((H/'candidate_cache.pkl').read_bytes());em=pickle.loads((H/'em_cache.pkl').read_bytes());tr={d['did']:d for d in map(json.loads,(H/'dialogs_sparc.jsonl').read_text().splitlines())};U=copy.deepcopy(T)
for t in U:
 raw=tr[t['did']]['turns'][t['tid']]['arms']['role_links']['committed_sql'];p=cache['sparc',raw,t['gold'],t['db']]['value']
 for sql,v in p['executions'].items():S._E[t['db'],sql]=v
 lab=dict(p['labels'][p['sql']]['normal'],em=em[p['sql'],t['gold'],t['db']]['value']);t['cands'].append(dict(sql=p['sql'],raw=raw,r4=p['r4'],ok=lab['ts'],labels=lab,slot=7))
S.set_ctx(U);sel=V.C.Selector(S);cs=[sel.choose(t) for t in U];new={k:V.E.metrics(U,[c['labels'][k] for c in cs]) for k in ['em','ts','ex']};expected=json.loads((H/'report_sparc.json').read_text())['datasets']['sparc']['normal']['pools']['role_links_add8']['metrics']
assert all(abs(new[k][z]-expected[k][z])<1e-10 for k in ['em','ts','ex'] for z in ['qm','im'])
V.save('evaluator_preflight.json',dict(pass_check=True,baseline=m,e386_role_links=new));print('PASS',new)
