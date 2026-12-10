import sys,json
sys.argv=['check','sparc']
import evaluate as V
T=json.loads((V.H.parent/'e383_baseline_interface/pool_sparc_scoped_values.json').read_text());S=V.E.load_frozen()['sparc']['S'];S.set_ctx(T);sel=V.C.Selector(S);cs=[sel.choose(t) for t in T]
m={k:V.E.metrics(T,[c['labels'][k] for c in cs]) for k in ['em','ts','ex']};expected=json.loads((V.H.parent/'e383_baseline_interface/train_report.json').read_text())['datasets']['sparc']['scoped_values']['selectors']['typed_select']['metrics'];assert m==expected,(m,expected)
V.save('evaluator_preflight.json',dict(pass_check=True,baseline_exact=True,metrics=m));print('PASS',m)
