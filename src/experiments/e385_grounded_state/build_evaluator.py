from pathlib import Path
h=Path(__file__).resolve().parent
s=(h.parent/'e381_bound_query_state/evaluate.py').read_text()
s=s.replace("MODES=['p6_control','rewrite2','bound_first','bound_state']","MODES=['control','example','state','combined']\nsp=importlib.util.spec_from_file_location('e385_contract',H.parent/'e357_contract_select/selector.py');C=importlib.util.module_from_spec(sp);sp.loader.exec_module(C)")
s=s.replace("ex=old_labels[('ex',(ds,c['sql'],t['gold'],t['db']))];assert ex['error'] is None;ts=bool(c['ok'])","ex={'value':c['labels']['ex'],'error':None};ts=bool(c['ok'])")
s=s.replace("S.set_ctx(T);selected=[S.select(t,prune=False,use_route=False) for t in T]","S.set_ctx(T);selector=C.Selector(S);selected=[selector.choose(t) for t in T]")
s=s.replace("dict(metrics=m,slices=slices,selected_novel=selected_novel,ts_changes=", "dict(metrics=m,slices=slices,ts_flags=f,selected_novel=selected_novel,ts_changes=")
s=s.replace("for slot in range(7):","for slot in [6]:")
a=s.index("    d=out['datasets']['sparc']['normal'];arm=");b=s.index("    save(f'report_{STAGE}.json',out);return out",a)
s=s[:a]+'''    d=out['datasets']['sparc']['normal'];arm='combined';m=d['pools'][arm+'_add8']['metrics']
    controls=[d['baseline'],d['pools']['control_add8']['metrics']]
    clone=next(x['metrics'] for x in d['copies']['add8'] if x['slot']==6)
    checks=dict(no_ts_ex_regression=all(m[k][j]>=c[k][j]-1e-8 for c in controls for k in ['ts','ex'] for j in ['qm','im']),
        higher_pool_im=all(m['ts']['im']>c['ts']['im']+1e-8 for c in controls+[clone]),
        selected_novel_answer=len(d['pools'][arm+'_add8']['selected_novel'])>=1)
    out['candidate_gates']={arm:dict(pass_gate=all(checks.values()),checks=checks)}
    out['recommended_arm']=arm if all(checks.values()) else None
    out['migration']='disabled_by_user; full SParC train only; positive coverage retained even on pool gate failure'
    out['factorial_pool_deltas']={a+'_vs_'+b:{k:{j:d['pools'][a+'_add8']['metrics'][k][j]-d['pools'][b+'_add8']['metrics'][k][j] for j in ['qm','im']} for k in ['em','ts','ex']} for a,b in [('state','control'),('combined','example'),('example','control'),('combined','state')]}
    old_novel=json.loads((H.parent/'e382_output_envelope/matched_runner/report_sparc.json').read_text())['datasets']['sparc']['normal']['chains']['bound_first']['novel_cases']
    target={(str(x['did']),x['tid']) for x in old_novel};tracking=[]
    for t in nses['sparc']['BASE']:
        if (str(t['did']),t['tid']) not in target:continue
        row=dict(did=t['did'],tid=t['tid'],db=t['db'],question=t['q'],gold=t['gold'],arms={})
        rawturn=next(z for x in read('sparc') if x['did']==str(t['did']) for z in x['turns'] if z['tid']==t['tid'])
        for mode,tr in rawturn['arms'].items():
            p=cache['sparc',tr['committed_sql'],t['gold'],t['db']]['value'];row['arms'][mode]=dict(sql=p['sql'],labels=p['labels'][p['sql']]['normal'])
        tracking.append(row)
    out['e381_five_tracking']=tracking
''' +s[b:]
s=s.replace("nses={STAGE:E.load_frozen()[STAGE]};meta=", "nses={STAGE:E.load_frozen()[STAGE]}\n    nses[STAGE]['BASE']=json.loads((H.parent/'e383_baseline_interface/pool_sparc_scoped_values.json').read_text())\n    meta=")
s=s.replace("R/'src/experiments/e379_first_joint/em_cache.pkl'","R/'src/experiments/e383_baseline_interface/em_cache.pkl'")
(h/'evaluate.py').write_text(s)
