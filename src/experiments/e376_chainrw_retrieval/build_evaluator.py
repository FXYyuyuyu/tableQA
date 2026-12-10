from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
s=(R/'src/experiments/e373_grounded_constraints/evaluate.py').read_text()
s=s.replace("MODES=['legacy_single','relevant_single','grounded_single','grounded_pool_hidden']","MODES=['lex_control','semantic_rw']")
s=s.replace("for position in ['add8']:","for position in ['add8','replace3']:")
a=s.index('    gates={}');b=s.index('\ndef main():',a)
s=s[:a]+'''    gates={}
    for ds,protocols in out['datasets'].items():
        d=protocols['normal'];m=d['pools']['semantic_rw_replace3']['metrics'];control=d['pools']['lex_control_replace3']['metrics'];base=d['baseline'];clone=next(x['metrics'] for x in d['copies']['replace3'] if x['slot']==6)
        good=all(m[k][j]>=c[k][j]-1e-8 for c in [base,control] for k in ['ts','ex'] for j in ['qm','im'])
        good=good and all(m['ts']['im']>c['ts']['im']+1e-8 for c in [base,control]) and m['ts']['im']>=clone['ts']['im']-1e-8
        good=good and d['chains']['semantic_rw']['new_covered_turns']>0
        if ds=='cosql':
            ext=protocols['extended']['pools']['semantic_rw_replace3']['metrics'];good=good and all(ext[k]['delta_qm']>=-1e-8 and ext[k]['delta_im']>=-1e-8 for k in ['ts','ex'])
        gates[ds]=bool(good)
    out['candidate_gates']={'semantic_rw':dict(pass_gate=all(gates.values()),datasets=gates)};out['recommended_arm']='semantic_rw' if all(gates.values()) else None;save(f'report_{STAGE}.json',out);return out
''' + s[b:]
(H/'evaluate.py').write_text(s)
