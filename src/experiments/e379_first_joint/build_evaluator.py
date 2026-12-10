from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
s=(R/'src/experiments/e378_scope_compiler/evaluate.py').read_text().replace("MODES=['lex_control','history_only','scope_only','scope_history']","MODES=['p0_control','p0_first','p6_control','p6_first']")
s=s.replace("old_flags=[[c['ok'] for c in t['cands']] for t in table]", "old_flags=[[c['ok'] for c in t['cands']] for t in table];currents={}")
s=s.replace("flags=[c['ok'] for c in current];pa=", "currents[mode]=current\n                flags=[c['ok'] for c in current];pa=")
where=s.index("            protocols[protocol]=entry")
joint='''            plans={'joint_control':('p0_control','p6_control'),'p0_only':('p0_first','p6_control'),'p6_only':('p0_control','p6_first'),'joint_first':('p0_first','p6_first'),'submit_only':('p0_first','p6_first')}
            for name,pair in plans.items():
                T=copy.deepcopy(table)
                for i,t in enumerate(T):
                    aa=('p0_control','p6_control') if name=='submit_only' and int(t['tid'])>0 else pair
                    for slot,arm in zip([0,6],aa):t['cands'][slot]=dict(currents[arm][i],slot=slot)
                m,f=score(T);di=E.flags_dialog(T,f)
                for metric in m:m[metric].update(delta_qm=m[metric]['qm']-bm[metric]['qm'],delta_im=m[metric]['im']-bm[metric]['im'])
                slices={}
                for label,mask in [('first',[int(t['tid'])==0 for t in T]),('follow',[int(t['tid'])>0 for t in T])]:
                    ids=[i for i,b in enumerate(mask) if b]
                    slices[label]=dict(n=len(ids),qm_ts=100*sum(f[i] for i in ids)/len(ids),oracle_ts=100*sum(any(c['ok'] for c in T[i]['cands']) for i in ids)/len(ids),new_covered=sum(any(c['ok'] for c in T[i]['cands']) and not any(old_flags[i]) for i in ids),new_covered_selected=sum(f[i] and not any(old_flags[i]) for i in ids),lost_coverage=sum(any(old_flags[i]) and not any(c['ok'] for c in T[i]['cands']) for i in ids))
                entry['pools'][name]=dict(metrics=m,slices=slices,ts_changes=dict(turn_wins=sum(a and not b for a,b in zip(f,bf)),turn_losses=sum(b and not a for a,b in zip(f,bf)),dialogue_wins=sum(di[d] and not bd[d] for d in bd),dialogue_losses=sum(bd[d] and not di[d] for d in bd)),oracle=E.metrics(T,[any(c['ok'] for c in t['cands']) for t in T]))
'''
s=s[:where]+joint+s[where:]
a=s.index('    gates={}');b=s.index('\ndef main():',a)
s=s[:a]+'''    checks={}
    for ds,protocols in out['datasets'].items():
        d=protocols['normal'];m=d['pools']['joint_first']['metrics'];control=d['pools']['joint_control']['metrics'];base=d['baseline']
        comparators=[base,control,d['pools']['p0_only']['metrics'],d['pools']['p6_only']['metrics']]
        good=all(m[k][j]>=c[k][j]-1e-8 for c in comparators for k in ['ts','ex'] for j in ['qm','im']) and all(m['ts']['im']>c['ts']['im']+1e-8 for c in [base,control])
        sl=d['pools']['joint_first']['slices'];cl=d['pools']['joint_control']['slices'];good=good and sl['first']['qm_ts']>=cl['first']['qm_ts']-1e-8 and all(sl['follow'][k]>=cl['follow'][k]-1e-8 for k in ['qm_ts','oracle_ts'])
        if ds=='cosql':
            ext=protocols['extended']['pools']['joint_first']['metrics'];good=good and all(ext[k]['delta_qm']>=-1e-8 and ext[k]['delta_im']>=-1e-8 for k in ['ts','ex'])
        checks[ds]=bool(good)
    out['candidate_gates']={'joint_first':dict(pass_gate=all(checks.values()),datasets=checks)};out['recommended_arm']='joint_first' if all(checks.values()) else None;save(f'report_{STAGE}.json',out);return out
''' +s[b:]
(H/'evaluate.py').write_text(s)
