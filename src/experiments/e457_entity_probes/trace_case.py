import re,sqlite3
from experiment import H,E,read,rank
import json
def main():
    S=rank.E.load_frozen()['cosql']['S']
    rows=read(E/'e383_baseline_interface/pool_cosql_scoped_values.json');S.set_ctx(rows)
    panel=read(E/'e454_explicit_relation/paired_cosql.json')
    out=[]
    for r in panel:
        if r['did']!='479' or r['tid'] not in (1,2):continue
        tab=next(t for t in rows if (t['did'],t['tid'])==(r['did'],r['tid']))
        sqls=r['arms']['compiled']['candidates']
        for k,s in enumerate(sqls):
            v=S.exq(s,r['db'])
            out.append(dict(turn=r['tid'],slot=k+1,cols=v['cols'],ungrounded=S._GC.UG(s,tab['ctx'])[0],intersect=S.IXP*S._GC.ix(s),form=float(S.SIGN@S.form(s)),features=S.form(s).tolist()))
    (H/'insurance_trace.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
