"""Separate alternate donor choice from repair and gating on the same seven slots."""
from collections import Counter
from census import E,H,read,write,proposals,signature

def main():
    report={}
    for ds in ('sparc','cosql'):
        rows=read(E/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
        calibration=read(E/'e448_cluster_scores'/f'calibration_{ds}.json')
        canon=read(E/'e422_observed_exclusion'/f'paired_train_{ds}.json')
        panel={r['did']:r for r in read(H/f'panel_{ds}.json')}
        stats=Counter()
        for i,(r,c,sub) in enumerate(zip(rows,calibration,canon)):
            did,tid,db=r['did'],r['tid'],r['db']
            assert (did,tid)==(c['did'],c['tid'])==(sub['did'],sub['tid'])
            if i+1==len(rows) or rows[i+1]['did']!=did:
                continue
            sqls=c['sqls'];group=proposals(ds,db,sqls)[0]
            congruent=bool(group and signature(ds,db,sub['sql'])==signature(ds,db,sqls[group[0]]))
            donor=sub['sql'] if congruent else sqls[group[0]] if group else None
            if 4<=len(group)<7:
                orig=sqls[group[0]]
                stats['gated_with_dissent']+=1
                stats['submission_in_group']+=congruent
                stats['different_sql']+=orig!=donor
                if congruent:
                    before,after=c['flags'][group[0]],c['base']['ts']
                    stats['previous_turn_wins']+=after>before
                    stats['previous_turn_losses']+=after<before
            if did in panel and tid==0:
                p=panel[did];assert group==p['fixed']
                raw=p['arms']['native']
                p['submission_in_group']=congruent
                p['arms']['semantic_minor']=[donor if len(group)>=4 and k not in group else s for k,s in enumerate(raw)]
                p['arms']['semantic_force']=[donor]*7 if group else p['arms']['own']
        write(H/f'semantic_panel_{ds}.json',list(panel.values()))
        report[ds]=stats
    write(H/'donor_audit.json',report)

if __name__=='__main__':main()
