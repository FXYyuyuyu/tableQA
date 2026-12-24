"""Run the e552 deployed selector for SC@6. Reuse labeled SQL, never seven-slot decisions."""
from pathlib import Path
import sys
home=Path(__file__).resolve().parent
sys.argv=[sys.argv[0],'all','0']
src=(home.parent/'e552_scale/score.py').read_text()
src=src.replace("['4','14','8'] if step==0 else [size]","['sc']").replace("('4','14')","sizes")
src=src[:src.index('    prefix=SCALE/')]+'''    from replay_ablation import pools
    audit=read(E/'e394_budget_audit/audit_report.json')['datasets'][ds]
    return pools(rows,[r['run'] for r in audit['runs'][7:13]])

'''+src[src.index('def plan('):]
sys.path.insert(0,str(home.parent/'e475_five_row_ablation'))
src=src.replace("            sites=plan(ds,pair[0])","            continue\n            sites=plan(ds,pair[0])")
src=src.replace("SCALE/'evaluation/work_cache.pkl'","E/'e396_dev_history/sampling/work_cache.pkl'")
src=src[:src.index('        previous_scale=')]+'''        old=read(E/'e396_dev_history/sampling'/f'paired_{ds}.json')
        assert len(old)==len(records)
        assert all(r['coverage']['sixsc']==v['arms']['sc7']['slots'][:6] for r,v in zip(records,old))
'''+src[src.index("    else:\n        calls=read(H/f'calls_"):]
exec(src)
