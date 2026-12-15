import score as s
from score import *
# Smoke test only the scoring integration on completed conversations.
p=H/'check'
p.mkdir(exist_ok=True)
for ds in ['sparc','cosql']:
    plan=read(H/f'plan_dev_{ds}.json')
    (p/f'plan_dev_{ds}.json').write_text(json.dumps({i:v for i,v in plan.items() if (H/'dev'/ds/f'{i}.json').exists()}))
if not (p/'dev').exists():(p/'dev').symlink_to(H/'dev')
s.H=p
s.base=['archive','gap_public']
dev.BASE=['baseline','typed_select',*s.base]
dev.expand=s.expand
shutil.copy2(E/'e521_official_receiver/eval7/work_cache.pkl',p/'work_cache.pkl')
score(p,candidate_views=partial(full_views,branch_dir=p,arms=s.base),arms=s.base+['gap_public_direct','gap_public_endorsed'],branch_dir=p,reference='full',evaluator_transform=s.transform)
