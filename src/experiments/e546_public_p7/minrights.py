import score as s
from score import *
out=H/'minrights'
out.mkdir(exist_ok=True)
shutil.copy2(H/'mineval'/'work_cache.pkl',out/'work_cache.pkl')
src=H/'minimal'
s.base=['archive','strong_minimal']
dev.BASE=['baseline','typed_select',*s.base]
dev.expand=expand
score(out,candidate_views=partial(full_views,branch_dir=src,arms=s.base),arms=s.base+['strong_minimal_direct','strong_minimal_endorsed'],branch_dir=src,reference='full',evaluator_transform=transform)
