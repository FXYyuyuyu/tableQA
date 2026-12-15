from score import *
out=H/'mineval'
out.mkdir(exist_ok=True)
shutil.copy2(H/'eval'/'work_cache.pkl',out/'work_cache.pkl')
src=H/'minimal'
modes=['archive','strong_minimal']
score(out,candidate_views=partial(full_views,branch_dir=src,arms=modes),arms=modes,branch_dir=src,reference='full')
