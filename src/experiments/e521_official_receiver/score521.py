"""Apply the deployed selector to actual branches; verify every archived seven-slot submission."""
import fcntl
import sys
from functools import partial
from pathlib import Path
import shutil

original_args = sys.argv.copy()
from roster import HERE, select_slots
sys.path.insert(0, str(HERE.parent / "e520_fixed_receiver"))
from full_stack520 import full_views
from score_dev520 import score

arms = ("archive","control","pulse")


def compact_selector(source):
    # Compact arms have no access to a seven-slot fallback submission (e517 protocol).
    markers = [
        ("if t['q'].strip()=='* I have left the chat *':",
         "if mode not in ('control','pulse') and t['q'].strip()=='* I have left the chat *':"),
        ("for i in affected[ds]:\n                literal_groups=[]",
         "d['legacy_affected']=affected[ds]\n            affected[ds]=set(range(len(rows)))\n            for i in affected[ds]:\n                literal_groups=[]"),
        ("p=plans[ds][mode][i];ch=p['ch'];mem=p.get('robust_mem')",
         "if mode not in ('control','pulse') and i not in d['legacy_affected']:continue\n                    p=plans[ds][mode][i];ch=p['ch'];mem=p.get('robust_mem')")]
    for old,new in markers:
        assert source.count(old)==1
        source = source.replace(old,new)
    return source


if __name__ == "__main__":
    k = int(original_args[1])
    folder = HERE / f"k{k}"
    output = HERE / f"eval{k}"
    output.mkdir(exist_ok=True)
    lock = (output/"scoring.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    if (output/"verified").exists():
        sys.exit(0)
    if not (output/"work_cache.pkl").exists():
        shutil.copy2(HERE.parent/"e520_fixed_receiver/full_stack/work_cache.pkl",output/"work_cache.pkl")
    score(output, candidate_views=partial(full_views,branch_dir=folder,arms=arms,keep=select_slots(k)),
          arms=arms, branch_dir=folder, reference="full",evaluator_transform=compact_selector if k<7 else None)
    (output/"verified").touch()
