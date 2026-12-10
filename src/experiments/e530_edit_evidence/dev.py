"""Compare compact independent pools with the verified published Dev stack."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"e520_fixed_receiver"))
from score_dev520 import score
sys.path.insert(0, str(HERE.parent/"e521_official_receiver"))
from score521 import compact_selector

ARMS = ("archive", "control", "pulse")
SLOTS = {"control": (0,5,6), "pulse": (0,2,5,6)}


def compact_views(rows, formal, ds, selector, r4):
    result = {"typed_select": (rows,formal), "archive": (rows,formal)}
    for name, slots in SLOTS.items():
        result[name] = tuple(
            [dict(r,cands=[r["cands"][k] for k in slots]) for r in table]
            for table in (rows,formal)
        )
    return result


if __name__=="__main__":
    output = HERE/"dev_scores"
    output.mkdir(exist_ok=True)
    for ds in ("sparc","cosql"):
        (output/f"plan_dev_{ds}.json").write_text("{}\n")
    score(output, candidate_views=compact_views,reference="full",branch_dir=output,
          arms=ARMS,evaluator_transform=compact_selector)
