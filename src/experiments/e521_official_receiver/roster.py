import itertools
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def select_slots(k):
    training = [json.loads((HERE.parent / "e448_cluster_scores" / f"calibration_{ds}.json").read_text())
                for ds in ("sparc", "cosql")]
    candidates = [slots + (6,) for slots in itertools.combinations(range(6), k-1)]
    def coverage(slots):
        return sum(sum(any(r["flags"][i] for i in slots) for r in data)/len(data) for data in training)
    return max(candidates, key=coverage)


