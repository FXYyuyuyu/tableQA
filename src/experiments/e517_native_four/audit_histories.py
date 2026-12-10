"""Reconstruct every input history digest using only nodes in the saved four-way dialogue."""
import hashlib
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROSTER = json.loads((HERE / "protocol.json").read_text())["slots"]


def digest(history):
    return hashlib.sha256(json.dumps(history, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def audit(ds):
    counts = Counter()
    for path in sorted((HERE / ds).glob("*.json")):
        row = json.loads(path.read_text())
        assert row["did"] == path.stem and row["dataset"] == ds
        counts["dialogues"] += 1
        counts["turns"] += len(row["turns"])
        counts.update(row["counts"])
        assert row["counts"].get("valid_old_requests_reused", 0) == 0
        for arm in ("independent", "shared_all"):
            histories = [[] for _ in ROSTER]
            winners = []
            last_winner = None
            for t in row["turns"]:
                state = t["arms"][arm]
                chains = state["chains"]
                assert [c["original_slot"] for c in chains] == ROSTER
                share = arm == "shared_all" and last_winner is not None
                for k,c in enumerate(chains):
                    assert c["history_intervened"] == share
                    assert c["history_input_sha256"] == digest(winners if share else histories[k])
                    if share:
                        counts["verified_shared_inputs"] += 1
                    histories[k].append(dict(sql=c["pred_sql"], text=c["response"]))
                last_winner = state["winner"]
                assert (last_winner is None and state["votes"] == 0) or (last_winner in range(4) and 1 <= state["votes"] <= 4)
                winners.append(histories[last_winner or 0][-1])
    return dict(counts)


if __name__ == "__main__":
    print(json.dumps({ds:audit(ds) for ds in ("sparc", "cosql")}, indent=2))
