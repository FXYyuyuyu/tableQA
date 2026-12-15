from pathlib import Path
import json, sys

H = Path(__file__).resolve().parent
if "dual" in sys.argv:
    H = H / "dual"


def read(f):
    return json.loads(f.read_text())


def verify(n):
    bad = []
    for ds in ("sparc", "cosql"):
        calls = read(H / f"calls{n}_{ds}.json")
        rows = read(
            (H.parent / f"dual_eval{n}" if "dual" in sys.argv else H / f"eval{n}")
            / f"paired_dev_{ds}.json"
        )
        submissions = {}
        for row in rows:
            did, turn = row["did"], row["tid"]
            key = f"{did}.{turn}"
            assert len(row["coverage"]["witness"]) == 6 + (key in calls)
            if key in calls:
                item = calls[key]["witness"]
                assert item["previous"] and item["hint"] and turn > 0
                if submissions[did, turn - 1] != item["previous"]:
                    bad.append((ds, key))
            submissions[did, turn] = row["sql"]["witness"]
    return bad


if __name__ == "__main__":
    n = int(sys.argv[1])
    bad = verify(n)
    print(bad)
    if bad:
        sys.exit(1)
    (H / "verified").write_text(str(n))
