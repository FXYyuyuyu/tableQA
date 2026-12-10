"""Specialized native prompts and causal routing for checked condition evidence."""
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e522_peer_conditions"))
import expanded522 as observations
from native522 import mentioned

SLOTS = (0, 5, 6)
ARMS = ("roles", "own", "peer")
ROLES = (
    "Focus on schema and value binding. Match each named entity to its semantic column and exact "
    "database value (city vs venue name, name vs ID). Trace the key path from requested entities "
    "to related rows. Preserve the entity set with a join, EXISTS, or IN as appropriate; use a "
    "scalar subquery only for a genuinely single value. Check duplicates introduced by joins.",
    "Focus on operation and answer cardinality. Identify the output unit and requested fields before SQL. "
    "For a singular extreme or the first/latest item, explicitly check if one ranked row is requested; "
    "for all ties use the matching set. Keep ranking and HAVING measures out of SELECT unless requested. "
    "Distinguish a count of entities from a count of their records and use grouping only when required.",
    "Focus on reference resolution and clarification. Resolve the newest request against the user "
    "dialogue. Treat a final explicit correction as authoritative; a confirmation adopts the clarified "
    "request. Use a named referent supplied by clarification directly instead of recomputing an earlier "
    "ranking. Identify the smallest intended change, including set intersection vs exception, and "
    "retain only constraints that still apply.",
)
CARRY = re.compile(
    r"\b(?:of (?:these|those|them)|among (?:these|those|them)|these|those|them|their|its|"
    r"that (?:one|person|instructor|student|department|school|customer|artist|group|result)|"
    r"the same|remaining|previous|what about|how about|his|her)\b", re.I
)
RESET = re.compile(r"\b(?:instead|exclude|excluding|without|except|regardless|ignore|other than|across all|no longer)\b", re.I)

def fingerprint(fact):
    return json.dumps(fact, sort_keys=True, ensure_ascii=False)


def matching_facts(node, request):
    if RESET.search(request):
        return []
    carry = bool(CARRY.search(request))
    result = []
    for fact in node["facts"]:
        kind = fact["kind"]
        field = fact["column"].replace("_", " ")
        explicit = mentioned(request, field)
        if kind == "spoken_filter":
            explicit = mentioned(request, fact["value"])
            if carry or explicit:
                result.append((3 if explicit else 1, fact))
        elif kind == "entity_keys":
            if carry and 1 <= len(fact["values"]) <= 8:
                result.append((2 if explicit else 1, fact))
        elif kind == "field" and explicit:
            result.append((2, fact))
        elif kind == "group_key" and explicit and re.search(r"\b(?:each|per|by)\b", request, re.I):
            result.append((2, fact))
    return result


def request_text(question):
    segments = [piece.strip() for piece in question.split("|") if piece.strip()]
    if len(segments) >= 2 and re.fullmatch(r"(?:yes|yeah|yep|correct|exactly|right|sure)[.! ]*", segments[-1], re.I):
        return segments[-2]
    return segments[-1] if segments else question


def evidence(nodes, request, allow_peer, identity):
    self_facts = [
        [f for _, f in sorted(matching_facts(n, request), key=lambda item: (-item[0], fingerprint(item[1])))[:3]]
        for n in nodes
    ]
    if not allow_peer or RESET.search(request):
        return self_facts, {}
    choices = []
    for source, node in enumerate(nodes):
        for rank, fact in matching_facts(node, request):
            if fingerprint(fact) in node.get("nonlocal_origins", []):
                continue
            for receiver, target in enumerate(nodes):
                if receiver == source or fact in target["facts"]:
                    continue
                same_table = any(v["table"] == fact["table"] for v in target["facts"])
                # A weak reference alone needs compatible table provenance.
                if rank == 1 and not same_table:
                    continue
                # Do not overwrite a different explicit binding on the same column.
                if fact["kind"] == "spoken_filter" and any(
                    f["kind"] == "spoken_filter" and (f["table"], f["column"]) == (fact["table"], fact["column"])
                    for f in target["facts"]
                ):
                    continue
                if fact["kind"] == "entity_keys" and any(
                    f["kind"] == "entity_keys" and (f["table"], f["column"]) == (fact["table"], fact["column"])
                    for f in target["facts"]
                ):
                    continue
                salt = hashlib.sha256(f"{identity}/{source}/{receiver}/{fingerprint(fact)}".encode()).hexdigest()
                choices.append((-rank, not same_table, bool(self_facts[receiver]), salt, receiver, source, fact))
    if not choices:
        return self_facts, {}
    *_, receiver, source, fact = min(choices, key=lambda item: item[:-1])
    return self_facts, {receiver: (source, fact)}


def hint(k, arm, tid, request, own, borrowed):
    text = ROLES[k] + " Keep the native response format."
    if arm != "roles" and tid and (CARRY.search(request) or own or borrowed) and not RESET.search(request):
        text += (" Before writing SQL, check which restrictions on the referenced population still apply. "
                 "Preserve the direction of inherited comparisons (such as below vs equal to a prior "
                 "aggregate), unless the current user changed it. Treat observations as evidence about "
                 "the previous turn and independently verify that they apply now.")
        if own or borrowed:
            text += "\nPrevious-turn observations: " + json.dumps(
                dict(from_this_chain=own, from_another_chain=borrowed), ensure_ascii=False
            )
    return text
