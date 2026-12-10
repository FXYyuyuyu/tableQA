"""Distinguish a recorded model abstention from a missing inference response."""
def validate_completed_dialogues(records):
    ids=[str(d['did']) for d in records]
    if len(ids)!=len(set(ids)):raise RuntimeError('Duplicate completed dialogue records')
    for d in records:
        if [int(t['tid']) for t in d['turns']]!=list(range(len(d['turns']))):raise RuntimeError('Incomplete dialogue turn sequence')
        for t in d['turns']:
            if set(t['arms'])!={'own','pool_raw','pool_norm'}:raise RuntimeError('Incomplete paired arms')
            for arm,tr in t['arms'].items():
                if not tr.get('requests') or not (tr.get('response') or '').strip():
                    raise RuntimeError(f"No recorded completed response at {d['did']}/{t['tid']}/{arm}; cannot score it as a model error")
