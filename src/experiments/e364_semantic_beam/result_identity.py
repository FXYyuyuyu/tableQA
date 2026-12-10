"""Exact identity-column witness before the legacy column-permutation search."""
from collections import Counter


def identity_first(legacy):
    def compare(left,right,order_matters):
        # Identity is one allowed joint column permutation. Duplicate counts and
        # requested row ordering remain significant, as in the legacy matcher.
        if left==right:return True
        if not order_matters and len(left)==len(right) and Counter(left)==Counter(right):return True
        return legacy(left,right,order_matters)
    return compare


def install():
    import bounded_match
    if not getattr(bounded_match.result_eq,'_identity_witness',False):
        bounded_match.result_eq=identity_first(bounded_match.result_eq)
        bounded_match.result_eq._identity_witness=True
