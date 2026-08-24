"""Trajectory energy = weighted sum of evidence potentials (a linear EBM). Decoding picks the
minimum-energy trajectory; see decode.py (P2). Weights are tunable / learnable.
"""
DEFAULT_W = {'valid': 1.0, 'ground': 1.0, 'schema': 1.0, 'trans': 1.0}


def unary(cand_potentials, w=DEFAULT_W):
    """cand_potentials: dict with keys valid/ground/schema for one candidate."""
    return (w['valid'] * cand_potentials.get('valid', 0.0)
            + w['ground'] * cand_potentials.get('ground', 0.0)
            + w['schema'] * cand_potentials.get('schema', 0.0))


def trajectory_energy(unary_list, trans_list, w=DEFAULT_W):
    """unary_list: per-turn unary energies; trans_list: per-edge φ_trans energies."""
    return sum(unary_list) + w['trans'] * sum(trans_list)
