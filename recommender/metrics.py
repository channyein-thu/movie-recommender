"""Ranking metrics for the case of exactly one correct movie per user."""
import numpy as np


def recall_at_k(recommended, target, k=10):
    """1 if the hidden movie is in the top k, otherwise 0."""
    return float(target in list(recommended[:k]))


def ndcg_at_k(recommended, target, k=10):
    """Like recall, but a higher position earns more: 1.0 for 1st, 0.63 for 2nd ..."""
    top = list(recommended[:k])
    if target not in top:
        return 0.0
    return float(1 / np.log2(top.index(target) + 2))
