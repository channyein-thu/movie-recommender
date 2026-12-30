"""Turn ratings into matrices and measure a model on held-out movies."""
import numpy as np
import pandas as pd

from .data import LIKED
from .metrics import ndcg_at_k, recall_at_k
from .models import recommend


class Matrices:
    """User x movie tables built from training ratings only."""

    def __init__(self, train, all_movie_ids, all_user_ids):
        self.movie_ids = np.array(sorted(all_movie_ids))
        self.user_ids = np.array(sorted(all_user_ids))
        self.movie_col = {m: i for i, m in enumerate(self.movie_ids)}
        self.user_row = {u: i for i, u in enumerate(self.user_ids)}

        rows = train["userId"].map(self.user_row).to_numpy()
        cols = train["movieId"].map(self.movie_col).to_numpy()
        shape = (len(self.user_ids), len(self.movie_ids))

        self.seen = np.zeros(shape, dtype=bool)
        self.seen[rows, cols] = True
        self.likes = np.zeros(shape, dtype="float32")
        self.likes[rows, cols] = (train["rating"] >= LIKED).to_numpy()


def evaluate(model, matrices, held_out, k=10):
    """Return one row per user with recall and ndcg."""
    results = []
    for row in held_out.itertuples():
        user = matrices.user_row[row.userId]
        target = matrices.movie_col[row.movieId]
        top = recommend(model, user, matrices.seen, k)
        results.append((row.userId, recall_at_k(top, target, k), ndcg_at_k(top, target, k)))
    return pd.DataFrame(results, columns=["userId", "recall", "ndcg"])


def bootstrap_difference(a, b, rounds=10_000, seed=0):
    """95% interval for mean(a - b), resampling users with replacement."""
    difference = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(difference), size=(rounds, len(difference)))
    return np.percentile(difference[picks].mean(axis=1), [2.5, 97.5])
