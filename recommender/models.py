"""Two recommenders with the same interface: fit(matrix), then score(user)."""
import numpy as np


class Popularity:
    """Baseline: recommend the movies liked by the most users."""

    def fit(self, likes):
        self.counts = likes.sum(axis=0)
        return self

    def score(self, user):
        return self.counts  # the same scores for every user


class ItemBased:
    """Item-based collaborative filtering with cosine similarity.

    Two movies are similar when many of the same users liked both of them.
    A movie scores highly when it is similar to movies the user already liked.

    neighbours - each movie keeps only this many most similar movies
    shrink     - lowers similarities that are based on very few shared users
    """

    def __init__(self, neighbours=50, shrink=10):
        self.neighbours = neighbours
        self.shrink = shrink

    def fit(self, likes):
        self.likes = likes
        shared = likes.T @ likes                 # users who liked both movies
        length = np.sqrt(np.diag(shared))        # vector length of each movie
        similarity = shared / (np.outer(length, length) + self.shrink + 1e-9)
        np.fill_diagonal(similarity, 0)          # a movie is not its own neighbour

        k = self.neighbours
        if k < similarity.shape[0]:
            # keep the k largest values in each row and set the rest to 0
            smallest = np.argpartition(similarity, -k, axis=1)[:, :-k]
            np.put_along_axis(similarity, smallest, 0, axis=1)
        self.similarity = similarity
        return self

    def score(self, user):
        return self.similarity @ self.likes[user]


def recommend(model, user, seen, n=10):
    """Return the n best column numbers for a user, skipping movies already seen."""
    scores = model.score(user).astype("float64")
    scores[seen[user]] = -np.inf
    return np.argsort(-scores, kind="stable")[:n]
