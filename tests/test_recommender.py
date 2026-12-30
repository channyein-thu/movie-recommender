import numpy as np
import pandas as pd
import pytest

from recommender.data import hold_out_last_liked
from recommender.metrics import ndcg_at_k, recall_at_k
from recommender.models import ItemBased, Popularity, recommend


def make_ratings(rows):
    return pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])


def test_split_holds_out_last_liked_and_drops_the_future():
    ratings = make_ratings([
        (1, 10, 5.0, 100),
        (1, 11, 4.0, 200),  # last liked movie
        (1, 12, 2.0, 200),  # same time: must not be in train
        (1, 13, 1.0, 300),  # later: must not be in train
    ])
    train, held_out = hold_out_last_liked(ratings)
    assert held_out["movieId"].tolist() == [11]
    assert train["movieId"].tolist() == [10]


def test_user_without_earlier_ratings_is_not_tested():
    train, held_out = hold_out_last_liked(make_ratings([(1, 10, 5.0, 100)]))
    assert len(train) == 0 and len(held_out) == 0


def test_metrics():
    assert recall_at_k([5, 6, 7], 7) == 1
    assert recall_at_k([5, 6, 7], 7, k=2) == 0
    assert ndcg_at_k([5, 6, 7], 5) == 1
    assert ndcg_at_k([5, 6, 7], 6) == pytest.approx(1 / np.log2(3))
    assert ndcg_at_k([5, 6, 7], 9) == 0


LIKES = np.array([[1, 1, 0, 0],
                  [1, 1, 0, 0],
                  [0, 0, 1, 1],
                  [1, 0, 0, 0]], dtype="float32")


def test_cosine_similarity_by_hand():
    model = ItemBased(neighbours=4, shrink=0).fit(LIKES)
    # movies 0 and 1 share 2 users; they have 3 and 2 likes
    assert model.similarity[0, 1] == pytest.approx(2 / np.sqrt(3 * 2))
    assert model.similarity[0, 2] == 0


def test_item_based_recommends_the_similar_movie():
    model = ItemBased(neighbours=2, shrink=0).fit(LIKES)
    assert recommend(model, 3, LIKES > 0, n=1).tolist() == [1]


def test_seen_movies_are_skipped():
    top = recommend(Popularity().fit(LIKES), 0, LIKES > 0, n=2)
    assert set(top.tolist()) == {2, 3}
