"""Download MovieLens and split it into train, validation and test sets."""
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
LIKED = 4.0  # a rating of 4 stars or more counts as "liked"


def load_data():
    """Return (ratings, movies). Downloads the data (about 1 MB) the first time."""
    folder = DATA_DIR / "ml-latest-small"
    if not (folder / "ratings.csv").exists():
        print("Downloading MovieLens ml-latest-small ...")
        content = urllib.request.urlopen(URL, timeout=60).read()
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            archive.extractall(DATA_DIR)
    return pd.read_csv(folder / "ratings.csv"), pd.read_csv(folder / "movies.csv")


def hold_out_last_liked(ratings):
    """Hold out each user's latest liked movie.

    Returns (train, held_out):
      held_out - one row per user: the last movie they rated 4 or higher
      train    - only that user's ratings from BEFORE the held-out movie

    Ratings made at the same time or later are dropped, so we never use a
    user's own future to predict their past. Users with no earlier ratings
    are left out of held_out.
    """
    liked = ratings[ratings["rating"] >= LIKED]
    # movieId breaks ties, so the result is the same on every run
    last = liked.sort_values(["timestamp", "movieId"]).groupby("userId").tail(1)

    cutoff = ratings["userId"].map(last.set_index("userId")["timestamp"])
    train = ratings[ratings["timestamp"] < cutoff]

    held_out = last[last["userId"].isin(train["userId"])]
    return train.reset_index(drop=True), held_out.reset_index(drop=True)
