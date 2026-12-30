"""Show recommendations for one user: python recommend.py 1"""
import json
import sys
from pathlib import Path

from recommender.data import hold_out_last_liked, load_data
from recommender.evaluate import Matrices
from recommender.models import ItemBased, Popularity, recommend


def main():
    if len(sys.argv) != 2 or not sys.argv[1].isdigit():
        sys.exit("Usage: python recommend.py USER_ID   (1 to 610)")
    user_id = int(sys.argv[1])

    ratings, movies = load_data()
    title = movies.set_index("movieId")["title"]
    if user_id not in set(ratings["userId"]):
        sys.exit(f"User {user_id} is not in the data. Use 1 to 610.")

    train, test = hold_out_last_liked(ratings)
    data = Matrices(train, ratings["movieId"].unique(), ratings["userId"].unique())
    user = data.user_row[user_id]

    results = Path(__file__).parent / "results" / "test_results.json"
    chosen = json.loads(results.read_text())
    item = ItemBased(chosen["neighbours"], chosen["shrink"]).fit(data.likes)
    popular = Popularity().fit(data.likes)

    recent = train[(train["userId"] == user_id) & (train["rating"] >= 4)]
    print(f"User {user_id} recently liked:")
    for movie in recent.sort_values("timestamp")["movieId"].tail(8):
        print("   ", title[movie])

    hidden = test.loc[test["userId"] == user_id, "movieId"]
    hidden = hidden.iloc[0] if len(hidden) else None
    print("\nHidden movie to find:", title[hidden] if hidden else "none")

    for name, model in [("Popularity", popular), ("Item-based", item)]:
        print(f"\n{name} recommendations:")
        for place, column in enumerate(recommend(model, user, data.seen), 1):
            movie = data.movie_ids[column]
            print(f"{place:4}. {title[movie]}{'   <-- found it' if movie == hidden else ''}")


if __name__ == "__main__":
    main()
