"""Full experiment: choose settings on validation, then compare once on test."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from recommender.data import hold_out_last_liked, load_data
from recommender.evaluate import Matrices, bootstrap_difference, evaluate
from recommender.models import ItemBased, Popularity, recommend

RESULTS = Path(__file__).parent / "results"


def main():
    RESULTS.mkdir(exist_ok=True)
    ratings, _ = load_data()
    movie_ids, user_ids = ratings["movieId"].unique(), ratings["userId"].unique()

    # test = each user's last liked movie; validation = the one before it
    train, test = hold_out_last_liked(ratings)
    small_train, validation = hold_out_last_liked(train)
    print(f"Test users: {len(test)}, validation users: {len(validation)}")

    # 1. Choose settings using validation users only
    small = Matrices(small_train, movie_ids, user_ids)
    rows = []
    for neighbours in [20, 50, 100, 200]:
        for shrink in [0, 10, 50]:
            model = ItemBased(neighbours, shrink).fit(small.likes)
            scores = evaluate(model, small, validation)
            rows.append((neighbours, shrink, scores["recall"].mean(), scores["ndcg"].mean()))
    tuning = pd.DataFrame(rows, columns=["neighbours", "shrink", "recall@10", "ndcg@10"])
    tuning.to_csv(RESULTS / "validation.csv", index=False, float_format="%.4f")
    print(tuning.round(4).to_string(index=False))
    best = tuning.sort_values("ndcg@10", ascending=False).iloc[0]
    neighbours, shrink = int(best["neighbours"]), int(best["shrink"])
    print(f"Chosen: neighbours={neighbours}, shrink={shrink}")

    # 2. Train on all training data and test once
    full = Matrices(train, movie_ids, user_ids)
    popular = Popularity().fit(full.likes)
    item = ItemBased(neighbours, shrink).fit(full.likes)
    popular_scores = evaluate(popular, full, test)
    item_scores = evaluate(item, full, test)

    summary = {
        "test_users": len(test),
        "test_movies_never_seen_in_training": int((~test["movieId"].isin(train["movieId"])).sum()),
        "neighbours": neighbours,
        "shrink": shrink,
    }
    for metric in ["recall", "ndcg"]:
        low, high = bootstrap_difference(item_scores[metric], popular_scores[metric])
        summary[metric + "@10"] = {
            "popularity": round(popular_scores[metric].mean(), 4),
            "item_based": round(item_scores[metric].mean(), 4),
            "difference_95_percent_interval": [round(low, 4), round(high, 4)],
        }
    summary["users_hit"] = {
        "popularity": int(popular_scores["recall"].sum()),
        "item_based": int(item_scores["recall"].sum()),
        "both": int((popular_scores["recall"] * item_scores["recall"]).sum()),
    }

    # 3. Look deeper: who does it work for, and how varied are the lists?
    history = full.likes.sum(axis=1)
    test_history = test["userId"].map(lambda u: history[full.user_row[u]])
    popularity_of_target = test["movieId"].map(lambda m: popular.counts[full.movie_col[m]])
    groups = pd.DataFrame({
        "history": pd.cut(test_history, [-1, 20, 60, 10_000],
                          labels=["0-20 likes", "21-60 likes", "61+ likes"]),
        "target": pd.cut(popularity_of_target, [-1, 10, 50, 10_000],
                         labels=["0-10 fans", "11-50 fans", "51+ fans"]),
        "popularity": popular_scores["recall"],
        "item_based": item_scores["recall"],
    })
    for name in ["history", "target"]:
        table = groups.groupby(name, observed=True).agg(
            users=("popularity", "size"), popularity=("popularity", "mean"),
            item_based=("item_based", "mean"))
        table.to_csv(RESULTS / f"recall_by_{name}.csv", float_format="%.4f")
        print(f"\nRecall@10 by {name}\n{table.round(4)}")

    summary["different_movies_recommended"] = {
        name: len({c for u in test["userId"]
                   for c in recommend(model, full.user_row[u], full.seen)})
        for name, model in [("popularity", popular), ("item_based", item)]
    }

    (RESULTS / "test_results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n" + json.dumps(summary, indent=2))

    # 4. Chart
    figure, axis = plt.subplots(figsize=(6, 3.8))
    for offset, key, label, colour in [(-0.18, "popularity", "Popularity baseline", "#9aa5b1"),
                                       (0.18, "item_based", "Item-based", "#2563eb")]:
        values = [summary["recall@10"][key], summary["ndcg@10"][key]]
        bars = axis.bar([0 + offset, 1 + offset], values, 0.34, label=label, color=colour)
        axis.bar_label(bars, fmt="%.3f", padding=2)
    axis.set_xticks([0, 1], ["Recall@10", "NDCG@10"])
    axis.set_title(f"Test results ({len(test)} users)")
    axis.spines[["top", "right"]].set_visible(False)
    axis.margins(y=0.15)
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(RESULTS / "comparison.png", dpi=150)


if __name__ == "__main__":
    main()
