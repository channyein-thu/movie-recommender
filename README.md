# Movie Recommender: item-based filtering vs a popularity baseline

Does a personalized recommender beat simply suggesting the most popular movies?
This small project tests that question on the MovieLens `ml-latest-small` dataset
(610 users, 9,724 rated movies, 100,836 ratings).

## Result

Each user has one hidden movie. A model gets 10 guesses to find it.

| Model | Users where it was found | Recall@10 | NDCG@10 |
|---|---|---|---|
| Popularity baseline | 26 of 609 | 0.043 | 0.025 |
| Item-based filtering | 56 of 609 | **0.092** | **0.044** |

The gain in Recall@10 is 0.049 (95% bootstrap interval: 0.026 to 0.072).
Item-based filtering is better here, but it still misses the hidden movie for about 91% of users.

![Comparison chart](results/comparison.png)

## Method

1. A rating of 4 or more stars counts as "liked".
2. **Test set:** each user's latest liked movie is hidden. Only that user's ratings from *before* it are used for training.
3. **Validation set:** the same step is repeated inside the training data. It is used to choose settings, so the test set is used only once.
4. **Popularity baseline:** recommends the movies liked by the most users.
5. **Item-based filtering:** two movies are similar when many of the same users liked both (cosine similarity). A movie scores highly when it is similar to movies the user already liked.
6. Both models skip movies the user has already rated.

Chosen settings: 20 neighbours per movie, shrinkage 10.

## What I found

- **It helps most for users with few likes.** With 0-20 earlier likes, Recall@10 was 0.131, compared with 0.055 for users with 61 or more.
- **It fails on rare movies.** When the hidden movie had 10 or fewer fans, neither model ever found it (217 users).
- **It gives more variety.** It recommended 695 different movies across all users; the baseline recommended 114.

## Limits

- The dataset is small, and its authors describe it as a development dataset, not one for shared research results.
- Time is split for each user separately. Other users' later ratings can still be in the training data, so this is easier than predicting the real future.
- A recommendation counts as wrong unless it is the one hidden movie, even if the user would have enjoyed it.
- 16 hidden movies never appear in training, so no model here could learn about them.
- 20 neighbours was the smallest value tried, so a smaller value might work better.

## Run it

Needs Python 3.10 or newer. The data (about 1 MB) downloads on the first run.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python run_experiment.py   # full experiment, about 1 minute
python recommend.py 1      # recommendations for user 1
python -m pytest           # tests
```

## Files

| File | Purpose |
|---|---|
| `recommender/data.py` | Download and split the data |
| `recommender/models.py` | The two recommenders |
| `recommender/metrics.py` | Recall@10 and NDCG@10 |
| `recommender/evaluate.py` | Measure a model on held-out movies |
| `run_experiment.py` | Choose settings, test, save results |
| `recommend.py` | Show recommendations for one user |

## Credits

Data: F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context.
ACM Transactions on Interactive Intelligent Systems 5, 4: 19:1-19:19. https://doi.org/10.1145/2827872

Built with help from Claude Code, an AI coding assistant.
