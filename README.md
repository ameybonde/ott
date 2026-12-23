# OTT recommender on the KION dataset (draft 1)

Recommends 10 titles per user from watch history, and builds home-screen rows from the same model.

## Data

Four CSV files, not included in this repository:

| File | Used for |
|---|---|
| `interactions.csv` | Training signal: user, item, last watch date, duration, watched percentage |
| `items_en.csv` | Titles, content type, genres, release year |
| `users_en.csv` | Age, income, sex, kids flag (ranker experiment only) |
| `sample_submission.csv` | Users to predict for, and the output format |

What shapes the design:

- About 5.48 million interactions, 13 March to 22 August 2021.
- History is thin. Before the last week, the median user has 2 items, 37% have 1 and 74% have 5 or fewer.
- The 100 most watched items take 40% of interactions.
- 33.6% of submission users have no history at all.
- 22.6% of users with interactions have no profile.

## Method

1. A watch counts as "liked" at 25% or more for films and 10% or more for series.
2. Item-to-item similarity from liked history: cosine on co-occurrence, shrinkage 10, 100 neighbours per item.
3. A user's liked items are weighted by recency (half-life 30 days).
4. Score = similarity (scaled to a maximum of 1) + popularity in the last 7 days (scaled to a maximum of 1).
5. Already watched items are removed. Users without liked history get recent popular items.

Tied scores are broken by item order, so results do not depend on the machine.

## Evaluation

Time-based split: train up to a cutoff date, test on the following 7 days. Only liked watches count as correct. "Existing" users have watch history before the cutoff.

| Metric (similarity + popularity) | Week after 8 August | Week after 15 August |
|---|---|---|
| MAP@10, existing users | 0.1242 | 0.1193 |
| MAP@10, new users | 0.2794 | 0.2489 |
| MAP@10, all users | 0.1708 | 0.1568 |
| Recall@10 | 0.3250 | 0.3080 |
| Catalogue coverage | 26.5% | 26.7% |

Popularity alone, for existing users, scored 0.1119 and 0.1072 on the same weeks.

### Ranker experiment

A LightGBM LambdaRank model was trained on one week and tested on the next, using a sample of 30,000 existing users.

| Method | MAP@10 |
|---|---|
| Similarity + popularity | 0.1189 |
| LightGBM ranker | 0.1226 |
| Perfect ranking of the same candidates | 0.4530 |

The ranker gained 3.1%, below the 5% set as the bar for the extra complexity, so it is not used. It relied mostly on the popularity and similarity features. Candidate recall was about 40%.

## Harness

`harness_dev.ipynb` does two things with a saved draft:

- Builds home-screen rows: Continue watching, Top picks, Because you watched, a genre row, Trending, Popular films and Popular series.
- Scores it on both test weeks, using copies trained only up to each cutoff.

A draft needs to provide `rank(user)`, `similar(item)`, `popular()` and its settings. On the home screen, titles that differ only by a tag such as `[4K]` are treated as the same work.

## Limitations

- 38.9% of submission users get an identical list.
- Only 4,848 of 15,963 items appear in the submission.
- Half-life, popularity weight, popularity window and liked thresholds were chosen on the week after 15 August. The thresholds are hand-picked, not optimised.
- Only two test weeks were used.
- Each user-item pair has only its last watch date, so the time split is approximate.
- The home-screen rows have not been evaluated offline. They were inspected for three users.
- There is no age or audience filtering, so children's titles can appear for any user.

## How to run

1. Put the four CSV files in a Google Drive folder.
2. Open `ott_d1.ipynb` in Google Colab, set `DATA` to that folder and run all cells. This writes `submission_v1.csv`, the serving model in `artifacts/draft1/` and two evaluation copies.
3. Open `harness_dev.ipynb`, set the same `DATA` path and run all cells.

### Demo app

`app.py` is a Streamlit app that shows the home-screen rows for a dataset user, or for a profile you create by picking and rating titles. It needs the data and the saved model on your computer:

```
app.py
ott_data/
  interactions.csv
  items_en.csv
  artifacts/draft1/     copied from Google Drive after step 2
```

```
pip install -r requirements.txt
streamlit run app.py
```

Profiles are stored locally in `ott_data/profiles.json`. Only the ranking method behind "Top picks for you" was evaluated offline.

The notebooks were tested with Python 3.13.18, pandas 2.2.3, numpy 2.4.6, scipy 1.16.3 and lightgbm 4.6.0.

## Next

- Improve candidate recall.
- Use watch percentage as a graded signal instead of a liked / not liked cutoff.
- Test a recurrent model on users with enough watch history.
