# OTT Recommendation System on the KION dataset

Recommends 10 titles per user from watch history, and builds a full home screen from the same model. A GRU trained on each user's watch days improves MAP@10 by about 12.5% over an item-to-item similarity baseline, measured on two unseen weeks.

## Screenshots

**Predicted vs actual.** The model was trained only up to 15 August, then compared with what a person watched the week after. A green border marks a correct prediction. This person is a chosen example with 3 correct titles. Across 500 random people with 3 or more watch days, 37% had at least one correct title in the top 10.

![Predicted vs actual page: watch history, 10 predictions and what the person watched the week after](screenshots/predicted_vs_actual.png)

**Home screen** for a profile created in the app.

![Home screen with Continue watching, Top picks and similar titles](screenshots/home.png)

**Series page** with progress per episode and ratings.

![Series page with episode picker, minutes slider and rating buttons](screenshots/series.png)

## Results

Trained up to a cutoff date, tested on the following 7 days. "Existing" users have watch history before the cutoff.

| Metric | Draft 1, after 8 Aug | Draft 2, after 8 Aug | Draft 1, after 15 Aug | Draft 2, after 15 Aug |
|---|---|---|---|---|
| MAP@10, existing users | 0.1242 | **0.1397** | 0.1193 | **0.1345** |
| MAP@10, new users | 0.2794 | 0.2794 | 0.2489 | 0.2489 |
| MAP@10, all users | 0.1708 | **0.1816** | 0.1568 | **0.1676** |
| Recall@10 | 0.3250 | **0.3357** | 0.3080 | **0.3220** |
| Catalogue coverage | **26.4%** | 14.1% | **26.6%** | 15.2% |

Draft 1 is similarity plus popularity. Draft 2 is the GRU plus popularity. New users have no history, so both drafts show them the same popular titles.

Draft 2 is more accurate but recommends far fewer different titles. It can only recommend titles with at least 20 likes, about 5,000 of 15,963.

Gain over draft 1 after tuning draft 1's own settings:

| Watch dates in history | After 8 Aug | After 15 Aug |
|---|---|---|
| 1 | +4.1% | +4.0% |
| 2 | +5.8% | +6.7% |
| 3 or more | +15.1% | +15.1% |
| All existing users | +10.9% | +11.1% |

## Data

Four CSV files, not included in this repository:

| File | Used for |
|---|---|
| `interactions.csv` | User, item, last watch date, watched percentage, watch time (app only, to estimate runtimes) |
| `items_en.csv` | Titles, content type, genres, release year |
| `users_en.csv` | Age, income, sex, kids flag (draft 1 ranker and new-user experiments only) |
| `sample_submission.csv` | Users to predict for, and the output format (draft 1 only) |

About 5.48 million interactions from 13 March to 22 August 2021. History is thin: before the last week, the median user has 2 items and 37% have only 1.

A watch counts as "liked" at 25% or more for films and 10% or more for series. This definition is the same for every draft, so scores are comparable.

## Draft 2: GRU

1. Each user becomes a sequence of watch days, up to 15 days with 5 titles each. The data has dates but no times, so the order within a day is unknown and titles from the same day are averaged.
2. Each watch gets a value from 0 to 1: how far the user got compared with other viewers of the same title.
3. A 128-unit GRU reads the days in order and predicts the titles liked on the next watch day.
4. Final score = GRU probability (scaled to a maximum of 1) + 0.4 x popularity in the last 7 days.
5. Already watched titles are removed.

Settings were chosen on the week of 2 to 8 August and then frozen. The two test weeks were scored once with those settings, and training never looked at them.

## Draft 1: item-to-item similarity

Cosine similarity on co-liked titles (shrinkage 10, 100 neighbours), recent watches weighted more (half-life 30 days), plus last-7-day popularity. A LightGBM ranker on top gained 3.1%, below the 5% bar set for the extra complexity, so it was not used.

## What was tested and what it showed

Measured on the tuning week, 2 to 8 August.

| Experiment | Result | Decision |
|---|---|---|
| Watch percentage as a weight in draft 1, 12 variants | Best +0.35%, too small to matter | Not used |
| Penalise titles that people abandon | Up to 7.6% worse | Not used |
| Compare each watch with other viewers of the same title | +0.5% in draft 1 | Used as GRU input |
| Tune draft 1 popularity weight and half-life | +1.5% | Used as the stronger baseline |
| GRU without watch percentage | 1.0% to 1.4% lower | Watch percentage kept |
| LSTM instead of GRU | Level with GRU | GRU kept, fewer weights |
| 12 epochs instead of 8 | No better | 8 kept |
| Separate popular lists by age and sex for new users | Age 4.3% worse, sex +0.6% (within noise), both +0.5% (within noise) | Not used, so the app does not ask for them |

Penalising abandoned titles failed because low completion mostly reflects length: the most "abandoned" popular titles are long series.

## Harness

`harness_dev.ipynb` scores any draft and builds its home screen: Continue watching, Top picks, Because you watched, a genre row, Trending, Popular films and Popular series. A draft needs `rank(user)`, `similar(item)`, `popular()` and its settings. Draft 2 was added without changing the scoring or the home screen code.

In draft 2, "Top picks" uses the GRU. "Because you watched" still uses item-to-item similarity.

## Limitations

- Catalogue coverage fell by almost half with the GRU.
- Each user-item pair has only its last watch date, so rewatches are invisible and the time split is approximate.
- Draft 1's original settings were chosen on the week after 15 August, so its score there is slightly flattering. Draft 2 did not use that week.
- Only two test weeks, from one summer, and one training seed for the final scores.
- The home-screen rows other than Top picks were not evaluated offline.
- Profiles created in the app have no watch dates, so each liked title is treated as one day. This was not evaluated.
- The dataset has no runtimes or episode lists. The app estimates runtimes from watch time and watched percentage, and splits series into parts of about 45 minutes, so episode numbers are not real.
- There is no age or audience filtering, so children's titles can appear for any user and adult titles for children.

## Files

| File | Purpose |
|---|---|
| `ott_d1.ipynb` | Draft 1: analysis, baselines, similarity model |
| `ott_d2.ipynb` | Draft 2: watch percentage experiments, tuning, GRU data |
| `ott_d2_rnn.ipynb` | Draft 2: GRU training, LSTM comparison, final test |
| `gru_draft.py` | Runs the trained GRU with numpy only |
| `harness_dev.ipynb` | Scores the drafts and builds the home screen |
| `app.py` | Streamlit demo |

## How to run

The notebooks run in Google Colab. Put the CSV files and `gru_draft.py` in one Google Drive folder and set `DATA` to it in each notebook. Then run, in order:

1. `ott_d1.ipynb`
2. `ott_d2.ipynb`
3. `ott_d2_rnn.ipynb`, with a GPU
4. `harness_dev.ipynb`

### Demo app

The app has two views:

- **My profile:** create a profile, rate titles and set how much you watched, and get a home screen.
- **Predicted vs actual:** pick a random person from the dataset and compare what the model predicted with what they really watched the week after. It uses the models trained only up to 15 August, so nothing leaks.

Both views can switch between draft 1 and draft 2. "Continue watching" shows minutes for films and only the latest episode for series. The app needs the data and saved models on your computer:

```
app.py
gru_draft.py
ott_data/
  interactions.csv
  items_en.csv
  artifacts/
    draft1/                       
    draft1_eval_2021-08-15/
    draft2_gru/
    draft2_gru_eval_2021-08-15/
```

```
pip install -r requirements.txt
streamlit run app.py
```

Profiles are stored locally in `ott_data/profiles.json`. They have no password, so logging out only switches profiles.

Tested with Python 3.13 and TensorFlow 2.22.0.

## Credits

This project uses the MTS KION dataset, available at [github.com/irsafilo/KION_DATASET](https://github.com/irsafilo/KION_DATASET) ([paper](https://arxiv.org/abs/2209.00325)). Thank you to the authors for making it public.

```
@article{petrov2022mts,
  title={MTS Kion Implicit Contextualised Sequential Dataset for Movie Recommendation},
  author={Aleksandr Petrov, Ildar Safilo, Daria Tikhonovich and Dmitry Ignatov},
  year={2022},
  booktitle={Proceedings of the ACM RecSys CARS Workshop 2022, September 23d, 2022 Seattle, WA, USA}
}
```

This is a student project and is not affiliated with MTS or KION.
