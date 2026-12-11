# Flu Type Forecast

**Video:** :https://www.youtube.com/watch?v=jORWWQi6ZaE

Hershey Jamla  
CS 506 Final Project, Fall 2026

Each flu season, one flu type ends up being the main one: A(H3N2), A(H1N1) or B. This project predicts, on **October 1**, which one will have the most positive lab tests in each of the 10 U.S. HHS regions for the whole season (October–May). It also tests how much the guess improves by **December 1**, and makes a real prediction for 2026-27.

**Final answer for 2026-27: H1N1 in all 10 regions**, using only data from before October 1, 2026. So far the CDC agrees: 99.3% of subtyped flu A this season is H1N1.

**Why it matters:** flu types hit people differently. H3N2 causes more hospitalizations, but people hospitalized with H1N1 or B are more likely to need the ICU or a ventilator ([CDC](https://www.cdc.gov/flu/spotlights/2023-2024/severe-illness-season.htm), [study](https://pmc.ncbi.nlm.nih.gov/articles/PMC10872935)). The vaccine already covers all three, so this isn't about picking a vaccine. Knowing what's coming helps hospitals plan beds, ICU staff and antivirals, and helps health departments push vaccines to the most at-risk groups early.

---

## How to build and run

Needs Python 3 and `make`. Works on macOS and Linux (tested with Python 3.13). On Windows, use WSL.

```bash
git clone https://github.com/hersheyja/flu-type-forecast.git
cd flu-type-forecast
make install   # installs pandas, numpy, scikit-learn, matplotlib
make           # clean-data -> features -> model -> plots (about 10 seconds)
```

| Command | What it does | Output |
|---|---|---|
| `make clean-data` | Cleans the raw CDC files | `data/processed/weekly.csv`, `region_season.csv` |
| `make features` | Builds the features | `data/processed/features.csv` |
| `make model` | Tests every model, prints results and this season's prediction | `data/processed/results.csv`, `predictions.csv`, `svm_c_results.csv`, `date_results.csv`, `this_season.csv` |
| `make plots` | Makes the charts | `figures/*.png` |
| `make test` | Runs the tests | prints `all tests passed` |

If it worked, the output includes:

```
region-seasons: 269
feature rows: 259
4         Linear SVM (balanced)     0.579  0.903    <- accuracy, top-2
```

**Tests:** `make test` runs `tests/test_pipeline.py`. It checks that seasons are dated right, that cleaning gives 269 region-seasons with no tiny seasons and the right winners, that features only use past seasons, and that the final model beats the baseline. GitHub Actions runs the same tests on every push (`.github/workflows/test.yml`).

---

## Data collection

**Source:** CDC FluView, WHO/NREVSS public health lab data by HHS region ([FluView Interactive](https://gis.cdc.gov/grasp/fluview/fluportaldashboard.html)). Each week, public health labs report how many flu tests came back positive and for which type/subtype.

It's the only free source I found with all three things I need: the **subtype** (H1N1 vs H3N2 vs B, not just "flu A"), split by **region**, going back to **1997–98** (28 seasons). The [Delphi Epidata API](https://cmu-delphi.github.io/delphi-epidata/) was my first plan, but its lab data only starts in 2015, which is too few seasons to train on.

| File in `data/raw/` | What it is |
|---|---|
| `ICL_NREVSS_Combined_prior_to_2015_16.csv` | 1997–2015, public health and clinical labs combined |
| `ICL_NREVSS_Public_Health_Labs.csv` | 2015–now, public health labs (the CDC split the data in 2015) |
| `ICL_NREVSS_Clinical_Labs.csv` | 2015–now, clinical labs. **Not used**: only flu A/B totals, no subtypes |

The files were downloaded from FluView (HHS Regions, WHO/NREVSS, all seasons) and are read directly by `src/clean.py`.

The 10 HHS regions ([HHS](https://www.hhs.gov/about/agencies/iea/regional-offices/index.html)):

| Region | States and territories |
|---|---|
| 1 | Connecticut, Maine, Massachusetts, New Hampshire, Rhode Island, Vermont |
| 2 | New Jersey, New York, Puerto Rico, U.S. Virgin Islands |
| 3 | Delaware, District of Columbia, Maryland, Pennsylvania, Virginia, West Virginia |
| 4 | Alabama, Florida, Georgia, Kentucky, Mississippi, North Carolina, South Carolina, Tennessee |
| 5 | Illinois, Indiana, Michigan, Minnesota, Ohio, Wisconsin |
| 6 | Arkansas, Louisiana, New Mexico, Oklahoma, Texas |
| 7 | Iowa, Kansas, Missouri, Nebraska |
| 8 | Colorado, Montana, North Dakota, South Dakota, Utah, Wyoming |
| 9 | Arizona, California, Hawaii, Nevada, U.S. Pacific territories |
| 10 | Alaska, Idaho, Oregon, Washington |

## Data cleaning

All in `src/clean.py`:

1. **Skip the note line** at the top of each CDC file.
2. **Missing values:** the CDC marks them `X`. They become 0, so a missing week adds no positive tests.
3. **Match the old and new columns:**
   - H1N1 = `A (2009 H1N1)` + `A (H1)` (the old pre-2009 strain)
   - H3N2 = `A (H3)`
   - B = `B` + `BVic` + `BYam` (the new file splits B by lineage)
   - Flu A that wasn't subtyped is left out, since it could be either.
4. **Remove duplicate weeks** (same region, year and week).
5. **Season** = week 40 to week 20 (about Oct–May), named by its start year (2015-16 → 2015). Only finished seasons are kept.
6. **Winner** = the flu with the most positive tests in that region-season.
7. **Drop seasons under 50 positive tests**, where the winner is basically random. This removes Region 10 before 2008 and 2020-21 (COVID, almost no flu).

Result: **269 region-seasons**.

![Which flu won each HHS region each season](figures/winner_by_region_season.png)

- H3N2 (orange) wins the most: 144 of 269. H1N1 won 77, B won 48.
- The winner changes often, so "same as last year" doesn't work well.
- Regions usually agree within a season (H1N1 won everywhere in 2009-10, the swine flu year). This shapes how I tested.

## Feature extraction

All in `src/features.py`. **Rule: only use what you'd know on October 1.** Anything from the season itself would be looking at the answer.

| Feature | Count | What it is |
|---|---|---|
| `prev_share_{flu}` | 3 | Each flu's share of positive tests last season, in this region |
| `nat_prev_share_{flu}` | 3 | Same, for the whole U.S. |
| `seasons_since_{flu}` | 3 | Seasons since each flu last won here (capped at 10) |
| `summer_share_{flu}` | 3 | Each flu's share over the summer (weeks 21–39), with +1/+3 smoothing so a summer with zero tests doesn't divide by 0 |
| `summer_log_total` | 1 | How much flu there was over the summer (log scale) |

**13 features, 259 rows** (each region's first season is dropped since it has no "last season").

The summer features matter most: without them, the balanced SVM drops from 57.9% to 34.4%, about a random guess.

## Modeling

All in `src/model.py`.

**Testing: leave one season out.** Hide one season, train on the other 26, guess every region in the hidden season, repeat for all 27. Not a random split, because regions in the same season look alike and the model would see the answer.

**Baselines:** always guess the most common flu (H3N2), and guess last season's winner.

**Models:**
- **Linear SVM** (`SVC(kernel="linear", C=0.1)`), with features scaled by `StandardScaler` first since SVM uses distance
- **Logistic regression**, to compare
- **Balanced linear SVM** (`class_weight="balanced"`), which counts every flu equally so it can't just guess H3N2

**Choosing C:** 0.1, 1 and 10 were about the same, so I kept 0.1, the simpler model.

| C | 0.01 | **0.1** | 1 | 10 |
|---|---|---|---|---|
| Accuracy | 53.7% | **58.3%** | 58.7% | 57.5% |

**Metrics:** accuracy, top-2 accuracy (is the real winner in the model's top two guesses), and accuracy per flu.

---

## Results

### Predicting on October 1

| Method | Accuracy | Top-2 |
|---|---|---|
| Always guess H3N2 | 52.1% | 81.5% |
| Same as last season | 31.7% | n/a |
| Linear SVM | 58.3% | 88.8% |
| Logistic regression | 58.7% | 90.3% |
| **Linear SVM (balanced)** | **57.9%** | **90.3%** |

![How often each method guessed the winning flu](figures/model_results.png)

All three models beat the best baseline by 6–7 points, and the real winner is in the top 2 about 90% of the time. "Same as last season" is worse than random (33%) because the winner changes so often.

### Why the balanced SVM is the final model

The normal SVM leaned on H3N2 (the most common winner), so flu B got ignored. Balancing fixed that without changing overall accuracy:

| Correct for | Linear SVM | Balanced SVM |
|---|---|---|
| H1N1 | 39% | 49% |
| H3N2 | 77% | 60% |
| B | **35%** | **67%** |
| Overall | 58.3% | 57.9% |

![Confusion matrices for the normal and balanced SVM](figures/confusion_matrix.png)

### Predicting later in the season

Same goal (the full-season winner), but guessing on a later date, with how much of each flu has shown up so far added as features:

| Prediction date | Balanced SVM | Guess whatever is winning so far |
|---|---|---|
| Oct 1 | 57.9% | n/a |
| Nov 1 | 67.6% | 67.2% |
| **Dec 1** | **76.4%** | **71.4%** |
| Jan 1 | 79.9% | 78.8% |
| Feb 1 | 83.0% | 87.3% |

![Accuracy by prediction date](figures/accuracy_by_date.png)

By **December 1** the model gets 76% and beats going with the current leader, while most of the season is still ahead. By February most of the season has happened, so the leader wins.

### Things I tried that didn't help

Each one was added to the balanced SVM and tested the same way (final model: 57.9% on Oct 1):

| Extra clue | Oct 1 accuracy | Verdict |
|---|---|---|
| Australia's flu season, from [WHO FluNet](https://www.who.int/tools/flunet) (their winter is our summer) | 49.4% | Worse |
| 5 Southern Hemisphere countries (Australia, New Zealand, Chile, Argentina, South Africa) | 49.4% | Worse |
| End of last season (weeks 8–20) | 58.7% | Same |
| 3-season average | 52.9% | Worse |
| 2 and 3 seasons ago | 61.4% | Helped this model only. Plain SVM fell to 55.2%, logistic regression to 56.4%, Dec 1 to 71.8% |
| Vaccine strain changed that year | no better | Tested in November |

Our own summer data beat the Southern Hemisphere data. "2 and 3 seasons ago" helped one model on one date and hurt everything else, which points to luck, not a real pattern. So I left all of these out instead of overfitting.

---

## This season (2026-27)

`make model` trains the balanced SVM on every past season and predicts the current one, using only data from before October 1, 2026.

**Prediction: H1N1 in all 10 regions** (second choice: H3N2). The main clue was the summer: 70% of positive tests in weeks 21–39 of 2026 were H1N1, even though H3N2 won last season.

So far it looks right. In the CDC report for the week ending November 28, 2026, 397 of 400 subtyped flu A viruses from public health labs (99.3%) were H1N1 ([CDC FluView, week 47](https://www.cdc.gov/fluview/surveillance/2026-week-47.html)). It can't be fully scored until the season ends in May.

## Limitations

- **Small data:** 259 region-seasons, and regions in the same season aren't independent.
- **One source:** only CDC public health lab data. Before 2015 it also includes clinical labs, so old and new counts aren't exactly the same.
- **Big regions:** a city or state could look different from its region.
- **Untyped flu A is ignored**, so some H1N1 and H3N2 cases are missing.
- **October 1 is hard:** there's very little signal before the season starts.

## How to contribute

1. Fork the repo and make a branch.
2. Run `make` to check everything still works.
3. Open a pull request explaining what you changed and why.

Ideas: add another data source (like hospital data), predict by state, or rerun each October with the newest season.
