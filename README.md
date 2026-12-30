# Can customer reviews improve next week's order forecast?

**I would use order history alone.** Across 15 product categories and 26 weeks on Olist, a Brazilian marketplace, its weighted absolute percentage error (WAPE) was 20.324%. Adding all review features raised it to 20.690%. The uncertainty interval allows for a gain or a loss.

[Notebook with results](research.ipynb) · [Order history vs. all reviews](results/benchmark.csv) · [Model errors](results/metrics.csv) · [Weekly totals](results/weekly.csv) · [Kaggle dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)

## Do reviews improve the forecast?

The full model adds review and comment counts, ratings, overall sentiment, topic mentions, and topic sentiment to the order model. Both models predict the same 390 category and week combinations. The following comparison measures the combined value of these inputs.

| Extra review delay | Order WAPE | Full WAPE | Change in points | 95% block interval | Weeks with lower error |
|---|---:|---:|---:|---:|---:|
| None | 20.324% | 20.690% | +0.366 | −0.192 to +0.820 | 12 of 26 |
| One week | 20.324% | 20.433% | +0.109 | −0.317 to +0.868 | 13 of 26 |

The [paired comparisons](results/benchmark.csv) use four-week blocks and 5,000 draws. All intervals still included zero when I used two, six, or eight weeks per block or omitted the final week. A lower error for the full model would give a negative change.

![Category contributions and error changes after removing one category. Only the delayed analysis changes sign when removing computer accessories or sports and leisure.](results/categories.png)

**How much does the category mix matter?** Computer accessories contributed +0.273 points to the pooled change. Health and beauty contributed −0.160. Each contribution divides the category's change in absolute error by the full count of 32,003 order and category pairs, then multiplies by 100.

The [category table](results/categories.csv) also shows what happens when one category leaves the evaluation. I removed its errors and orders while keeping the forecasts fixed. At the original cutoff, all 15 changes stayed positive, ranging from +0.102 to +0.608 points. With a one-week delay, excluding computer accessories or sports and leisure reversed the sign.

The same weeks informed earlier comparisons. This exploratory analysis supports keeping order history as the benchmark. The [study plan](openspec/changes/archive/2026-12-30-benchmark-review-forecasts/design.md) describes the decision criterion. A new period with observed review publication times would test whether the result holds.

## How much does overall sentiment add after ratings?

Forecast error was 20.575% using order history, review counts, and ratings. Adding a sentiment score for Portuguese review text raised the error to 20.618%.

![Forecast errors by model and 95% intervals for the change in error after adding sentiment under three scenarios](results/comparison.png)

### Which model would I use for inventory planning?

I would keep the regression model that uses order history alone. Its weighted absolute percentage error (WAPE) was 20.324%, compared with 23.402% for a four-week moving average.

To isolate the value of sentiment, I compared two regressions that both used order history, review counts, and ratings. Only the second included sentiment. The table reports the difference in WAPE in percentage points. A negative change means a better forecast.

| Evaluation | Change in WAPE | 95% bootstrap interval |
|---|---:|---:|
| Primary analysis | +0.0437 | −0.0164 to +0.1258 |
| Delay reviews by one more week | +0.0072 | −0.0597 to +0.0874 |
| Exclude the final week | +0.0484 | −0.0221 to +0.1272 |

All three intervals include zero. The short evaluation period and the limited vocabulary of the sentiment dictionary restrict what we can infer about other models or markets.

## Study design

1. **Count orders by week.** The data cover 86 weeks from January 2, 2017, through August 26, 2018. I fixed the 15 categories with the most orders in the initial training period. Each order counted once per category, even if it contained several items in that category. I kept weeks with zero orders and counted purchases regardless of their eventual delivery status.
2. **Align reviews with the forecast date.** I used reviews only when I could assign the order to a single category. Each forecast included only reviews with a response timestamp before the forecast date. The dataset lacks publication times, so I also tested a one-week delay. The first five weeks supplied the history for the model inputs.
3. **Score the text.** I normalized titles and comments, then used positive and negative words and negation rules to assign −1, 0, or +1. Of [74,733 reviews](results/coverage.csv), 31,765 contained text and 19,719 received a nonzero score. A zero can mean that the dictionary found no matches or that opposing terms canceled out.
4. **Forecast one week ahead.** Each Monday, I refit the scaler and ridge regression using past observations. Each regression included category indicators, the previous four weekly order counts, and their mean. I added review counts, ratings, and sentiment in turn. The 26 weeks starting February 26, 2018, yielded 390 forecasts covering 32,003 order and category pairs.
5. **Estimate uncertainty.** WAPE equals the sum of absolute errors divided by total observed orders, expressed as a percentage. I resampled weekly differences in absolute error and weekly order totals together in four-week blocks. The 95% interval uses the 2.5th and 97.5th percentiles of the WAPE differences across 5,000 draws. This approach keeps categories together within each week.

## What if a customer loves the product but dislikes the delivery?

For the invented review *Produto ótimo mas entrega péssima*, the overall score is zero. The topic rules give the product +1 and delivery −1. In the 26 evaluation weeks, adding separate scores improved 13 weekly forecasts and changed pooled WAPE by **+0.0073 percentage points** after accounting for mention rates.

![In training, higher product and delivery scores coincided with higher overall stars. In evaluation, weekly forecast error fell in 13 of 26 weeks.](results/topics.png)

The dictionary splits comments into clauses at punctuation and contrast words. A clause with cues for both topics stays unassigned. Each topic gets at most one sign per review. Its value is the sign of the net lexical count across eligible clauses. The distinction between topic identification and polarity follows [Pontiki et al.](https://aclanthology.org/S14-2004/).

Of [31,765 comments](results/topic_coverage.csv), the rules detected product mentions in 10,663 and delivery mentions in 8,079. Both appeared in 2,668 comments. Only 53 received opposite nonzero signs. These are detections by a limited dictionary. The true prevalence of mixed opinions is unknown.

In the [initial training period](results/topic_ratings.csv), reviews with negative and positive product scores averaged 1.84 and 4.55 stars. Delivery scores gave averages of 2.68 and 4.66 stars. These ratings describe the full experience and cannot validate a specific topic label.

### Forecast comparisons

Each row adds two topic polarity scores to an otherwise identical model with both topic mention rates, overall sentiment, ratings, review counts, and orders. The unit for changes and intervals is percentage points.

| Extra delay | WAPE with mentions | WAPE with topic scores | Change | Pointwise 95% block interval |
|---|---:|---:|---:|---:|
| None | 20.6827% | 20.6900% | +0.0073 | −0.0395 to +0.0495 |
| One week | 20.4485% | 20.4328% | −0.0157 | −0.0496 to +0.0163 |

The estimated change reverses direction when reviews arrive a week later. Both intervals include zero. The [six exploratory contrasts](results/topic_contrasts.csv) separate mention frequency from sentiment. The [weekly errors](results/topic_weekly.csv) use the same forecast origins as the original study. Each bootstrap draw keeps the models paired and preserves all categories within a week. This [moving block approach](https://doi.org/10.1214/aos/1176347265) gives individual intervals.

## Limitations and next experiment

Order volume dropped near the end of the dataset. [Sensitivity checks](results/stress.csv) gave the same interpretation when I excluded the final week or used blocks of 2, 4, 6, or 8 weeks. The intervals capture variation in the observed forecast errors. They exclude uncertainty about model selection.

A next experiment should use independent Portuguese annotations to check both missed topics and polarity errors, especially when a clause has multiple subjects. Tuning the dictionary on these 26 weeks would require a new evaluation period.

## Reproduce the results

On December 30, 2026, I cleared the saved outputs and ran [the notebook](research.ipynb) on a Kaggle CPU with Olist v2. The change in WAPE was +0.04372 percentage points, with a 95% block bootstrap interval of −0.01641 to +0.12585. All three values matched the local run to five decimal places.

I ran the expanded notebook on a Kaggle CPU with the same data. Adding topic scores changed WAPE by +0.00734 percentage points with the original cutoff and −0.01573 points with an extra week of delay. Both pairs of model errors, both differences, and all four interval bounds matched the local [forecast comparisons](results/topic_contrasts.csv) to five decimal places.

The third Kaggle CPU run reproduced the full model comparison. The WAPE changes were +0.36630 points at the original cutoff and +0.10908 with the additional week. Both changes, the four interval bounds, and the ranges after excluding one category matched [the local estimates](results/benchmark.csv) and [category results](results/categories.csv) to five decimal places.

### Run locally

Install Python 3.12 and `curl`. Run these commands from the [repository root](https://github.com/sunlee334/kaggle-olist-review-demand).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q -W error
python reproduce.py
python build_notebook.py
```

- [inputs.py](inputs.py) reads only the required files from the public Kaggle archive `olistbr/brazilian-ecommerce` v2 and verifies their SHA-256 checksums. If you already have the original ZIP, place it at `data/raw.zip`. Git excludes the raw archive and individual records.
- [study.py](study.py) defines the analysis and model comparisons. [reproduce.py](reproduce.py) regenerates the aggregate CSV files and all three charts. [build_notebook.py](build_notebook.py) combines the code and commentary in one notebook and runs every cell. The last digits may vary across operating systems and numerical libraries.
- The [review timing checks](checks/README.md) document the proof of the weekly cutoff, comparisons with the Python implementation, and commands to repeat the checks.

### Run on Kaggle

Use **Add Input** to attach the original dataset, import [research.ipynb](research.ipynb), and select **Run All**. The notebook runs on a CPU with internet access disabled.

## Data and license

Olist, [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), v2, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). This noncommercial study aligns orders and reviews by date and aggregates them by product category. The derived tables and charts carry the same CC BY-NC-SA 4.0 license.
