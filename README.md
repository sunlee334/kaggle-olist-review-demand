# Can customer reviews improve next week's order forecast?

**Adding sentiment scores did not reliably improve forecasts.** Across 15 product categories and 26 weeks on Olist, a Brazilian marketplace, forecast error was 20.575% using order history, review counts, and ratings. Adding a sentiment score for Portuguese review text raised the error to 20.618%.

[Notebook with results](research.ipynb) · [Model errors](results/metrics.csv) · [Weekly totals](results/weekly.csv) · [Kaggle dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)

![Forecast errors by model and 95% intervals for the change in error after adding sentiment under three scenarios](results/comparison.png)

## Which model would I use for inventory planning?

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

## Limitations and next experiment

Order volume dropped near the end of the dataset. [Sensitivity checks](results/stress.csv) gave the same interpretation when I excluded the final week or used blocks of 2, 4, 6, or 8 weeks. The intervals capture variation in the observed forecast errors. They exclude uncertainty about model selection.

The next experiment should separate delivery complaints from product evaluations and validate sentiment scores against human labels on an independent sample of Portuguese reviews. Tuning the dictionary on these 26 weeks would require a new evaluation period.

## Reproduce the results

On December 30, 2026, I cleared the saved outputs and ran [the notebook](research.ipynb) on a Kaggle CPU with Olist v2. The change in WAPE was +0.04372 percentage points, with a 95% block bootstrap interval of −0.01641 to +0.12585. All three values matched the local run to five decimal places.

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
- [study.py](study.py) defines the analysis and model comparisons. [reproduce.py](reproduce.py) regenerates the aggregate CSV files and chart. [build_notebook.py](build_notebook.py) combines the code and commentary in one notebook and runs every cell. The last digits may vary across operating systems and numerical libraries.
- The [review timing checks](checks/README.md) document the proof of the weekly cutoff, comparisons with the Python implementation, and commands to repeat the checks.

### Run on Kaggle

Use **Add Input** to attach the original dataset, import [research.ipynb](research.ipynb), and select **Run All**. The notebook runs on a CPU with internet access disabled.

## Data and license

Olist, [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), v2, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). This noncommercial study aligns orders and reviews by date and aggregates them by product category. The derived tables and chart carry the same CC BY-NC-SA 4.0 license.
