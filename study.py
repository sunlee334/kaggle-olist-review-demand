"""One-week-ahead demand from order history, ratings and Portuguese reviews."""

import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Stop before the incomplete tail in September. Dates label Monday 00:00.
WEEKS = pd.date_range("2017-01-02", "2018-08-20", freq="W-MON", name="week")
TEST_WEEKS = WEEKS[-26:]
SALES = ["lag1", "lag2", "lag3", "lag4", "mean4"]
VOLUME = SALES + ["review_count", "comment_count"]
RATING = VOLUME + ["mean_rating", "low_share"]
MODELS = {
    "sales": SALES,
    "volume": VOLUME,
    "rating": RATING,
    "sentiment": RATING + ["polarity"],
}

# Fixed exploratory word list, not a trained sentiment classifier.
POSITIVE = set("""
bom boa bons boas otimo otima otimos otimas excelente excelentes maravilhoso
maravilhosa perfeito perfeita perfeitos perfeitas satisfeito satisfeita
gostei adorei amei recomendo feliz parabens rapido rapida qualidade
""".split())
NEGATIVE = set("""
ruim ruins pessimo pessima pessimos pessimas horrivel decepcionado decepcionada
decepcao defeito defeituoso defeituosa quebrado quebrada danificado danificada
insatisfeito insatisfeita atrasado atrasada atraso atrasou demora demorou
reclamacao problema problemas faltando errado errada cancelado cancelada
""".split())


def polarity(text):
    """Net lexical hits. Negation spans the next two words up to punctuation."""
    folded = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    scores = []
    previous = []
    for token in re.findall(r"[a-z]+|[.,!?;:]", folded):
        if not token.isalpha():
            previous.clear()
            continue
        sign = int(token in POSITIVE) - int(token in NEGATIVE)
        if sign:
            scores.append(-sign if {"nao", "nunca", "sem"}.intersection(previous) else sign)
        previous = (previous + [token])[-2:]
    return float(np.sign(sum(scores)))


def week_start(timestamp):
    return timestamp.dt.to_period("W-SUN").dt.start_time


def make_panel(orders, items, products, reviews, top=15):
    """Count distinct order/category pairs. Attribute reviews only when unambiguous."""
    pairs = (items.merge(products, on="product_id", how="left", validate="m:1")
             .rename(columns={"product_category_name": "category"})
             [["order_id", "category"]].drop_duplicates())
    pairs["single"] = ~pairs.order_id.duplicated(keep=False)
    pairs = pairs.dropna(subset=["category"]).merge(orders, on="order_id", validate="m:1")
    pairs["week"] = week_start(pairs.order_purchase_timestamp)
    train = pairs[pairs.week.between(WEEKS[0], TEST_WEEKS[0], inclusive="left")]
    categories = train.groupby("category").size().nlargest(top).index
    pairs = pairs[pairs.category.isin(categories)]
    index = pd.MultiIndex.from_product([categories, WEEKS], names=["category", "week"])
    orders_weekly = pairs.groupby(["category", "week"]).size().reindex(index, fill_value=0)

    answers = reviews.merge(pairs[pairs.single], on="order_id", validate="m:1")
    answers = answers[answers.review_answer_timestamp >= answers.order_purchase_timestamp]
    answers = answers.drop_duplicates(["review_id", "category", "review_answer_timestamp"]).copy()
    answers["week"] = week_start(answers.review_answer_timestamp)
    text = answers.review_comment_title.fillna("") + ". " + answers.review_comment_message.fillna("")
    answers["comment"] = text.str.contains(r"\w")
    answers["signal"] = text.map(polarity)
    answers["matched"] = answers.signal.ne(0)
    answers["low"] = answers.review_score.le(2)
    by_week = answers.groupby(["category", "week"]).agg(
        reviews=("review_score", "size"), comments=("comment", "sum"),
        stars=("review_score", "sum"), low=("low", "sum"),
        signal=("signal", "sum"), nonzero=("matched", "sum"),
    )
    return orders_weekly.rename("orders").to_frame().join(by_week).fillna(0)


def features(panel, delay):
    """Features for Monday t only use data through the preceding Sunday."""
    if delay not in (0, 1):
        raise ValueError("Review delay must be zero or one week")
    x = panel[["orders"]].copy()
    for lag in (1, 2, 3, 4):
        x[f"lag{lag}"] = panel.orders.groupby(level="category").shift(lag)
    x["mean4"] = x[["lag1", "lag2", "lag3", "lag4"]].mean(axis=1)
    reviews = panel.drop(columns="orders").groupby(level="category").shift(1 + delay)
    prior = reviews.groupby(level="category", sort=False).rolling(4).sum().droplevel(0)
    x["review_count"] = prior.reviews
    x["comment_count"] = prior.comments
    x["mean_rating"] = prior.stars / prior.reviews.clip(lower=1)
    x["low_share"] = prior.low / prior.reviews.clip(lower=1)
    x["polarity"] = prior.signal / prior.comments.clip(lower=1)
    # Use the same burn-in for both review-delay scenarios.
    return x[x.index.get_level_values("week") >= WEEKS[5]].dropna()


def backtest(data):
    """Refit pooled category regressions each week, preserving paired weekly losses."""
    weeks = data.index.get_level_values("week")
    dummies = pd.get_dummies(data.index.get_level_values("category"), dtype=float)
    designs = {k: np.column_stack([data[cols], dummies]) for k, cols in MODELS.items()}
    target = data.orders.to_numpy()
    rows = []
    for week in TEST_WEEKS:
        train, test = weeks < week, weeks == week
        observed = target[test]
        row = dict(week=week, actual=observed.sum(),
                   naive=np.abs(observed - data.mean4.to_numpy()[test]).sum())
        for name, design in designs.items():
            model = make_pipeline(StandardScaler(), Ridge(alpha=10.0, solver="lsqr", tol=1e-12))
            model.fit(design[train], target[train])
            pred = model.predict(design[test]).clip(min=0)
            row[name] = np.abs(observed - pred).sum()
        rows.append(row)
    return pd.DataFrame(rows)


def contrast(weekly, block=4, draws=5000, seed=20261230):
    """Sentiment minus rating in WAPE points. Pair weeks and preserve all categories."""
    diff = (weekly.sentiment - weekly.rating).to_numpy()
    actual = weekly.actual.to_numpy()
    runs = np.lib.stride_tricks.sliding_window_view(np.arange(len(weekly)), block)
    n_blocks = int(np.ceil(len(weekly) / block))
    rng = np.random.default_rng(seed)
    take = rng.choice(runs, size=(draws, n_blocks), axis=0).reshape(draws, -1)[:, :len(weekly)]
    ratios = 100 * diff[take].sum(axis=1) / actual[take].sum(axis=1)
    return [100 * diff.sum() / actual.sum(), *np.quantile(ratios, [0.025, 0.975])]


def run(data_dir, out_dir):
    """Load the four Olist tables and export only aggregated diagnostics and errors."""
    def read(table, columns, dates=None):
        path = data_dir / f"olist_{table}_dataset.csv"
        return pd.read_csv(path, usecols=columns.split(), parse_dates=dates)

    panel = make_panel(
        read("orders", "order_id order_purchase_timestamp", ["order_purchase_timestamp"]),
        read("order_items", "order_id product_id"),
        read("products", "product_id product_category_name"),
        read("order_reviews", "order_id review_id review_score review_comment_title "
             "review_comment_message review_answer_timestamp", ["review_answer_timestamp"]),
    )
    n_categories = panel.index.get_level_values("category").nunique()
    metrics, contrasts, weekly = [], [], []
    for delay in (0, 1):
        losses = backtest(features(panel, delay))
        weekly.append(losses.assign(delay_weeks=delay))
        for model in ["naive", *MODELS]:
            error = losses[model].sum()
            metrics.append([delay, model, 100 * error / losses.actual.sum(),
                            error / (len(losses) * n_categories)])
        contrasts.append([delay, *contrast(losses)])
    totals = panel.groupby(level="category")[["orders", "reviews", "comments", "nonzero"]].sum()
    tables = {
        "weekly": pd.concat(weekly, ignore_index=True),
        "metrics": pd.DataFrame(metrics, columns=["delay_weeks", "model", "wape_pct", "mae"]),
        "contrasts": pd.DataFrame(contrasts, columns=["delay_weeks", "delta_pp", "low_pp", "high_pp"]),
        "coverage": totals.astype(int).reset_index(),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out_dir / f"{name}.csv", index=False, float_format="%.8f")
    return tables
