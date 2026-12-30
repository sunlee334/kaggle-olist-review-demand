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
MENTIONS = MODELS["sentiment"] + ["product_rate", "delivery_rate"]
TOPIC_MODELS = {
    "mentions": MENTIONS,
    "aspects": MENTIONS + ["product_polarity", "delivery_polarity"],
}
TOPIC_PAIRS = [("mentions", "sentiment"), ("aspects", "mentions"), ("aspects", "sentiment")]
TOPIC_COUNTS = ["product", "delivery", "both", "opposed", "product_scored", "delivery_scored"]
TOPICS = {
    "product": set("produto produtos mercadoria mercadorias item itens material materiais acabamento".split()),
    "delivery": set("entrega entregas entregou entregaram entregue entregues frete envio prazo prazos "
                    "transportadora transporte correios".split()),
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


def fold(text):
    return unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()


def balance(folded):
    """Net lexical hits. Negation spans the next two words up to punctuation."""
    score = 0
    previous = []
    for token in re.findall(r"[a-z]+|[.,!?;:]", folded):
        if not token.isalpha():
            previous.clear()
            continue
        sign = int(token in POSITIVE) - int(token in NEGATIVE)
        if sign:
            score += -sign if {"nao", "nunca", "sem"}.intersection(previous) else sign
        previous = (previous + [token])[-2:]
    return score


def polarity(text):
    return float(np.sign(balance(fold(text))))


def topic_signals(text):
    """One sign per mentioned topic. A missing key means no unambiguous mention."""
    totals = {}
    for clause in re.split(r"[.,!?;:\n]+|\b(?:mas|porem|contudo|entretanto|todavia)\b", fold(text)):
        words = set(re.findall(r"[a-z]+", clause))
        found = [name for name, cues in TOPICS.items() if not cues.isdisjoint(words)]
        if len(found) == 1:
            topic = found[0]
            totals[topic] = totals.get(topic, 0) + balance(clause)
    return {topic: int(np.sign(value)) for topic, value in totals.items()}


def week_start(timestamp):
    return timestamp.dt.to_period("W-SUN").dt.start_time


def topic_ratings(answers, signs):
    """Compare topic scores with overall stars in the initial training window."""
    training = answers.week.between(WEEKS[0], TEST_WEEKS[0], inclusive="left")
    rows = []
    for topic in TOPICS:
        for sign in (-1, 0, 1):
            stars = answers.loc[training & signs[topic].eq(sign), "review_score"]
            rows.append([topic, sign, len(stars), stars.mean(), stars.le(2).mean()])
    return pd.DataFrame(rows, columns=["topic", "polarity", "reviews", "mean_stars", "low_share"])


def make_panel(orders, items, products, reviews, top=15, *, include_ratings=False):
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
    signs = pd.DataFrame(text.map(topic_signals).tolist(), index=answers.index,
                         columns=list(TOPICS), dtype=float)
    for topic in TOPICS:
        answers[topic] = signs[topic].notna()
        answers[f"{topic}_signal"] = signs[topic].fillna(0)
        answers[f"{topic}_scored"] = signs[topic].abs().eq(1)
    answers["both"] = signs.notna().all(axis=1)
    answers["opposed"] = (signs["product"] * signs["delivery"]).eq(-1)
    topic_sums = {k: (k, "sum") for k in TOPIC_COUNTS + ["product_signal", "delivery_signal"]}
    by_week = answers.groupby(["category", "week"]).agg(
        reviews=("review_score", "size"), comments=("comment", "sum"),
        stars=("review_score", "sum"), low=("low", "sum"),
        signal=("signal", "sum"), nonzero=("matched", "sum"), **topic_sums,
    )
    panel = orders_weekly.rename("orders").to_frame().join(by_week).fillna(0)
    return (panel, topic_ratings(answers, signs)) if include_ratings else panel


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
    if "product" in prior:
        for topic in TOPICS:
            x[f"{topic}_rate"] = prior[topic] / prior.comments.clip(lower=1)
            x[f"{topic}_polarity"] = prior[f"{topic}_signal"] / prior[topic].clip(lower=1)
    # Use the same burn-in for both review-delay scenarios.
    return x[x.index.get_level_values("week") >= WEEKS[5]].dropna()


def backtest(data, *, include_categories=False):
    """Refit weekly and optionally retain paired sales and aspects errors by category."""
    weeks = data.index.get_level_values("week")
    categories = data.index.get_level_values("category")
    dummies = pd.get_dummies(categories, dtype=float)
    models = MODELS | TOPIC_MODELS if "product_rate" in data else MODELS
    if include_categories and "aspects" not in models:
        raise ValueError("Category comparisons require topic features")
    designs = {k: np.column_stack([data[cols], dummies]) for k, cols in models.items()}
    target = data.orders.to_numpy()
    rows, details = [], []
    for week in TEST_WEEKS:
        train, test = weeks < week, weeks == week
        observed = target[test]
        errors = {"naive": np.abs(observed - data.mean4.to_numpy()[test])}
        for name, design in designs.items():
            model = make_pipeline(StandardScaler(), Ridge(alpha=10.0, solver="lsqr", tol=1e-12))
            model.fit(design[train], target[train])
            pred = model.predict(design[test]).clip(min=0)
            errors[name] = np.abs(observed - pred)
        rows.append(dict(week=week, actual=observed.sum(),
                         **{name: loss.sum() for name, loss in errors.items()}))
        if include_categories:
            details.append(pd.DataFrame({
                "week": week, "category": categories[test], "actual": observed,
                "sales": errors["sales"], "aspects": errors["aspects"],
            }))
    weekly = pd.DataFrame(rows)
    return (weekly, pd.concat(details, ignore_index=True)) if include_categories else weekly


def contrast(weekly, block=4, draws=5000, seed=20261230, *, model="sentiment", reference="rating"):
    """Change in WAPE points. Pair weeks and preserve all categories."""
    diff = (weekly[model] - weekly[reference]).to_numpy()
    actual = weekly.actual.to_numpy()
    runs = np.lib.stride_tricks.sliding_window_view(np.arange(len(weekly)), block)
    n_blocks = int(np.ceil(len(weekly) / block))
    rng = np.random.default_rng(seed)
    take = rng.choice(runs, size=(draws, n_blocks), axis=0).reshape(draws, -1)[:, :len(weekly)]
    ratios = 100 * diff[take].sum(axis=1) / actual[take].sum(axis=1)
    return [100 * diff.sum() / actual.sum(), *np.quantile(ratios, [0.025, 0.975])]


def category_scores(detail, delay):
    """Decompose the pooled WAPE change and omit each category from scoring only."""
    totals = detail.groupby("category", as_index=False)[["actual", "sales", "aspects"]].sum()
    diff = totals.aspects - totals.sales
    demand = totals.actual.sum()
    return pd.DataFrame({
        "delay_weeks": delay, "category": totals.category, "actual": totals.actual,
        "sales_wape": 100 * totals.sales / totals.actual,
        "aspects_wape": 100 * totals.aspects / totals.actual,
        "contribution_pp": 100 * diff / demand,
        "without_pp": 100 * (diff.sum() - diff) / (demand - totals.actual),
    })


def benchmark(weekly, delay):
    """Compare the full review model with order history on the same forecast weeks."""
    rows = []
    for sample, blocks in ((weekly, (2, 4, 6, 8)), (weekly.iloc[:-1], (4,))):
        demand = sample.actual.sum()
        sales = 100 * sample.sales.sum() / demand
        aspects = 100 * sample.aspects.sum() / demand
        better = (sample.aspects < sample.sales).sum()
        for block in blocks:
            change = contrast(sample, block=block, model="aspects", reference="sales")
            rows.append([delay, block, len(sample), sales, aspects, *change, better])
    return pd.DataFrame(rows, columns=[
        "delay_weeks", "block", "weeks", "sales_wape", "aspects_wape",
        "delta_pp", "low_pp", "high_pp", "better_weeks",
    ])


def run(data_dir, out_dir):
    """Load the four Olist tables and export only aggregated diagnostics and errors."""
    def read(table, columns, dates=None):
        path = data_dir / f"olist_{table}_dataset.csv"
        return pd.read_csv(path, usecols=columns.split(), parse_dates=dates)

    panel, ratings = make_panel(
        read("orders", "order_id order_purchase_timestamp", ["order_purchase_timestamp"]),
        read("order_items", "order_id product_id"),
        read("products", "product_id product_category_name"),
        read("order_reviews", "order_id review_id review_score review_comment_title "
             "review_comment_message review_answer_timestamp", ["review_answer_timestamp"]),
        include_ratings=True,
    )
    n_categories = panel.index.get_level_values("category").nunique()
    metrics, contrasts, weekly, topic_contrasts = [], [], [], []
    categories, benchmarks = [], []
    for delay in (0, 1):
        losses, detail = backtest(features(panel, delay), include_categories=True)
        weekly.append(losses.assign(delay_weeks=delay))
        categories.append(category_scores(detail, delay))
        benchmarks.append(benchmark(losses, delay))
        for model in ["naive", *MODELS]:
            error = losses[model].sum()
            metrics.append([delay, model, 100 * error / losses.actual.sum(),
                            error / (len(losses) * n_categories)])
        contrasts.append([delay, *contrast(losses)])
        for model, reference in TOPIC_PAIRS:
            wape = 100 * losses[model].sum() / losses.actual.sum()
            change = contrast(losses, model=model, reference=reference)
            topic_contrasts.append([delay, model, reference, wape, *change])
    weekly = pd.concat(weekly, ignore_index=True)
    totals = panel.groupby(level="category")[["orders", "reviews", "comments", "nonzero"]].sum()
    topics = panel.groupby(level="category")[["comments", *TOPIC_COUNTS]].sum()
    tables = {
        "weekly": weekly.drop(columns=list(TOPIC_MODELS)),
        "metrics": pd.DataFrame(metrics, columns=["delay_weeks", "model", "wape_pct", "mae"]),
        "contrasts": pd.DataFrame(contrasts, columns=["delay_weeks", "delta_pp", "low_pp", "high_pp"]),
        "coverage": totals.astype(int).reset_index(),
        "topic_coverage": topics.astype(int).reset_index(),
        "topic_ratings": ratings,
        "topic_weekly": weekly[["week", "delay_weeks", "actual", "sentiment", *TOPIC_MODELS]],
        "topic_contrasts": pd.DataFrame(topic_contrasts, columns=[
            "delay_weeks", "model", "reference", "wape_pct", "delta_pp", "low_pp", "high_pp"
        ]),
        "categories": pd.concat(categories, ignore_index=True),
        "benchmark": pd.concat(benchmarks, ignore_index=True),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out_dir / f"{name}.csv", index=False, float_format="%.8f")
    return tables
