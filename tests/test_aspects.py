"""Synthetic examples of topic attribution and availability at forecast time."""
import pandas as pd
import pytest

import study


@pytest.mark.parametrize("text, expected", [
    ("Produto ótimo mas entrega péssima.", {"product": 1, "delivery": -1}),
    ("MATERIAL não é bom porém entrega rápida", {"product": -1, "delivery": 1}),
    ("Produto bom. Produto ruim. ENTREGA.", {"product": 0, "delivery": 0}),
    ("Entrega e produto excelentes!", {}),
    ("Péssimo! O produto. Sem atraso na entrega", {"product": 0, "delivery": 1}),
    ("PRODUTO e entrega bons, porém o frete foi ruim", {"delivery": -1}),
    ("Não recomendo", {}),
])
def test_topic_signals(text, expected):
    assert study.topic_signals(text) == expected


def sample(future="Produto ruim"):
    order_ids = ["one", "two", "three", "four", "later"]
    orders = pd.DataFrame({"order_id": order_ids, "order_purchase_timestamp": study.WEEKS[0]})
    items = pd.DataFrame({"order_id": order_ids, "product_id": 1})
    products = pd.DataFrame({"product_id": [1], "product_category_name": ["toys"]})
    reviews = pd.DataFrame({
        "order_id": order_ids, "review_id": order_ids,
        "review_answer_timestamp": [study.WEEKS[5] - pd.Timedelta(seconds=1)] * 4 + [study.WEEKS[5]],
        "review_score": 3, "review_comment_title": [None] * 5,
        "review_comment_message": ["Produto ótimo. Produto bom. Entrega atrasada",
                                   "Produto", "Obrigado", None, future],
    })
    return study.make_panel(orders, items, products, reviews)


@pytest.mark.parametrize("delay", [0, 1])
def test_topic_denominators_and_cutoff(delay):
    panel = sample()
    week = panel.loc[("toys", study.WEEKS[4])]
    assert week[["comments", "product", "delivery", "both", "opposed"]].tolist() == [3, 2, 1, 1, 1]
    assert week[["product_scored", "delivery_scored"]].tolist() == [1, 1]
    before = study.features(panel, delay).xs("toys")
    changed = study.features(sample("Entrega excelente"), delay).xs("toys")
    first = study.WEEKS[5 + delay]
    pd.testing.assert_frame_equal(before.loc[:first], changed.loc[:first])
    row = before.loc[first]
    assert row.product_rate == pytest.approx(2 / 3)
    assert row.delivery_rate == pytest.approx(1 / 3)
    assert row.product_polarity == 0.5
    assert row.delivery_polarity == -1
    assert before.loc[study.WEEKS[6 + delay], "product_polarity"] == 0
    assert changed.loc[study.WEEKS[6 + delay], "delivery_polarity"] == 0
    assert before.loc[study.WEEKS[9 + delay], "delivery_rate"] == 0
    assert before.loc[study.WEEKS[10 + delay], "product_polarity"] == 0
    assert len(before) == len(study.WEEKS) - 5


def test_topic_contrast_pairs_the_same_weeks():
    losses = pd.DataFrame({"actual": [10, 30] * 13, "mentions": [8] * 26,
                           "aspects": [7] * 26, "sentiment": [10] * 26})
    assert study.contrast(losses, model="aspects", reference="mentions") == pytest.approx([-5] * 3)
    assert study.contrast(losses, model="mentions", reference="sentiment") == pytest.approx([-10] * 3)
    assert study.contrast(losses, model="aspects", reference="sentiment") == pytest.approx([-15] * 3)


def test_rating_check_excludes_unmentioned_reviews_and_holdout_answers():
    answers = pd.DataFrame({
        "week": [study.WEEKS[0] - pd.Timedelta(weeks=1), study.WEEKS[0], study.WEEKS[1],
                 study.TEST_WEEKS[0] - pd.Timedelta(weeks=1), study.TEST_WEEKS[0]],
        "review_score": [1, 2, 4, 5, 1],
    })
    signs = pd.DataFrame({"product": [1, 1, None, 1, 1], "delivery": [None, -1, 0, None, -1]})
    table = study.topic_ratings(answers, signs).set_index(["topic", "polarity"])
    assert table.loc[("product", 1)].tolist() == [2, 3.5, 0.5]
    assert table.loc[("product", 0), "reviews"] == 0
    assert table.loc[("delivery", 0)].tolist() == [1, 4, 0]
    assert table.loc[("delivery", -1)].tolist() == [1, 2, 1]


def test_earlier_topic_losses_do_not_change_when_later_features_change():
    data = study.features(sample(), 0)
    data["product_rate"] = [i % 2 for i in range(len(data))]
    data["product_polarity"] = [i % 3 - 1 if i % 2 else 0 for i in range(len(data))]
    data["orders"] = 5 + 2 * data.product_rate + data.product_polarity
    before = study.backtest(data)
    assert list(before.week) == list(study.TEST_WEEKS)
    assert {"mentions", "aspects"} <= set(before.columns)
    data.loc[("toys", study.TEST_WEEKS[-1]), ["product_rate", "product_polarity"]] = [1, -1]
    after = study.backtest(data)
    pd.testing.assert_frame_equal(before.iloc[:-1], after.iloc[:-1])
    pd.testing.assert_series_equal(before.sentiment, after.sentiment)
    assert before.mentions.iloc[-1] != after.mentions.iloc[-1]
    assert before.aspects.iloc[-1] != after.aspects.iloc[-1]
