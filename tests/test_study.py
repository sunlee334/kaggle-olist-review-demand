"""All inputs are invented, including their order and review identifiers."""
import pandas as pd
import pytest

from study import (
    TEST_WEEKS, WEEKS, backtest, contrast, features, make_panel, polarity,
)


def example():
    orders = pd.DataFrame({
        "order_id": ["a", "b", "mixed", "unclear", "later"],
        "order_purchase_timestamp": pd.to_datetime(
            ["2017-01-02", "2017-01-08", "2017-01-02", "2017-01-04", "2018-05-01"]
        ),
    })
    products = pd.DataFrame({
        "product_id": [1, 2, 3, 4], "product_category_name": ["cat", "cat", "dog", None],
    })
    items = pd.DataFrame({
        "order_id": ["a", "a", "a", "b", "mixed", "mixed", "unclear", "unclear", "later"],
        "product_id": [1, 1, 2, 1, 1, 3, 2, 4, 3],
    })
    reviews = pd.DataFrame({
        "order_id": ["a", "b", "mixed", "unclear", "later"],
        "review_id": list("abcde"),
        "review_score": [1, 5, 2, 3, 4],
        "review_answer_timestamp": pd.to_datetime(
            ["2017-02-05 23:59:59", "2017-02-06 00:00:00",
             "2017-01-26 08:00:00", "2017-01-26 08:00:00", "2018-05-04 09:00:00"]
        ),
        "review_comment_title": [None] * 5,
        "review_comment_message": ["péssimo", "bom", "ruim", "normal", "ótimo"],
    })
    return orders, items, products, reviews


def test_first_train_only_category_selection_and_zero_weeks():
    orders, items, products, reviews = example()
    added_ids = [f"future{i}" for i in range(10)]
    orders = pd.concat([orders, pd.DataFrame({
        "order_id": added_ids, "order_purchase_timestamp": TEST_WEEKS[0]
    })])
    items = pd.concat([items, pd.DataFrame({"order_id": added_ids, "product_id": 3})])
    panel = make_panel(orders, items, products, reviews, top=1)
    assert list(panel.index.unique("category")) == ["cat"]
    assert len(panel) == len(WEEKS)
    assert panel.orders.sum() == 4  # repeated items count only once
    assert panel.orders.iloc[1] == 0
    assert panel.reviews.sum() == 2  # mixed or partially unknown categories excluded


def test_later_answer_and_target_do_not_leak_into_monday():
    raw = example()
    base = features(make_panel(*raw), delay=0)
    cutoff = ("cat", pd.Timestamp("2017-02-06"))
    assert base.loc[cutoff, "review_count"] == 1
    assert base.loc[cutoff, "polarity"] == -1
    raw[3].loc[1, ["review_score", "review_comment_message"]] = [1, "ruim"]
    changed = features(make_panel(*raw), delay=0)
    pd.testing.assert_series_equal(base.loc[cutoff], changed.loc[cutoff])
    later = ("cat", pd.Timestamp("2017-02-13"))
    assert base.loc[later, "polarity"] != changed.loc[later, "polarity"]
    delayed = features(make_panel(*raw), delay=1)
    assert delayed.loc[later, "review_count"] == 1


def test_single_review_repeated_with_two_orders_is_not_double_counted():
    orders, items, products, reviews = example()
    reviews.loc[1, ["review_id", "review_answer_timestamp"]] = [
        "a", reviews.loc[0, "review_answer_timestamp"]
    ]
    assert make_panel(orders, items, products, reviews).reviews.sum() == 2


def test_negation_and_accent_handling():
    assert polarity("ÓTIMO!") > 0
    assert polarity("não é bom") < 0
    assert polarity("não é ruim") > 0
    assert polarity("não. bom") > 0
    assert polarity("entrega") == 0


def test_changing_later_orders_does_not_modify_earlier_predictions():
    panel = make_panel(*example())
    data = features(panel, delay=0)
    original = backtest(data)
    assert len(original) == 26
    data.loc[("cat", TEST_WEEKS[-1]), "orders"] = 999
    altered = backtest(data)
    pd.testing.assert_frame_equal(original.iloc[:-1], altered.iloc[:-1])
    assert original.actual.iloc[-1] != altered.actual.iloc[-1]


def test_block_contrast_uses_pooled_demand_and_paired_resampling():
    weeks = pd.DataFrame({"actual": [10, 30] * 13, "rating": [5] * 26, "sentiment": [3] * 26})
    assert contrast(weeks) == pytest.approx([-10, -10, -10])
    weeks["sentiment"] = weeks.rating
    assert contrast(weeks) == pytest.approx([0, 0, 0])


@pytest.mark.parametrize("delay", [0, 1])
def test_four_week_window_matches_direct_sum_on_all_valid_origins(delay):
    panel = make_panel(*example(), top=1)
    panel["reviews"] = range(len(WEEKS))
    panel["orders"] = range(len(WEEKS))
    actual = features(panel, delay).xs("cat")
    assert len(actual) == len(WEEKS) - 5
    for t, week in enumerate(WEEKS[5:], start=5):
        assert actual.loc[week, "review_count"] == sum(range(t - delay - 4, t - delay))
        assert actual.loc[week, "mean4"] == sum(range(t - 4, t)) / 4
        for lag in (1, 2, 3, 4):
            assert actual.loc[week, f"lag{lag}"] == t - lag


def test_reject_negative_review_delay():
    with pytest.raises(ValueError, match="delay"):
        features(make_panel(*example()), delay=-1)
