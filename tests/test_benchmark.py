"""Paired forecasts and scoring on synthetic category weeks."""
import numpy as np
import pandas as pd
import pytest

import study


def panel():
    index = pd.MultiIndex.from_product(
        [["toys", "books", "shoes"], study.WEEKS], names=["category", "week"]
    )
    i = np.arange(len(index))
    return pd.DataFrame({
        "orders": 3 + i % 9 + 10 * (i // len(study.WEEKS)),
        "reviews": 1, "comments": 1, "stars": 1 + i % 5, "low": i % 5 < 2,
        "signal": i % 3 - 1, "product": 1, "product_signal": i % 3 - 1,
        "delivery": 0, "delivery_signal": 0,
    }, index=index)


def test_paired_category_errors_match_weekly_totals_and_sales_across_delays():
    data = panel()
    features = study.features(data, 0)
    weekly, detail = study.backtest(features, include_categories=True)
    pd.testing.assert_frame_equal(weekly, study.backtest(features))
    assert not detail.duplicated(["week", "category"]).any()
    assert len(detail) == 3 * len(study.TEST_WEEKS)
    observed = detail.set_index(["category", "week"]).actual
    pd.testing.assert_series_equal(observed, data.orders.loc[observed.index].rename("actual"))
    columns = ["actual", "sales", "aspects"]
    pd.testing.assert_frame_equal(detail.groupby("week")[columns].sum(),
                                  weekly.set_index("week")[columns])
    _, delayed = study.backtest(study.features(data, 1), include_categories=True)
    pd.testing.assert_frame_equal(detail.drop(columns="aspects"), delayed.drop(columns="aspects"))
    assert not detail.aspects.equals(delayed.aspects)


def test_later_orders_and_reviews_cannot_change_earlier_category_losses():
    data = panel()
    _, before = study.backtest(study.features(data, 0), include_categories=True)
    later = study.TEST_WEEKS[-2]
    data.loc[("books", later), ["orders", "stars", "low", "signal", "product_signal"]] = [999, 5, False, -1, -1]
    _, after = study.backtest(study.features(data, 0), include_categories=True)
    pd.testing.assert_frame_equal(before[before.week < later], after[after.week < later])
    assert not before.actual.equals(after.actual)


def test_category_contributions_and_direct_omission_use_pooled_demand():
    detail = pd.DataFrame({
        "week": [1, 2] * 3, "category": ["toys", "toys", "books", "books", "shoes", "shoes"],
        "actual": [1, 4, 7, 8, 10, 20], "sales": [2, 1, 1, 4, 3, 5], "aspects": [1, 1, 2, 5, 3, 2],
    })
    scores = study.category_scores(detail, 1)
    assert scores.contribution_pp.sum() == pytest.approx(-4)
    assert scores.delay_weeks.eq(1).all()
    for row in scores.itertuples():
        own = detail[detail.category == row.category]
        rest = detail[detail.category != row.category]
        assert row.actual == own.actual.sum()
        assert row.sales_wape == pytest.approx(100 * own.sales.sum() / row.actual)
        assert row.aspects_wape == pytest.approx(100 * own.aspects.sum() / row.actual)
        assert row.contribution_pp == pytest.approx(100 * (own.aspects - own.sales).sum() / 50)
        assert row.without_pp == pytest.approx(100 * (rest.aspects - rest.sales).sum() / rest.actual.sum())


def test_benchmark_pairs_weeks_and_omits_only_the_last_week():
    weekly = pd.DataFrame({"actual": [10, 30] * 13, "sales": [4, 10] * 13, "aspects": [3, 7] * 13})
    weekly.loc[25, "aspects"] = 4
    scores = study.benchmark(weekly, 0)
    assert list(zip(scores.block, scores.weeks)) == [(2, 26), (4, 26), (6, 26), (8, 26), (4, 25)]
    for row in scores.itertuples():
        sample = weekly.iloc[:row.weeks]
        assert row.delay_weeks == 0
        assert row.better_weeks == row.weeks
        assert row.sales_wape == pytest.approx(100 * sample.sales.sum() / sample.actual.sum())
        assert row.aspects_wape == pytest.approx(100 * sample.aspects.sum() / sample.actual.sum())
        assert row.delta_pp == pytest.approx(row.aspects_wape - row.sales_wape)
        expected = study.contrast(sample, block=row.block, model="aspects", reference="sales")
        assert [row.delta_pp, row.low_pp, row.high_pp] == pytest.approx(expected)
    assert scores.iloc[-1][["delta_pp", "low_pp", "high_pp"]].tolist() == pytest.approx([-10] * 3)


def test_ties_do_not_count_as_better_weeks():
    weekly = pd.DataFrame({"actual": [10, 30] * 13, "sales": [4, 10] * 13, "aspects": [4, 10] * 13})
    scores = study.benchmark(weekly, 1)
    assert scores[["delta_pp", "low_pp", "high_pp", "better_weeks"]].eq(0).all().all()
