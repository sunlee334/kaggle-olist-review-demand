"""Compare the checked ReviewWindow model to actual pandas results.

Regenerate review_window_vectors.csv with the pinned Lake environment by
printing the header, then ReviewWindow.printVectors on vectors and generated.
A value of -1 denotes no returned row, including an invalid delay.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from study import WEEKS, features


def test_review_window_against_lean():
    cases = pd.read_csv(Path(__file__).with_name("review_window_vectors.csv"))
    assert len(cases) == 20 + 256
    # In category k the only review occurs at week k. An identity matrix
    # exercises every possible review time in a single call per delay.
    positions = range(len(WEEKS))
    index = pd.MultiIndex.from_product([positions, WEEKS], names=["category", "week"])
    panel = pd.DataFrame(0, index=index, columns=["orders", "comments", "stars", "low", "signal"])
    panel["reviews"] = np.eye(len(WEEKS), dtype=int).ravel()
    for delay, block in cases.groupby("delay"):
        if delay not in (0, 1):
            with pytest.raises(ValueError, match="delay"):
                features(panel, delay)
            assert block.observed.eq(-1).all()
            continue
        output = features(panel, delay)["review_count"]
        for case in block.itertuples():
            actual = output.get((case.event, WEEKS[case.target]), -1)
            assert actual == case.observed, case
