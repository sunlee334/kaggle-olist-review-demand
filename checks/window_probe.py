"""Report whether a synthetic single review is available at each forecast origin."""
import json
import sys
import pandas as pd
from study import WEEKS, features


def observe(target, delay, event):
    idx = pd.MultiIndex.from_product([["sample"], WEEKS], names=["category", "week"])
    panel = pd.DataFrame(0, index=idx, columns=["orders", "reviews", "comments", "stars", "low", "signal"])
    panel.loc[("sample", WEEKS[event]), "reviews"] = 1
    return int(features(panel, delay).loc[("sample", WEEKS[target]), "review_count"])


if __name__ == "__main__":
    print(json.dumps({k: observe(*v) for k, v in json.load(sys.stdin).items()}))
