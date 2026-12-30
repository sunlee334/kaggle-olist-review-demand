"""Render the pre-specified contrasts and their uncertainty."""
import matplotlib.pyplot as plt
import pandas as pd
from study import contrast


def stress_checks(tables):
    """Exploratory checks keep the forecasts fixed and vary inference or the last week."""
    w = tables["weekly"].query("delay_weeks == 0")
    rows = []
    for omit in (False, True):
        data = w.iloc[:-1] if omit else w
        for block in (2, 4, 6, 8):
            rows.append([omit, block, *contrast(data, block=block)])
    return pd.DataFrame(rows, columns=["omit_last", "block", "delta_pp", "low_pp", "high_pp"])


def comparison(tables, stress):
    metrics = tables["metrics"].query("delay_weeks == 0").set_index("model")
    lines = ["naive", "sales", "volume", "rating", "sentiment"]
    vals = metrics.loc[lines, "wape_pct"].to_numpy()
    groups = ["4-week average", "Order history", "+ review volume", "+ ratings", "+ sentiment"]
    tags = ["Text vs ratings", "1-week delay", "Omit last week"]
    intervals = tables["contrasts"][["delta_pp", "low_pp", "high_pp"]].values.tolist()
    intervals.append(stress.query("omit_last and block == 4").iloc[0, -3:].to_list())
    title = "Does review sentiment improve the forecast?"
    note = "OLIST    /    15 product categories    /    26 weekly forecasts    /    February–August 2018"
    left_title, right_title = "Forecast error  ·  WAPE (%)", "Change in WAPE  ·  percentage points"
    lrange, rrange = (19.9, 24.4), (-.105, .195)
    left_ticks, right_ticks = [20, 21, 22, 23, 24], [-.1, -.05, 0, .05, .1, .15]
    bottom = "Lower is better. Each interval measures the change from adding text to order history, review volume and ratings."
    suffix = "95% paired moving-block intervals  /  four-week blocks  /  5,000 draws"
    lfmt = lambda n: f"{n:.2f}"
    ink, muted, accent, grid = "#102d40", "#536979", "#006f69", "#dbe6e8"
    fig = plt.figure(figsize=(12, 5.45), facecolor="#fcfdfc")
    ax = fig.add_axes([.173, .236, .265, .46])
    bx = fig.add_axes([.685, .236, .275, .46])
    fig.text(.035, .91, title, size=22, weight="bold", color=ink)
    fig.text(.035, .832, note, size=10.5, color=muted)
    fig.text(.035, .733, left_title, size=12, color=ink, weight="bold")
    fig.text(.499, .733, right_title, size=12, color=ink, weight="bold")
    for a, labels, limits, ticks in [(ax, groups, lrange, left_ticks), (bx, tags, rrange, right_ticks)]:
        a.set_facecolor("none")
        a.set_xlim(*limits)
        a.set_ylim(len(labels) - .45, -.7)
        a.set_yticks(range(len(labels)), labels)
        a.set_xticks(ticks)
        a.tick_params(length=0, colors=muted, labelsize=9, pad=7)
        a.tick_params(axis="y", colors=ink, labelsize=10)
        a.spines[:].set_visible(False)
        a.grid(axis="x", color=grid, lw=.8)
        a.set_axisbelow(True)
    for j, val in enumerate(vals):
        col = accent if j == len(vals) - 1 else muted
        ax.scatter(val, j, color=col, s=80)
        ax.annotate(lfmt(val), (val, j), xytext=(11, -4), textcoords="offset points",
                    color=col, weight="bold", fontsize=10)
    bx.axvline(0, color=ink, lw=1, ls="--")
    for j, (val, lo, hi) in enumerate(intervals):
        col = accent if j == 0 else muted
        bx.hlines(j, lo, hi, color=col, lw=2.4)
        bx.vlines([lo, hi], j - .075, j + .075, color=col, lw=1.4)
        bx.scatter(val, j, s=65, color=col, zorder=4, edgecolors="white")
        bx.annotate(f"{val:+.3f}  [{lo:+.3f}, {hi:+.3f}]", (.51, j),
                    xycoords=("axes fraction", "data"), xytext=(0, 11),
                    textcoords="offset points", ha="center", color=col,
                    weight="bold" if j == 0 else "normal", fontsize=9.5,
                    bbox=dict(facecolor="#fcfdfc", edgecolor="none", pad=1))
    fig.text(.035, .099, bottom, size=10.5, color=ink)
    fig.text(.035, .039, suffix, size=9, color=muted)
    return fig
