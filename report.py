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


def topic_chart(tables):
    """Compare a descriptive training check with held-out weekly forecast errors."""
    ratings = tables["topic_ratings"]
    weekly = tables["topic_weekly"].query("delay_weeks == 0").sort_values("week")
    dates = pd.to_datetime(weekly.week)
    delta = 100 * (weekly.aspects - weekly.mentions) / weekly.actual
    ink, gray, teal, bronze, grid = "#102d40", "#536979", "#006f69", "#a34b17", "#dbe6e8"
    fig = plt.figure(figsize=(12, 6), facecolor="#fcfdfc")
    fig.text(.035, .91, "Do separate product and delivery scores help?", size=20,
             color=ink, weight="bold")
    fig.text(.035, .838, "OLIST    /    Overall review ratings in training    /    Next-week order forecasts in evaluation",
             color=gray, size=10.5)
    fig.text(.035, .735, "Mean stars by topic score", color=ink, weight="bold", size=12)
    fig.text(.51, .735, "Weekly change in forecast error", color=ink, weight="bold", size=12)
    fig.text(.035, .683, "Reviews with an unambiguous topic cue", size=10, color=gray)
    fig.text(.51, .683, f"Lower error in {(delta < 0).sum()} of {len(delta)} weeks   /   WAPE, percentage points",
             color=gray, size=10)
    left = fig.add_axes([.124, .255, .313, .35])
    right = fig.add_axes([.563, .255, .385, .35])
    for ax in (left, right):
        ax.set_facecolor("none")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=10, pad=7, colors=gray)
        ax.set_axisbelow(True)
    left.grid(axis="x", lw=.8, color=grid)
    left.set_xlim(.85, 5.15)
    left.set_xticks([1, 2, 3, 4, 5])
    left.set_ylim(1.55, -.69)
    left.set_yticks([0, 1], ["Product", "Delivery"])
    for val, color, marker, name in [(-1, bronze, "v", "Negative"), (0, gray, "o", "Zero"), (1, teal, "^", "Positive")]:
        levels = ratings.loc[ratings.polarity == val].set_index("topic")
        stars = levels.loc[["product", "delivery"], "mean_stars"]
        left.scatter(stars, [0, 1], color=color, marker=marker, s=72, label=name)
        for y, mean in enumerate(stars):
            left.annotate(f"{mean:.2f}", (mean, y), xytext=(0, 11),
                          textcoords="offset points", ha="center", fontsize=10, color=ink)
    left.legend(loc="upper center", bbox_to_anchor=(.42, -.125), ncol=3,
                fontsize=9, handletextpad=.18, columnspacing=.7, frameon=False, labelcolor=ink)
    right.grid(axis="y", lw=.8, color=grid)
    right.axhline(0, color=ink, lw=1)
    right.bar(range(len(delta)), delta, width=.72, color=[teal if d < 0 else bronze for d in delta])
    right.set_xlim(-.8, len(delta) - .2)
    right.set_ylim(-.2, .32)
    right.set_yticks([-.2, -.1, 0, .1, .2, .3])
    ticks = [0, 5, 10, 15, 20, 25]
    right.set_xticks(ticks, dates.iloc[ticks].dt.strftime("%d %b"), fontsize=9)
    fig.text(.563, .165, "Below zero favors adding topic scores.", size=9.5, color=ink)
    fig.text(.035, .091, "Both forecasts include overall sentiment, ratings and topic frequency. Each bar uses that week's order count.",
             size=10.2, color=ink)
    fig.text(.035, .039, "Stars describe the full review. A zero score can mean no matching sentiment word or an equal balance of positive and negative hits.",
             size=9.2, color=gray)
    return fig


def category_chart(tables):
    """Compare category contributions to the change in pooled WAPE."""
    labels = {
        "automotivo": "Automotive", "bebes": "Baby", "beleza_saude": "Health and beauty",
        "brinquedos": "Toys", "cama_mesa_banho": "Bed, table and bath", "cool_stuff": "Cool stuff",
        "eletronicos": "Electronics", "esporte_lazer": "Sports and leisure",
        "ferramentas_jardim": "Garden tools", "informatica_acessorios": "Computer accessories",
        "moveis_decoracao": "Furniture and decor", "perfumaria": "Fragrance",
        "relogios_presentes": "Watches and gifts", "telefonia": "Phones",
        "utilidades_domesticas": "Housewares",
    }
    rows = tables["categories"].query("delay_weeks == 0").sort_values("contribution_pp")
    delayed = tables["categories"].query("delay_weeks == 1").set_index("category").loc[rows.category]
    change = rows.contribution_pp.sum()
    ink, gray, teal, bronze, grid = "#102d40", "#536979", "#006f69", "#a34b17", "#dbe6e8"
    fig = plt.figure(figsize=(12, 7.7), facecolor="#fcfdfc")
    fig.text(.035, .925, "Does one category drive the forecast result?",
             size=19, weight="bold", color=ink)
    fig.text(.035, .873, "OLIST    /    Full review model minus order history    /    WAPE change in percentage points    /    26 weeks",
             color=gray, size=10)
    fig.text(.035, .786, "Contribution with the original cutoff", size=12, weight="bold", color=ink)
    fig.text(.632, .786, "Change if we omit that category", size=12, weight="bold", color=ink)
    fig.text(.035, .743, f"All 15 contributions sum to {change:+.3f} points.", size=10, color=gray)
    left = fig.add_axes([.225, .182, .335, .527], facecolor="none")
    right = fig.add_axes([.633, .182, .312, .527], facecolor="none")
    y = range(len(rows))
    for ax in [left, right]:
        ax.set_ylim(-.6, len(rows) - .4)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, labelsize=9, colors=gray)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=grid, lw=.75)
        ax.axvline(0, color=ink, lw=1)
        ax.set_yticks(y)
        ax.margins(x=.07)
    left.set_yticklabels([labels[c] for c in rows.category])
    left.barh(y, rows.contribution_pp, height=.55,
              color=[teal if x < 0 else bronze for x in rows.contribution_pp])
    right.set_yticklabels([])
    right.grid(axis="y", color=grid, lw=.55)
    right.hlines(y, rows.without_pp, delayed.without_pp, color="#99adb5", lw=1.2)
    right.scatter(rows.without_pp, y, color=ink, s=45, edgecolor="white", zorder=3,
                  label="Original cutoff")
    right.scatter(delayed.without_pp, y, marker="D", color="#fcfdfc", s=24,
                  edgecolor=ink, zorder=4, label="One extra week")
    right.legend(loc="lower left", bbox_to_anchor=(-.048, 1.008), ncol=2, fontsize=9,
                 columnspacing=1, handletextpad=.25, frameon=False, labelcolor=gray)
    fig.text(.035, .081, "Negative values favor using reviews. Positive values favor order history alone.",
             color=ink, size=10.5)
    fig.text(.035, .037, "The right panel keeps forecasts fixed and removes the category from both the error and the order total.",
             color=gray, size=9.5)
    return fig
