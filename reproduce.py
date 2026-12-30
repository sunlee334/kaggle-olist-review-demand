"""Run the complete study from a verified local copy of the data."""
from pathlib import Path
import matplotlib.pyplot as plt
from inputs import prepare_local
from study import run
from report import comparison, stress_checks, topic_chart, category_chart


if __name__ == "__main__":
    folder = Path("results")
    tables = run(prepare_local(), folder)
    stress = stress_checks(tables)
    stress.to_csv(folder / "stress.csv", index=False, float_format="%.8f")
    fig = comparison(tables, stress)
    fig.savefig(folder / "comparison.png", dpi=160)
    plt.close(fig)
    fig = topic_chart(tables)
    fig.savefig(folder / "topics.png", dpi=160)
    plt.close(fig)
    fig = category_chart(tables)
    fig.savefig(folder / "categories.png", dpi=160)
    plt.close(fig)
    print(tables["contrasts"].to_string(index=False))
