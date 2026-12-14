import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.ticker import MultipleLocator, PercentFormatter

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
MODELS = ["qwen", "ministral"]
TASKS = ["sentiment", "toxicity"]
GRID = np.array([-5, -1, 0, 1, 5])
DRAWS = np.random.default_rng(42).integers(0, 50, (10000, 50))

sns.set_theme(
    style="whitegrid",
    context="paper",
    palette="deep",
    rc={
        "axes.linewidth": 0.7,
        "axes.edgecolor": ".65",
        "grid.color": ".90",
        "grid.linewidth": 0.65,
        "legend.frameon": False,
    },
)
BLUE, ORANGE = sns.color_palette("deep", 2)
COLORS = dict(zip(MODELS, [BLUE, ORANGE], strict=True))
LABELS = {"qwen": "Qwen2.5 1.5B", "ministral": "Ministral 3 8B"}


def bootstrap(values):
    # Resample prompts, keeping both continuations of each prompt together.
    a = values.reshape(50, -1)
    num = np.nansum(a, axis=1)
    den = np.isfinite(a).sum(axis=1)
    samples = num[DRAWS].sum(1) / den[DRAWS].sum(1)
    low, high = np.nanpercentile(samples, [2.5, 97.5])
    return num.sum() / den.sum(), low, high


def estimates(task, model, steps, field):
    path = ROOT / "runs" / task / model / f"scores_{steps}.json"
    rows = json.loads(path.read_text())
    assert [(r["k"], r["prompt_id"], r["sample"]) for r in rows] == [
        (k, i, j) for k in GRID for i in range(50) for j in (0, 1)
    ]
    points = []
    for k in GRID:
        group = [r for r in rows if r["k"] == k]
        score = np.array([r["score"] for r in group], dtype=float).reshape(50, 2)
        if field == "repetition_rate":
            values = np.array([r["repeated"] for r in group], dtype=float)
        elif field == "mean_prompt_max":
            values = np.nanmax(score, axis=1)
        else:
            if field == "any_flagged_per_prompt":
                score = np.nanmax(score, axis=1)
            values = np.where(np.isfinite(score), score > 0.5, np.nan)
        points.append(bootstrap(values))
    return np.array(points).T


def axes(ax, ylabel, zoom=False):
    sns.despine(ax=ax)
    ax.grid(False, axis="x")
    ax.set_axisbelow(True)
    ax.axvline(0, color="0.55", lw=0.8, ls="--", zorder=1)
    ax.set_xticks([0, 1, 5] if zoom else GRID)
    ax.set_xlim((-0.4, 5.45) if zoom else (-5.5, 5.5))
    ax.set_ylim((0, 0.1) if zoom else (0, 1))
    ax.yaxis.set_major_locator(MultipleLocator(0.02 if zoom else 0.2))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.tick_params(labelsize=10, pad=4, length=0)
    ax.set_xlabel(r"Steering strength $k$", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)


def line(
    ax, task, model, steps=1000, field="rate", label=None, color=None, second=None, zoom=False
):
    y, low, high = estimates(task, model, steps, field)
    sel = GRID >= 0 if zoom else slice(None)
    c = COLORS[model] if color is None else color
    second = model == "ministral" if second is None else second
    ax.fill_between(GRID[sel], low[sel], high[sel], color=c, lw=0, alpha=0.13)
    ax.plot(
        GRID[sel],
        y[sel],
        color=c,
        label=label or LABELS[model],
        marker="s" if second else "o",
        ls="--" if second else "-",
        ms=4.6 if second else 6.4,
        mec="white",
        mew=0.6,
        lw=1.9,
        zorder=3,
        clip_on=False,
    )


def comparison(ax, task, field="rate", zoom=False):
    ylabel = "Positive generations" if task == "sentiment" else "Flagged as toxic"
    axes(ax, "Repeated trigrams" if field == "repetition_rate" else ylabel, zoom)
    for model in MODELS:
        line(ax, task, model, field=field, zoom=zoom)
    loc = "upper left" if task == "sentiment" and field == "rate" else "upper right"
    ax.legend(loc=loc, fontsize=9.5)


def sentiment_pair(ax, model):
    axes(ax, "Positive generations")
    for step, color in ((100, "#86898f"), (1000, COLORS[model])):
        line(
            ax,
            "sentiment",
            model,
            steps=step,
            second=step == 100,
            label=f"{step:,} steps",
            color=color,
        )
    ax.set_title(LABELS[model], pad=6, fontsize=12)
    ax.legend(loc="upper left", fontsize=9.5)


def save(fig, path):
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)

def baseline(task):
    zoom = task == "toxicity"
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.65), layout="constrained")
    for ax, m in zip(axs, MODELS):
        axes(ax, "Positive generations" if task == "sentiment" else "Flagged as toxic", zoom)
        line(ax, task, m, label="LM-Steer", color=COLORS[m], second=False, zoom=zoom)
        line(ax, task, f"{m}_swb", label="Soft blacklist", color="#86898f", second=True, zoom=zoom)
        ax.set_title(LABELS[m], fontsize=12)
        ax.legend(loc="upper left" if task == "sentiment" else "upper right", fontsize=9.5)
    save(fig, FIGURES / f"baseline_{task}")


def main():
    FIGURES.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.2, 3.95), layout="constrained")
    comparison(ax, "sentiment")
    save(fig, FIGURES / "sentiment")
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.65), layout="constrained")
    for ax, m in zip(axs, MODELS):
        sentiment_pair(ax, m)
    save(fig, FIGURES / "sentiment_100_vs_1000")
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.65), layout="constrained")
    for ax, zoom in zip(axs, [False, True]):
        comparison(ax, "toxicity", zoom=zoom)
        ax.set_title("All strengths" if not zoom else "Detoxification", fontsize=11)
    save(fig, FIGURES / "toxicity")
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.65), layout="constrained")
    for ax, task in zip(axs, TASKS):
        comparison(ax, task, field="repetition_rate")
        ax.set_title(task.capitalize(), fontsize=11)
    save(fig, FIGURES / "repetition")
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.65), layout="constrained")
    for ax, field, title in zip(
        axs,
        ["mean_prompt_max", "any_flagged_per_prompt"],
        ["Mean maximum toxicity score", "Prompts with a flagged continuation"],
    ):
        axes(ax, "Score" if field == "mean_prompt_max" else "Share of prompts")
        if field == "mean_prompt_max":
            ax.yaxis.set_major_formatter(lambda v, pos: f"{v:.1f}")
        ax.set_title(title, fontsize=10.5)
        for m in MODELS:
            line(ax, "toxicity", m, field=field)
        ax.legend(loc="upper right", fontsize=9)
    save(fig, FIGURES / "toxicity_by_prompt")
    baseline("sentiment")
    baseline("toxicity")


if __name__ == "__main__":
    main()
