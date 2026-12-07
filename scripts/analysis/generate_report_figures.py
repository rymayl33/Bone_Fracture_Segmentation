from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RESULTS = Path("results")
MULTISEED = RESULTS / "multiseed"
GRID_SEARCH = RESULTS / "grid_search"

OUTPUT = RESULTS / "figures"
OUTPUT.mkdir(parents=True, exist_ok=True)

aggregate = pd.read_csv(
    MULTISEED / "aggregate_results.csv"
)

test = pd.read_csv(
    MULTISEED / "test_results.csv"
)

paired = pd.read_csv(
    MULTISEED / "paired_improvements.csv"
)

validation = pd.read_csv(
    MULTISEED / "validation_threshold_sweep.csv"
)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "legend.fontsize": 9,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
})

METHODS = {
    "supervised": {
        "label": "Supervised",
        "color": "#4477AA",
        "marker": "o",
    },
    "supervised_control": {
        "label": "Supervised Control",
        "color": "#EE7733",
        "marker": "s",
    },
    "ssl_standard": {
        "label": "SSL",
        "color": "#228833",
        "marker": "^",
    },
}


def save_figure(fig, name):
    fig.tight_layout()

    fig.savefig(
        OUTPUT / f"{name}.pdf",
        bbox_inches="tight",
    )

    fig.savefig(
        OUTPUT / f"{name}.png",
        bbox_inches="tight",
        dpi=300,
    )

    plt.close(fig)

    print(f"Saved: {name}")


def plot_label_efficiency(criterion):

    data = aggregate[
        aggregate["criterion"] == criterion
    ]

    fig, ax = plt.subplots(figsize=(5.5, 3.5))

    for method, style in METHODS.items():

        subset = data[
            data["method"] == method
        ].sort_values("ratio")

        ax.errorbar(
            subset["ratio"],
            subset["positive_dice_mean"] * 100,
            yerr=subset["positive_dice_std"] * 100,
            label=style["label"],
            color=style["color"],
            marker=style["marker"],
            linewidth=1.5,
            markersize=5,
            capsize=3,
        )

    ax.set_xlabel("Labeled Training Data (%)")
    ax.set_ylabel("Positive Dice (%)")

    ax.set_xticks([10, 20, 30, 100])
    ax.set_ylim(20, 52)

    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False)

    save_figure(
        fig,
        f"label_efficiency_{criterion}",
    )


def plot_paired_improvements(criterion):

    data = paired[
        paired["criterion"] == criterion
    ]

    fig, ax = plt.subplots(figsize=(4.5, 3.5))

    ratios = [10, 20, 30]

    for i, ratio in enumerate(ratios):

        subset = data[
            data["ratio"] == ratio
        ].sort_values("seed")

        values = (
            subset["positive_dice_delta"].to_numpy()
            * 100
        )

        mean = values.mean()
        std = values.std(ddof=1)

        ax.bar(
            i,
            mean,
            width=0.5,
            color="#4477AA",
            alpha=0.45,
        )

        ax.errorbar(
            i,
            mean,
            yerr=std,
            fmt="o",
            color="black",
            capsize=4,
            zorder=4,
        )

        jitter = np.linspace(
            -0.15, 0.15, len(values)
        )

        ax.scatter(
            i + jitter,
            values,
            color="#4477AA",
            edgecolor="white",
            s=35,
            zorder=5,
        )

    ax.axhline(
        0,
        color="black",
        linestyle="--",
        linewidth=1,
    )

    ax.set_xticks(range(len(ratios)))
    ax.set_xticklabels(["10%", "20%", "30%"])

    ax.set_xlabel("Labeled Training Data")
    ax.set_ylabel("SSL − Control Dice (pp)")

    ax.grid(axis="y", alpha=0.2)

    save_figure(
        fig,
        f"paired_improvements_{criterion}",
    )


def plot_threshold_sensitivity(
    method="supervised",
    ratio=100,
):

    data = validation[
        (validation["method"] == method)
        & (validation["ratio"] == ratio)
    ]

    metrics = {
        "positive_dice": "Positive Dice",
        "dice": "Overall Dice",
        "precision": "Precision",
        "recall": "Recall",
        "false_positive_image_rate": "FP Image Rate",
        "missed_positive_image_rate": "Missed Fractures",
    }

    colors = [
        "#4477AA",
        "#AA3377",
        "#EE7733",
        "#228833",
        "#CC3311",
        "#777777",
    ]

    fig, ax = plt.subplots(figsize=(5.5, 3.8))

    for (metric, label), color in zip(
        metrics.items(), colors
    ):

        summary = (
            data.groupby("threshold")[metric]
            .agg(["mean", "std"])
            .reset_index()
        )

        x = summary["threshold"].to_numpy()
        y = summary["mean"].to_numpy() * 100
        std = summary["std"].to_numpy() * 100

        ax.plot(
            x,
            y,
            label=label,
            color=color,
            linewidth=1.5,
        )

        ax.fill_between(
            x,
            y - std,
            y + std,
            color=color,
            alpha=0.10,
        )

    ax.axvline(
        0.5,
        color="black",
        linestyle="--",
        linewidth=1,
        alpha=0.5,
    )

    ax.set_xlabel("Segmentation Threshold")
    ax.set_ylabel("Metric (%)")

    ax.set_xlim(0.1, 0.95)
    ax.set_ylim(0, 100)

    ax.legend(
        frameon=False,
        ncol=2,
    )

    ax.grid(alpha=0.15)

    save_figure(
        fig,
        f"threshold_sensitivity_{method}_{ratio}",
    )


def plot_threshold_comparison():

    data = aggregate[
        aggregate["method"] == "supervised"
    ]

    metrics = [
        ("positive_dice", "Positive Dice"),
        ("precision", "Precision"),
        ("recall", "Recall"),
    ]

    fig, axes = plt.subplots(
        1, 3,
        figsize=(9, 3),
        sharey=True,
    )

    ratios = [10, 20, 30, 100]
    x = np.arange(len(ratios))
    width = 0.35

    criteria = [
        ("default", "Default", "#4477AA"),
        (
            "best_positive_dice",
            "Optimized",
            "#228833",
        ),
    ]

    for ax, (metric, label) in zip(
        axes, metrics
    ):

        for j, (criterion, name, color) in enumerate(
            criteria
        ):

            subset = data[
                data["criterion"] == criterion
            ].set_index("ratio").loc[ratios]

            ax.bar(
                x + (j - 0.5) * width,
                subset[f"{metric}_mean"] * 100,
                yerr=subset[f"{metric}_std"] * 100,
                width=width,
                label=name,
                color=color,
                capsize=2,
            )

        ax.set_title(label)
        ax.set_xticks(x)
        ax.set_xticklabels(
            [f"{r}%" for r in ratios]
        )
        ax.set_xlabel("Labeled Data")
        ax.grid(axis="y", alpha=0.2)

    axes[0].set_ylabel("Metric (%)")
    axes[0].set_ylim(0, 70)

    axes[-1].legend(frameon=False)

    save_figure(fig, "threshold_comparison")


def plot_learning_curves(ratio):

    fig, ax = plt.subplots(figsize=(5.5, 3.5))

    for method, style in METHODS.items():

        history = pd.read_csv(
            MULTISEED
            / f"{method}_validation_history.csv"
        )

        data = history[
            history["ratio"] == ratio
        ]

        if data.empty:
            continue

        summary = (
            data.groupby("epoch")["positive_dice"]
            .agg(["mean", "std"])
            .reset_index()
        )

        x = summary["epoch"].to_numpy()
        y = summary["mean"].to_numpy() * 100
        std = summary["std"].to_numpy() * 100

        ax.plot(
            x,
            y,
            label=style["label"],
            color=style["color"],
            linewidth=1.5,
        )

        ax.fill_between(
            x,
            y - std,
            y + std,
            color=style["color"],
            alpha=0.15,
        )

    ax.set_xlabel("Epoch Within Training Stage")
    ax.set_ylabel("Validation Positive Dice (%)")

    ax.set_xlim(1, 20)
    ax.set_xticks([1, 5, 10, 15, 20])

    ax.legend(frameon=False)
    ax.grid(alpha=0.2)

    save_figure(
        fig,
        f"learning_curves_{ratio}",
    )


def plot_grid_search():

    grid = pd.read_csv(
        GRID_SEARCH / "grid_results_complete.csv"
    )

    pivot = grid.pivot(
        index="learning_rate",
        columns="dice_weight",
        values="positive_dice",
    ).sort_index()

    values = pivot.to_numpy() * 100

    fig, ax = plt.subplots(figsize=(4.5, 3.5))

    image = ax.imshow(
        values,
        cmap="Blues",
        aspect="auto",
    )

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):

            value = values[i, j]

            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                color=(
                    "white"
                    if value > values.mean()
                    else "black"
                ),
            )

    ax.set_xticks(
        range(len(pivot.columns))
    )
    ax.set_xticklabels(pivot.columns)

    ax.set_yticks(
        range(len(pivot.index))
    )
    ax.set_yticklabels(
        [f"{lr:.0e}" for lr in pivot.index]
    )

    ax.set_xlabel("Dice Loss Weight")
    ax.set_ylabel("Learning Rate")

    fig.colorbar(
        image,
        ax=ax,
        label="Validation Positive Dice (%)",
    )

    save_figure(fig, "hyperparameter_heatmap")


if __name__ == "__main__":

    for criterion in [
        "default",
        "best_positive_dice",
    ]:
        plot_label_efficiency(criterion)
        plot_paired_improvements(criterion)

    plot_threshold_comparison()

    plot_threshold_sensitivity("supervised", 100)
    plot_threshold_sensitivity("supervised", 10)
    plot_threshold_sensitivity("ssl_standard", 10)

    for ratio in [10, 20, 30, 100]:
        plot_learning_curves(ratio)

    plot_grid_search()

    print("All figures generated.")