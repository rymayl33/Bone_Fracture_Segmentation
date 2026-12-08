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
        "color": "#F43030",
        "marker": "o",
    },
    "supervised_control": {
        "label": "Supervised Control",
        "color": "#EE7733",
        "marker": "s",
    },
    "ssl_standard": {
        "label": "Standard SSL",
        "color": "#2FAA44",
        "marker": "^",
    },
    "ssl_balanced": {
        "label": "Balanced SSL",
        "color": "#35BFB8",
        "marker": "D",
    },
    "ssl_partial": {
        "label": "Partially Balanced SSL",
        "color": "#4683FC",
        "marker": "P",
    },
}

SSL_METHODS = [
    "ssl_standard",
    "ssl_balanced",
    "ssl_partial",
]

COMPARISON_METHODS = [
    "supervised_control",
    *SSL_METHODS,
]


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

    fig, ax = plt.subplots(figsize=(6.5, 4))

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

    fig, ax = plt.subplots(figsize=(6.5, 4))

    ratios = [10, 20, 30]
    x = np.arange(len(ratios))
    width = 0.24

    for j, method in enumerate(SSL_METHODS):

        style = METHODS[method]

        for i, ratio in enumerate(ratios):

            subset = data[
                (data["ratio"] == ratio)
                & (data["method"] == method)
            ].sort_values("seed")

            assert len(subset) == 5
            assert subset["seed"].nunique() == 5

            values = (
                subset["positive_dice_delta"].to_numpy()
                * 100
            )

            mean = values.mean()
            std = values.std(ddof=1)

            position = x[i] + (j - 1) * width

            ax.bar(
                position,
                mean,
                width=width * 0.85,
                color=style["color"],
                alpha=0.45,
                label=style["label"] if i == 0 else None,
            )

            ax.errorbar(
                position,
                mean,
                yerr=std,
                fmt="o",
                color="black",
                markersize=3,
                capsize=3,
                zorder=4,
            )

            jitter = np.linspace(
                -width * 0.28,
                width * 0.28,
                len(values),
            )

            ax.scatter(
                position + jitter,
                values,
                color=style["color"],
                edgecolor="white",
                linewidth=0.5,
                marker=style["marker"],
                s=30,
                zorder=5,
            )

    ax.axhline(
        0,
        color="black",
        linestyle="--",
        linewidth=1,
    )

    ax.set_xticks(x)
    ax.set_xticklabels([f"{r}%" for r in ratios])

    ax.set_xlabel("Labeled Training Data")
    ax.set_ylabel("SSL − Control Positive Dice (pp)")

    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, loc="best")

    save_figure(
        fig,
        f"paired_improvements_{criterion}",
    )


def plot_image_level_errors(criterion):

    data = aggregate[
        aggregate["criterion"] == criterion
    ]

    metrics = [
        (
            "false_positive_image_rate",
            "False-Positive Image Rate",
        ),
        (
            "missed_positive_image_rate",
            "Missed Fracture Image Rate",
        ),
    ]

    fig, axes = plt.subplots(
        1, 2,
        figsize=(9, 3.8),
        sharey=True,
    )

    ratios = [10, 20, 30]
    x = np.arange(len(ratios))

    width = 0.18

    for ax, (metric, title) in zip(axes, metrics):

        for j, method in enumerate(COMPARISON_METHODS):

            style = METHODS[method]

            subset = (
                data[data["method"] == method]
                .set_index("ratio")
                .loc[ratios]
            )

            ax.bar(
                x + (j - 1.5) * width,
                subset[f"{metric}_mean"] * 100,
                yerr=subset[f"{metric}_std"] * 100,
                width=width,
                color=style["color"],
                label=style["label"],
                capsize=2,
            )

        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{r}%" for r in ratios])

        ax.set_xlabel("Labeled Training Data")
        ax.grid(axis="y", alpha=0.2)

    axes[0].set_ylabel("Image Rate (%)")
    axes[0].set_ylim(0, 110)

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=2,
        frameon=False,
    )

    save_figure(
        fig,
        f"image_level_errors_{criterion}",
    )


def plot_precision_recall_tradeoff(criterion):

    data = aggregate[
        aggregate["criterion"] == criterion
    ]

    fig, axes = plt.subplots(
        1, 3,
        figsize=(10, 3.5),
        sharex=True,
        sharey=True,
    )

    for ax, ratio in zip(axes, [10, 20, 30]):

        for method in COMPARISON_METHODS:

            style = METHODS[method]

            subset = data[
                (data["method"] == method)
                & (data["ratio"] == ratio)
            ]

            assert len(subset) == 1

            row = subset.iloc[0]

            ax.errorbar(
                row["recall_mean"] * 100,
                row["precision_mean"] * 100,
                xerr=row["recall_std"] * 100,
                yerr=row["precision_std"] * 100,
                fmt=style["marker"],
                color=style["color"],
                markersize=7,
                capsize=3,
                linewidth=1.2,
                label=style["label"],
            )

        ax.set_title(f"{ratio}% Labeled")
        ax.set_xlabel("Recall (%)")
        ax.grid(alpha=0.2)

    axes[0].set_ylabel("Precision (%)")
    axes[0].set_xlim(20, 70)
    axes[0].set_ylim(0, 25)

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=2,
        frameon=False,
    )

    save_figure(
        fig,
        f"precision_recall_tradeoff_{criterion}",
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
        "missed_positive_image_rate": "Missed Fracture Image Rate",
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
            np.clip(y - std, 0, 100),
            np.clip(y + std, 0, 100),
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

    empty_mask_dice = 100 * (505 / 613)

    ax.axhline(
        empty_mask_dice,
        color="#777777",
        linestyle=":",
        linewidth=1.3,
        label="Empty-Mask Overall Dice",
    )

    ax.legend(
        frameon=False,
        ncol=2,
    )

    ax.grid(alpha=0.15)

    save_figure(
        fig,
        f"threshold_sensitivity_{method}_{ratio}",
    )


def plot_learning_curves(ratio):

    fig, ax = plt.subplots(figsize=(7, 4))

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

        if method != "supervised":
            x = x + 20

        ax.plot(
            x,
            y,
            label=style["label"],
            color=style["color"],
            linewidth=1.5,
        )

        ax.fill_between(
            x,
            np.clip(y - std, 0, 100),
            np.clip(y + std, 0, 100),
            color=style["color"],
            alpha=0.10,
        )

    if ratio != 100:

        ax.axvline(
            20.5,
            color="black",
            linestyle="--",
            linewidth=1,
            alpha=0.5,
        )

        ax.set_xlim(1, 40)

        ax.set_xticks(
            [1, 5, 10, 15, 20, 25, 30, 35, 40]
        )

    else:

        ax.set_xlim(1, 20)
        ax.set_xticks([1, 5, 10, 15, 20])

    ax.set_xlabel("Training Epoch (Stage-Aligned)")
    ax.set_ylabel("Validation Positive Dice (%)")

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


def plot_selected_thresholds():

    selected = pd.read_csv(
        MULTISEED / "selected_thresholds.csv"
    )

    data = selected[
        selected["criterion"] == "best_positive_dice"
    ]

    fig, ax = plt.subplots(figsize=(6.5, 4))

    ratios = [10, 20, 30]
    x = np.arange(len(ratios))
    width = 0.18

    for j, method in enumerate(COMPARISON_METHODS):

        style = METHODS[method]

        for i, ratio in enumerate(ratios):

            subset = data[
                (data["method"] == method)
                & (data["ratio"] == ratio)
            ].sort_values("seed")

            assert len(subset) == 5

            values = subset["threshold"].to_numpy()

            position = x[i] + (j - 1.5) * width

            jitter = np.linspace(
                -width * 0.3,
                width * 0.3,
                len(values),
            )

            ax.scatter(
                position + jitter,
                values,
                color=style["color"],
                marker=style["marker"],
                edgecolor="white",
                linewidth=0.5,
                s=40,
                label=style["label"] if i == 0 else None,
                zorder=3,
            )

            ax.hlines(
                values.mean(),
                position - width * 0.4,
                position + width * 0.4,
                color=style["color"],
                linewidth=2.5,
                zorder=4,
            )

    ax.axhline(
        0.5,
        color="black",
        linestyle="--",
        linewidth=1,
        label="Default Threshold",
    )

    ax.set_xticks(x)
    ax.set_xticklabels([f"{r}%" for r in ratios])

    ax.set_xlabel("Labeled Training Data")
    ax.set_ylabel("Validation-Selected Threshold")

    ax.set_ylim(0, 1)
    ax.set_yticks(np.arange(0, 1.01, 0.1))

    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, ncol=2)

    save_figure(fig, "selected_thresholds")


def plot_method_threshold_sensitivity(ratio):

    metrics = [
        ("positive_dice", "Positive Dice"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("false_positive_image_rate", "FP Image Rate"),
    ]

    fig, axes = plt.subplots(
        2, 2,
        figsize=(8, 6),
        sharex=True,
    )

    for ax, (metric, label) in zip(
        axes.flat, metrics
    ):

        for method in COMPARISON_METHODS:

            style = METHODS[method]

            data = validation[
                (validation["method"] == method)
                & (validation["ratio"] == ratio)
            ]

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
                color=style["color"],
                label=style["label"],
                linewidth=1.5,
            )

            ax.fill_between(
                x,
                np.clip(y - std, 0, 100),
                np.clip(y + std, 0, 100),
                color=style["color"],
                alpha=0.10,
            )

        ax.axvline(
            0.5,
            color="black",
            linestyle="--",
            linewidth=1,
            alpha=0.5,
        )

        ax.set_title(label)
        ax.set_ylabel("Metric (%)")
        ax.set_xlim(0.1, 0.95)
        ax.grid(alpha=0.2)

    for ax in axes[-1]:
        ax.set_xlabel("Segmentation Threshold")

    handles, labels = axes[0, 0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.04),
        ncol=2,
        frameon=False,
    )

    save_figure(
        fig,
        f"method_threshold_sensitivity_{ratio}",
    )


if __name__ == "__main__":
    # ==========================================
    # Main figures
    # ==========================================

    plot_label_efficiency("best_positive_dice")

    plot_paired_improvements("best_positive_dice")

    plot_precision_recall_tradeoff("default")

    plot_image_level_errors("best_positive_dice")

    plot_method_threshold_sensitivity(20)

    plot_grid_search()


    # ==========================================
    # Additional analysis
    # ==========================================

    plot_paired_improvements("default")

    plot_precision_recall_tradeoff("best_positive_dice")

    plot_threshold_sensitivity("supervised", 100)

    plot_selected_thresholds()

    plot_learning_curves(20)


    print("All selected figures generated.")