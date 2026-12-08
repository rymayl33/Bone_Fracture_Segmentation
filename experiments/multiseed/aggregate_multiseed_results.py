from pathlib import Path
from collections import defaultdict
from statistics import mean, stdev
import csv

ROOT = Path("results/multiseed")
EVALUATION = ROOT / "evaluation"

METHODS = [
    "supervised",
    "supervised_control",
    "ssl_standard",
    "ssl_balanced",
    "ssl_partial",
]

SSL_METHODS = [
    "ssl_standard",
    "ssl_balanced",
    "ssl_partial",
]

CRITERIA = [
    "default",
    "best_positive_dice",
    "best_overall_dice",
]

SEEDS = [42, 123, 2026, 340, 1337]

METRICS = [
    "dice",
    "iou",
    "positive_dice",
    "positive_iou",
    "precision",
    "recall",
    "false_positive_image_rate",
    "missed_positive_image_rate",
    "threshold",
]


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        return

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0]),
        )
        writer.writeheader()
        writer.writerows(rows)


def collect(filename):
    rows = []

    for method in METHODS:
        for directory in sorted(
            (EVALUATION / method).glob("FracAtlas*")
        ):
            if not (directory / "SUCCESS").is_file():
                continue

            rows.extend(read_csv(directory / filename))

    return rows


# --------------------------------------------------
# Collect individual evaluation results
# --------------------------------------------------

test = collect("test_results.csv")
validation = collect("validation_threshold_sweep.csv")
selections = collect("selected_thresholds.csv")

assert len(test) == 240, (
    f"Expected 240 test rows, found {len(test)}"
)

assert len(validation) == 1200, (
    f"Expected 1200 validation rows, found {len(validation)}"
)

assert len(selections) == 240

write_csv(ROOT / "test_results.csv", test)
write_csv(ROOT / "validation_threshold_sweep.csv", validation)
write_csv(ROOT / "selected_thresholds.csv", selections)


# --------------------------------------------------
# Aggregate across seeds
# --------------------------------------------------

groups = defaultdict(list)

for row in test:
    key = (
        row["criterion"],
        int(row["ratio"]),
        row["method"],
    )

    groups[key].append(row)

assert len(groups) == 48

aggregate = []

for (criterion, ratio, method), rows in sorted(
    groups.items()
):

    seeds = {int(row["seed"]) for row in rows}

    assert len(rows) == 5
    assert seeds == set(SEEDS)

    summary = {
        "criterion": criterion,
        "ratio": ratio,
        "method": method,
        "n_seeds": len(seeds),
    }

    for metric in METRICS:
        values = [
            float(row[metric])
            for row in rows
        ]

        summary[f"{metric}_mean"] = mean(values)
        summary[f"{metric}_std"] = stdev(values)

    aggregate.append(summary)

write_csv(ROOT / "aggregate_results.csv", aggregate)


# --------------------------------------------------
# Paired SSL vs. supervised control
# --------------------------------------------------

lookup = {
    (
        row["criterion"],
        int(row["ratio"]),
        int(row["seed"]),
        row["method"],
    ): row
    for row in test
}

assert len(lookup) == 240

paired = []

for criterion in CRITERIA:
    for ratio in [10, 20, 30]:
        for seed in SEEDS:
            for method in SSL_METHODS:

                ssl = lookup[
                    criterion, ratio, seed, method
                ]

                control = lookup[
                    criterion, ratio, seed,
                    "supervised_control"
                ]

                row = {
                    "criterion": criterion,
                    "ratio": ratio,
                    "seed": seed,
                    "method": method,
                }

                for metric in METRICS:
                    if metric == "threshold":
                        continue

                    row[f"{metric}_delta"] = (
                        float(ssl[metric])
                        - float(control[metric])
                    )

                paired.append(row)

assert len(paired) == 135

write_csv(ROOT / "paired_improvements.csv", paired)


# --------------------------------------------------
# Summarize paired differences
# --------------------------------------------------

paired_groups = defaultdict(list)

for row in paired:
    key = (
        row["criterion"],
        row["ratio"],
        row["method"],
    )

    paired_groups[key].append(row)

assert len(paired_groups) == 27

paired_summary = []

for (criterion, ratio, method), rows in sorted(
    paired_groups.items()
):

    assert len(rows) == 5
    assert {row["seed"] for row in rows} == set(SEEDS)

    summary = {
        "criterion": criterion,
        "ratio": ratio,
        "method": method,
        "n_seeds": len(rows),
    }

    for metric in METRICS:
        if metric == "threshold":
            continue

        values = [
            row[f"{metric}_delta"]
            for row in rows
        ]

        summary[f"{metric}_delta_mean"] = mean(values)
        summary[f"{metric}_delta_std"] = stdev(values)

    summary["improved_seeds"] = sum(
        row["positive_dice_delta"] > 0
        for row in rows
    )

    paired_summary.append(summary)

write_csv(
    ROOT / "paired_summary.csv",
    paired_summary,
)


# --------------------------------------------------
# Print main results
# --------------------------------------------------

for criterion in ["default", "best_positive_dice"]:

    print(f"\n===== {criterion} =====")

    print(
        f"{'Ratio':>6} "
        f"{'Method':>20} "
        f"{'Positive Dice':>18} "
        f"{'Positive IoU':>18} "
        f"{'Precision':>18} "
        f"{'Recall':>18}"
    )

    for row in aggregate:

        if row["criterion"] != criterion:
            continue

        def fmt(metric):
            m = 100 * row[f"{metric}_mean"]
            s = 100 * row[f"{metric}_std"]
            return f"{m:.2f} +/- {s:.2f}"

        print(
            f"{row['ratio']:>5}% "
            f"{row['method']:>20} "
            f"{fmt('positive_dice'):>18} "
            f"{fmt('positive_iou'):>18} "
            f"{fmt('precision'):>18} "
            f"{fmt('recall'):>18}"
        )


print("\n===== Paired SSL improvements =====")

for row in paired_summary:

    if row["criterion"] == "best_overall_dice":
        continue

    m = 100 * row["positive_dice_delta_mean"]
    s = 100 * row["positive_dice_delta_std"]

    print(
        f"{row['criterion']:>20} "
        f"{row['method']:>15} "
        f"{row['ratio']:>3}%: "
        f"{m:+.2f} +/- {s:.2f} pp | "
        f"Improved seeds: {row['improved_seeds']}/5"
    )

print("\nAggregation complete.")