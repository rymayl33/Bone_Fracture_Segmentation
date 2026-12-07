from pathlib import Path
import csv
import re
import math
import argparse

ROOT = Path(__file__).resolve().parents[2]

parser = argparse.ArgumentParser()
parser.add_argument("--job-id", required=True)
args = parser.parse_args()

LOG_DIR = ROOT / "output_logs"
RESULT_DIR = ROOT / "results/grid_search"

METRICS = [
    "loss",
    "dice",
    "iou",
    "positive_dice",
    "positive_iou",
    "precision",
    "recall",
]

with (RESULT_DIR / "grid_configurations.csv").open() as f:
    configurations = list(csv.DictReader(f))


def parse_log(path):
    records = {}
    current = None

    for line in path.read_text(errors="replace").splitlines():
        match = re.search(r"Epoch\s+(\d+)\s*\|\s*(\w+)", line)

        if match:
            epoch = int(match.group(1))
            phase = match.group(2).upper()

            if phase == "VAL":
                current = records.setdefault(epoch, {})
            else:
                current = None

            continue

        if current is None:
            continue

        match = re.match(
            r"^\s*(\w+):\s*([-+\w.eE]+)\s*$",
            line,
        )

        if match:
            name, value = match.groups()

            if name in METRICS:
                try:
                    current[name] = float(value)
                except ValueError:
                    pass

    return {
        epoch: metrics
        for epoch, metrics in records.items()
        if all(
            metric in metrics
            and math.isfinite(metrics[metric])
            for metric in METRICS
        )
    }


rows = []

for config in configurations:
    run_id = int(config["run_id"])

    log_path = (
        LOG_DIR
        / f"flexray_grid_{args.job_id}_{run_id}.log"
    )

    if not log_path.exists():
        print(f"Run {run_id:02d}: no log yet")
        continue

    records = parse_log(log_path)

    if not records:
        print(f"Run {run_id:02d}: no complete validation epochs")
        continue

    best_epoch = max(
        records,
        key=lambda epoch: records[epoch]["positive_dice"],
    )

    rows.append({
        **config,
        "epochs_completed": len(records),
        "best_epoch": best_epoch,
        **records[best_epoch],
    })

rows.sort(
    key=lambda row: row["positive_dice"],
    reverse=True,
)

if not rows:
    print("No validation results available.")
    raise SystemExit(0)

output_path = RESULT_DIR / f"grid_results_{args.job_id}.csv"

with output_path.open("w") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

print("\n========== Grid Search Results ==========")

for rank, row in enumerate(rows, start=1):
    print(
        f"{rank:2d}. {row['run_name']} | "
        f"LR={float(row['learning_rate']):.1e} | "
        f"Dice weight={row['dice_weight']} | "
        f"Epoch={row['best_epoch']:2d} | "
        f"Completed={row['epochs_completed']:2d}/20 | "
        f"Positive Dice={row['positive_dice']:.5f} | "
        f"Precision={row['precision']:.5f} | "
        f"Recall={row['recall']:.5f}"
    )

print(f"\nSaved: {output_path}")

