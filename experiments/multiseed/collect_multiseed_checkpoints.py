
from pathlib import Path
import argparse
import csv
import re
import yaml

ROOT = Path.cwd().resolve()
RESULTS = ROOT / "results/multiseed"
LOGS = ROOT / "output_logs"

parser = argparse.ArgumentParser()
parser.add_argument(
    "method",
    choices=[
        "supervised",
        "supervised_control",
        "ssl_standard",
        "ssl_balanced",
        "ssl_partial",
    ],
)
args = parser.parse_args()

METHOD = args.method

manifest_path = RESULTS / f"{METHOD}_runs.csv"

with manifest_path.open() as f:
    expected_runs = {
        row["run_name"]: row
        for row in csv.DictReader(f)
    }

# Extract validation metric blocks.
epoch_pattern = re.compile(
    r"^Epoch\s+(\d+)\s*\|\s*VAL\s*\n"
    r"((?:[ \t]+[^\n]+\n?)+)",
    re.MULTILINE,
)

metric_pattern = re.compile(
    r"^\s*([a-zA-Z_]+):\s*"
    r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
    re.MULTILINE,
)

run_path_pattern = re.compile(
    r"Run data is saved locally in (.+?)/wandb/"
)

selected = {}
all_epochs = []

for log_path in sorted(LOGS.glob("flexray_multiseed_*.log")):

    text = log_path.read_text(errors="replace")

    method_match = re.search(
        r"^Method:\s*(\S+)", text, re.MULTILINE
    )

    name_match = re.search(
        r"^Run name:\s*(\S+)", text, re.MULTILINE
    )

    if not method_match or not name_match:
        continue

    if method_match.group(1) != METHOD:
        continue

    run_name = name_match.group(1)

    if run_name not in expected_runs:
        continue

    # Reject incomplete or failed training attempts.
    if not re.search(r"^Finished:", text, re.MULTILINE):
        print(f"SKIP incomplete: {log_path.name}")
        continue

    path_match = run_path_pattern.search(text)

    if not path_match:
        print(f"SKIP missing run path: {log_path.name}")
        continue

    run_dir = Path(path_match.group(1)).resolve()

    expected_root = (
        ROOT / "runs/multiseed" / METHOD / run_name
    ).resolve()

    if run_dir.parent != expected_root:
        raise RuntimeError(
            f"Unexpected run directory: {run_dir}"
        )

    epoch_metrics = {}

    for match in epoch_pattern.finditer(text):
        epoch = int(match.group(1))

        metrics = {
            key: float(value)
            for key, value in metric_pattern.findall(
                match.group(2)
            )
        }

        if "positive_dice" in metrics:
            # Deduplicates repeated EMA validation output.
            epoch_metrics[epoch] = metrics

    if set(epoch_metrics) != set(range(1, 21)):
        print(f"SKIP missing validation epochs: {run_name}")
        continue

    checkpoint_dir = run_dir / "checkpoints"

    if not all(
        (checkpoint_dir / f"epoch_{i:04d}.pt").is_file()
        for i in range(20)
    ):
        print(f"SKIP missing checkpoints: {run_name}")
        continue

    # Select highest validation positive Dice.
    # Ties favor the earlier epoch.
    best_epoch = max(
        epoch_metrics,
        key=lambda e: (
            epoch_metrics[e]["positive_dice"], -e
        ),
    )

    best_metrics = epoch_metrics[best_epoch]

    checkpoint = (
        checkpoint_dir / f"epoch_{best_epoch - 1:04d}.pt"
    )

    row = expected_runs[run_name]

    if run_name in selected:
        raise RuntimeError(
            f"Multiple completed attempts for {run_name}. "
            "Resolve the duplicate before continuing."
        )

    selected[run_name] = {
        "ratio": int(row["ratio"]),
        "seed": int(row["seed"]),
        "epoch": best_epoch,
        "checkpoint": str(checkpoint.relative_to(ROOT)),
        "expected_val_dice": best_metrics["positive_dice"],
        "validation_metrics": best_metrics,
        "log": str(log_path.relative_to(ROOT)),
    }

    for epoch, metrics in sorted(epoch_metrics.items()):
        all_epochs.append({
            "method": METHOD,
            "run_name": run_name,
            "ratio": int(row["ratio"]),
            "seed": int(row["seed"]),
            "epoch": epoch,
            **metrics,
        })

    print(
        f"PASS {run_name:25s} "
        f"epoch={best_epoch:2d} "
        f"positive_dice={best_metrics['positive_dice']:.5f}"
    )

selected = dict(sorted(
    selected.items(),
    key=lambda item: (
        item[1]["ratio"],
        item[1]["seed"],
    ),
))

output = RESULTS / f"{METHOD}_best_checkpoints.yml"

with output.open("w") as f:
    yaml.safe_dump(selected, f, sort_keys=False)

# Save complete validation histories for later plotting.
if all_epochs:
    fields = list(dict.fromkeys(
        key for row in all_epochs for key in row
    ))

    history_path = RESULTS / f"{METHOD}_validation_history.csv"

    with history_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_epochs)

# Save best-checkpoint summary.
summary_path = RESULTS / f"{METHOD}_best_checkpoints.csv"

summary_rows = []

for name, entry in selected.items():
    summary_rows.append({
        "run_name": name,
        "ratio": entry["ratio"],
        "seed": entry["seed"],
        "epoch": entry["epoch"],
        **entry["validation_metrics"],
        "checkpoint": entry["checkpoint"],
    })

if summary_rows:
    fields = list(dict.fromkeys(
        key for row in summary_rows for key in row
    ))

    with summary_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)

missing = sorted(set(expected_runs) - set(selected))

print("\n========== Collection Summary ==========")
print(f"Method: {METHOD}")
print(f"Completed: {len(selected)}/{len(expected_runs)}")
print(f"Manifest: {output}")

if missing:
    print("\nMissing completed runs:")
    for name in missing:
        print(f"  {name}")

if METHOD == "supervised":
    required = {
        name for name, row in expected_runs.items()
        if int(row["ratio"]) < 100
    }

    ready = required.issubset(selected)

    print(
        "\nReady for continuation training:",
        "YES" if ready else "NO",
    )

