
from pathlib import Path
import csv
import yaml

ROOT = Path.cwd().resolve()

SEEDS = [42, 123, 2026, 340, 1337]

RATIOS = {
    "supervised": [10, 20, 30, 100],
    "supervised_control": [10, 20, 30],
    "ssl_standard": [10, 20, 30],
    "ssl_balanced": [10, 20, 30],
    "ssl_partial": [10, 20, 30],
}

EXPERIMENT_DIR = ROOT / "experiments/multiseed"
RESULTS_DIR = ROOT / "results/multiseed"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def get_source_config(method, ratio):
    if method == "supervised":
        filename = (
            "train_fracture.yml"
            if ratio == 100
            else f"train_fracture{ratio}.yml"
        )

    elif method == "supervised_control":
        filename = f"train_fracture_control{ratio}.yml"

    elif method == "ssl_standard":
        filename = f"train_fracture_ssl{ratio}.yml"

    elif method == "ssl_balanced":
        filename = f"train_fracture_ssl_balanced{ratio}.yml"

    elif method == "ssl_partial":
        filename = f"train_fracture_ssl_partial{ratio}.yml"

    else:
        raise ValueError(method)

    return ROOT / "experiments" / method / "configs" / filename


def generate_configs(method, ratios):
    config_dir = EXPERIMENT_DIR / "configs" / method
    config_dir.mkdir(parents=True, exist_ok=True)

    rows = []

    # Seed-first ordering prioritizes the first three seeds
    # across every labeled percentage.
    for seed in SEEDS:
        for ratio in ratios:

            source = get_source_config(method, ratio)

            with source.open() as f:
                config = yaml.safe_load(f)

            run_name = f"FracAtlas{ratio}_seed{seed}"

            config["experiment"]["seed"] = seed

            config["train"]["epochs"] = 20
            config["train"]["eval_freq"] = 1

            config["optim"]["lr"] = 3e-4
            config["optim"]["weight_decay"] = 1e-4

            combo = config["loss_func"]["losses"][
                "standard_seg"
            ]["_combo_class"]

            combo["SoftDiceLoss"]["weight"] = 1.0
            combo["CrossEntropyLoss"]["weight"] = 1.0

            config["log"]["root"] = str(
                ROOT / "runs/multiseed" / method / run_name
            )

            config["log"]["wandb"]["project"] = (
                f"fracatlas-multiseed-{method}"
            )

            config["log"]["wandb"]["mode"] = "offline"

            config.pop("initialization", None)

            config_path = config_dir / f"{run_name}.yml"

            with config_path.open("w") as f:
                yaml.safe_dump(
                    config,
                    f,
                    sort_keys=False,
                )

            rows.append({
                "task_id": len(rows),
                "ratio": ratio,
                "seed": seed,
                "run_name": run_name,
                "config": str(config_path.relative_to(ROOT)),
            })

            print(f"Created: {method}/{config_path.name}")

    manifest = RESULTS_DIR / f"{method}_runs.csv"

    with manifest.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"{method}: {len(rows)} configurations")

    return len(rows)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "methods",
        nargs="*",
        choices=list(RATIOS),
    )

    args = parser.parse_args()

    methods = args.methods or list(RATIOS)

    total = 0

    for method in methods:
        total += generate_configs(
            method,
            RATIOS[method],
        )

    expected = sum(
        len(SEEDS) * len(RATIOS[method])
        for method in methods
    )

    assert total == expected

    print(f"\nSuccessfully generated {total} configurations")
