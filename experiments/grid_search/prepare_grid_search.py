from pathlib import Path
from itertools import product
import csv
import yaml

ROOT = Path(__file__).resolve().parents[2]

BASE_CONFIG = (
    ROOT / "experiments/supervised/configs/train_fracture.yml"
)

CONFIG_DIR = ROOT / "experiments/grid_search/configs"
RUN_DIR = ROOT / "runs/grid_search"
RESULT_DIR = ROOT / "results/grid_search"

CONFIG_DIR.mkdir(parents=True, exist_ok=True)
RUN_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

learning_rates = [1e-5, 5e-5, 1e-4, 3e-4]
dice_weights = [1.0, 2.0, 5.0]

rows = []

for run_id, (lr, dice_weight) in enumerate(
    product(learning_rates, dice_weights)
):
    with BASE_CONFIG.open() as f:
        config = yaml.safe_load(f)

    run_name = f"grid_{run_id:02d}"

    config["train"]["epochs"] = 20
    config["train"]["eval_freq"] = 1
    config["experiment"]["seed"] = 42

    config["optim"]["lr"] = lr

    losses = config["loss_func"]["losses"]
    combo = losses["standard_seg"]["_combo_class"]

    combo["SoftDiceLoss"]["weight"] = dice_weight
    combo["CrossEntropyLoss"]["weight"] = 1.0

    config["log"]["root"] = str(RUN_DIR / run_name)
    config["log"]["wandb"]["project"] = "fracatlas-flexray-grid"
    config["log"]["wandb"]["mode"] = "offline"

    config.pop("initialization", None)

    config_path = CONFIG_DIR / f"{run_name}.yml"

    with config_path.open("w") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    rows.append({
        "run_id": run_id,
        "run_name": run_name,
        "learning_rate": lr,
        "dice_weight": dice_weight,
        "bce_weight": 1.0,
        "config": str(config_path.relative_to(ROOT)),
    })

    print(
        f"{run_name}: lr={lr:.1e}, "
        f"dice_weight={dice_weight}"
    )

with (RESULT_DIR / "grid_configurations.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

print(f"\nGenerated {len(rows)} configurations.")

