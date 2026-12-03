from pathlib import Path
import yaml


for ratio in (10, 20, 30):
    source = Path(f"train_fracture_ssl{ratio}.yml")

    with source.open() as f:
        config = yaml.safe_load(f)

    config["experiment"]["_class"] = (
        "fracture_ssl_balanced_experiment."
        "FractureBalancedSSLExperiment"
    )

    config["log"]["root"] = str(
        Path(
            f"flexray_ssl_balanced_runs/FracAtlas{ratio}"
        ).resolve()
    )

    config["log"]["wandb"]["project"] = (
        "fracatlas-flexray-ssl-balanced"
    )

    output = Path(
        f"train_fracture_ssl_balanced{ratio}.yml"
    )

    with output.open("w") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    print(f"Created {output}")
