from pathlib import Path
import yaml


for ratio in (10, 20, 30):
    source = Path(f"train_fracture_ssl{ratio}.yml")

    with source.open() as f:
        config = yaml.safe_load(f)

    config["experiment"]["_class"] = (
        "fracture_ssl_partial_experiment."
        "FracturePartialSSLExperiment"
    )

    config["log"]["root"] = str(
        Path(
            f"flexray_ssl_partial_runs/FracAtlas{ratio}"
        ).resolve()
    )

    config["log"]["wandb"]["project"] = (
        "fracatlas-flexray-ssl-partial"
    )

    output = Path(
        f"train_fracture_ssl_partial{ratio}.yml"
    )

    with output.open("w") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    print(f"Created {output}")
