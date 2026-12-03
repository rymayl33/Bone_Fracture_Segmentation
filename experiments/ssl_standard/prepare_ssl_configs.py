from pathlib import Path
import yaml


for ratio in [10, 20, 30]:

    source = Path(f"train_fracture{ratio}.yml")

    with source.open() as f:
        config = yaml.safe_load(f)

    config["experiment"]["_class"] = (
        "fracture_ssl_experiment.FractureSSLExperiment"
    )

    config["train"]["epochs"] = 20

    config["train"]["ema"] = {
        "enabled": True,
        "decay": 0.99,
        "start_after_steps": 0,
        "update_every": 1,
    }

    config["log"]["root"] = str(
        Path(
            f"flexray_ssl_runs/FracAtlas{ratio}"
        ).resolve()
    )

    config["log"]["wandb"]["project"] = (
        "fracatlas-flexray-ssl"
    )

    config.pop("initialization", None)

    output = Path(f"train_fracture_ssl{ratio}.yml")

    with output.open("w") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    print(f"Created {output}")
