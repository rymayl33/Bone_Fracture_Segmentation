from pathlib import Path
import yaml


for ratio in (10, 20, 30):
    source = Path(f"train_fracture_ssl{ratio}.yml")

    with source.open() as f:
        config = yaml.safe_load(f)

    config["experiment"]["_class"] = (
        "fracture_experiment.FractureTrainExperiment"
    )

    config["log"]["root"] = str(
        Path(
            f"flexray_supervised_control_runs/FracAtlas{ratio}"
        ).resolve()
    )

    config["log"]["wandb"]["project"] = (
        "fracatlas-flexray-supervised-control"
    )

    output = Path(
        f"train_fracture_control{ratio}.yml"
    )

    with output.open("w") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    print(f"Created {output}")