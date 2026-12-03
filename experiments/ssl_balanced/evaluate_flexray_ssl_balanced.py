from pathlib import Path 
import csv 
import torch 
import yaml 
from fxr.datasets import build_multimodal_datasets 
from fracture_ssl_balanced_experiment import FractureBalancedSSLExperiment 

EXPECTED_VAL_DICE = {
    "FracAtlas10": 0.30900,
    "FracAtlas20": 0.34714,
    "FracAtlas30": 0.39057,
}

METRICS = [ 
    "loss", 
    "dice", 
    "iou", 
    "positive_dice", 
    "positive_iou", 
    "precision", 
    "recall", 
] 

def evaluate(dataset_name, info):
    checkpoint = Path(info["checkpoint"]).resolve() 
    run_dir = checkpoint.parent.parent 
    epoch = info["epoch"] - 1 

    print(f"\n{'=' * 60}") 
    print(f"Evaluating {dataset_name}") 
    print(f"Checkpoint: {checkpoint}") 
    print(f"{'=' * 60}", flush=True) 

    with FractureBalancedSSLExperiment(
        path=str(run_dir), 
        set_seed=True, 
        load_data=True, 
        load_optim=False, 
    ) as experiment:

        # Restore the selected checkpoint.
        experiment.load(tag=checkpoint.stem)

        # Reproduce validation results.
        val_metrics = experiment.run_phase("val", epoch) 
        
        expected = EXPECTED_VAL_DICE[dataset_name] 
        actual = val_metrics["positive_dice"] 

        print(f"Expected validation Dice: {expected:.5f}") 
        print(f"Actual validation Dice: {actual:.5f}") 

        if abs(actual - expected) > 0.001:
            raise RuntimeError( f"Validation sanity check failed for {dataset_name}" )

        # Construct test datasets using FleXray's native builder.
        config = experiment.config.to_dict() 

        selected = { 
            key: section 
              for key, section in config["data"].items() 
            if key in ("Xray", "CT")
        }
        
        experiment.dataset_bundle.close()

        test_bundle = build_multimodal_datasets( 
            selected, 
            include_validation=True, 
            val_split="test", 
        )
        
        try:
            experiment.dataset_bundle = test_bundle
            experiment.train_datasets = dict(test_bundle.train)
            experiment.val_datasets = dict(test_bundle.val)
            experiment.modalities = dict(test_bundle.modalities)

            experiment._channel_source_names = (
                experiment._collect_channel_source_names()
            )
            experiment._projection_cache.clear()

            test_size = len(
                experiment.val_datasets[dataset_name]
            )

            print(f"Test images: {test_size}", flush=True)

            if test_size != 613:
                raise RuntimeError(
                    f"Expected 613 test images, found {test_size}"
                )

            experiment.build_dataloader()
            experiment.test_dl = experiment.val_dl

            test_metrics = experiment.run_phase("test", epoch)

        finally:
            test_bundle.close()

    torch.cuda.empty_cache() 

    return { 
        "dataset": dataset_name, 
        "best_epoch": info["epoch"], 
        **{
            f"val_{metric}": val_metrics[metric] 
            for metric in METRICS
        },
        **{ 
            f"test_{metric}": test_metrics[metric] 
            for metric in METRICS
        },
    }

def main(): 
    with open("flexray_ssl_balanced_best_checkpoints.yml") as f: 
        checkpoints = yaml.safe_load(f) 

    output_path = Path("flexray_ssl_balanced_results.csv") 

    fields = [
        "dataset", 
        "best_epoch", 
        *[f"val_{metric}" for metric in METRICS], 
        *[f"test_{metric}" for metric in METRICS],
    ] 

    with output_path.open("w", newline="") as f: 

        writer = csv.DictWriter(f, fieldnames=fields) 
        writer.writeheader() 

        for dataset_name, info in checkpoints.items():
            result = evaluate(dataset_name, info) 
            writer.writerow(result) 
            f.flush() 

    print(f"\nResults saved to {output_path}")

if __name__ == "__main__":
    main()
