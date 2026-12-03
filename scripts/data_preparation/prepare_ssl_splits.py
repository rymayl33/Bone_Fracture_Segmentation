from pathlib import Path
import csv
import yaml

DATA_ROOT = Path("flexray_data")
OUTPUT_ROOT = Path("flexray_ssl/splits")
RATIOS = [10, 20, 30]


def load_manifest(ratio):
    path = DATA_ROOT / f"FracAtlas{ratio}" / "dataset.yml"

    with path.open() as f:
        manifest = yaml.safe_load(f)

    return manifest["samples"]


def get_split(samples, split):
    selected = [
        sample for sample in samples
        if sample["split"] == split
    ]

    result = {
        sample["sample_id"]: sample
        for sample in selected
    }

    assert len(result) == len(selected), (
        f"Duplicate sample IDs in {split}"
    )

    return result


def save_manifest(path, samples):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["sample_id", "subject_id", "image"]
        )

        writer.writeheader()
        writer.writerows(samples)


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    full_samples = load_manifest(100)

    full_train = get_split(full_samples, "train")
    full_val = get_split(full_samples, "val")
    full_test = get_split(full_samples, "test")

    train_ids = set(full_train)
    val_ids = set(full_val)
    test_ids = set(full_test)

    assert len(full_train) == 2856
    assert len(full_val) == 613
    assert len(full_test) == 613

    assert not train_ids & val_ids
    assert not train_ids & test_ids
    assert not val_ids & test_ids

    print("Full dataset:")
    print(f"  Train: {len(full_train)}")
    print(f"  Val:   {len(full_val)}")
    print(f"  Test:  {len(full_test)}")

    previous_labeled = set()

    for ratio in RATIOS:
        samples = load_manifest(ratio)

        labeled = get_split(samples, "train")
        subset_val = get_split(samples, "val")
        subset_test = get_split(samples, "test")

        labeled_ids = set(labeled)

        # Verify the original supervised split.
        assert labeled_ids <= train_ids
        assert set(subset_val) == val_ids
        assert set(subset_test) == test_ids

        # Verify nested labeled subsets.
        assert previous_labeled <= labeled_ids
        previous_labeled = labeled_ids

        # Construct the unlabeled training split.
        unlabeled_ids = train_ids - labeled_ids

        assert not labeled_ids & unlabeled_ids
        assert labeled_ids | unlabeled_ids == train_ids
        assert not unlabeled_ids & val_ids
        assert not unlabeled_ids & test_ids

        rows = []

        for sample_id in sorted(unlabeled_ids):
            sample = full_train[sample_id]

            image_path = (
                DATA_ROOT
                / "FracAtlas100"
                / sample["image"]
            )

            assert image_path.is_file(), (
                f"Missing image: {image_path}"
            )

            rows.append({
                "sample_id": sample_id,
                "subject_id": sample["subject_id"],
                "image": str(image_path.resolve()),
            })

        output_path = (
            OUTPUT_ROOT / f"unlabeled_{ratio}.csv"
        )

        save_manifest(output_path, rows)

        print(f"\nFracAtlas{ratio}:")
        print(f"  Labeled:   {len(labeled_ids)}")
        print(f"  Unlabeled: {len(unlabeled_ids)}")
        print(f"  Total:     {len(train_ids)}")
        print(f"  Val:       {len(subset_val)}")
        print(f"  Test:      {len(subset_test)}")
        print("  Split checks: PASSED")
        print(f"  Saved: {output_path}")

    print("\nAll SSL splits created successfully.")


if __name__ == "__main__":
    main()
