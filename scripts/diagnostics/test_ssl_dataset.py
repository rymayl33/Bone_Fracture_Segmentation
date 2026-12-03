from torch.utils.data import DataLoader
from fracture_ssl_dataset import UnlabeledFractureDataset


for ratio in [10, 20, 30]:

    dataset = UnlabeledFractureDataset(
        f"flexray_ssl/splits/unlabeled_{ratio}.csv"
    )

    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0,
    )

    batch = next(iter(loader))
    images = batch["image"]

    print(f"\nFracAtlas{ratio}")
    print(f"Dataset size: {len(dataset)}")
    print(f"Batch shape: {images.shape}")
    print(f"Data type: {images.dtype}")
    print(f"Minimum: {images.min().item():.5f}")
    print(f"Maximum: {images.max().item():.5f}")
    print(f"Sample IDs: {batch['sample_id']}")

    assert images.shape == (2, 1, 256, 256)
    assert images.isfinite().all()
    assert images.min() >= 0
    assert images.max() <= 1

print("\nAll dataset checks passed.")
