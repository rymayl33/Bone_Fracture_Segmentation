"""Export FracAtlas COCO masks and existing splits for FleXray."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image, ImageDraw, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True


def main():
    # Command-line options
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--out', type=Path, default=Path('flexray_data'))
    parser.add_argument('--percent', type=int, choices=[10, 20, 30, 100], required=True)
    args = parser.parse_args()

    root = args.root.resolve()
    out = args.out.resolve() / f'FracAtlas{args.percent}'
    (out / 'images').mkdir(parents=True, exist_ok=True)
    (out / 'masks').mkdir(parents=True, exist_ok=True)

    # Load COCO annotations and index them by image name / image ID
    annotation = root / 'FracAtlas/Annotations/COCO JSON/COCO_fracture_masks.json'
    coco = json.loads(annotation.read_text())
    by_name = {img['file_name']: img for img in coco['images']}

    by_id = defaultdict(list)
    for ann in coco['annotations']:
        by_id[ann['image_id']].append(ann)

    # Locate original X-ray images
    paths = {
        path.name: path
        for folder in ['Fractured', 'Non_fractured']
        for path in (root / 'FracAtlas/images' / folder).iterdir()
        if path.suffix.lower() in ('.jpg', '.jpeg', '.png')
    }

    # Reuse the saved labeled subset and validation/test splits
    splits = {
        'train': pd.read_csv(root / f'processed/labeled_subsets/train_{args.percent}pct.csv'),
        'val': pd.read_csv(root / 'processed/splits/val.csv'),
        'test': pd.read_csv(root / 'processed/splits/test.csv'),
    }

    samples = []
    seen = set()
    counts = {}

    # Export each image and its binary fracture mask
    for split, df in splits.items():
        counts[split] = len(df)

        for filename in df['image_id']:
            if filename == 'IMG0002628.jpg':
                raise ValueError('Excluded mismatched image appears in splits')
            if filename in seen:
                raise ValueError(f'Duplicate across splits: {filename}')
            seen.add(filename)

            with Image.open(paths[filename]) as im:
                image = im.convert('L')

            width, height = image.size
            mask = Image.new('L', (width, height), 0)
            draw = ImageDraw.Draw(mask)
            info = by_name.get(filename)

            # Draw each fracture polygon onto the binary mask
            if info:
                if (info['width'], info['height']) != (width, height):
                    raise ValueError(filename)

                for ann in by_id[info['id']]:
                    for poly in ann.get('segmentation', []):
                        if isinstance(poly, list) and len(poly) >= 6 and len(poly) % 2 == 0:
                            draw.polygon(list(zip(poly[::2], poly[1::2])), fill=1)
                        elif not isinstance(poly, list):
                            raise ValueError(f'Unsupported COCO RLE annotation in {filename}')

            # Save full-resolution PNGs; FleXray packaging handles resizing
            stem = Path(filename).stem
            image.save(out / 'images' / f'{stem}.png')
            mask.save(out / 'masks' / f'{stem}.png')

            samples.append({
                'sample_id': stem,
                'subject_id': stem,
                'split': split,
                'image': f'images/{stem}.png',
                'label': f'masks/{stem}.png',
            })

    # Describe the exported dataset for FleXray packaging
    manifest = {
        'schema_version': 1,
        'dataset_name': f'FracAtlas{args.percent}',
        'dataset_type': 'xray-seg',
        'stored_labels': {0: 'background', 1: 'fracture'},
        'preprocessing': {
            'intensity': 'per_image_minmax',
            'pad_to_square': True,
            'output_size': [256, 256],
        },
        'samples': samples,
    }

    (out / 'dataset.yml').write_text(yaml.safe_dump(manifest, sort_keys=False))
    print('Exported', counts, 'to', out)
    print('WARNING: subject_id=image ID; verify patient-level independence if patient IDs exist.')


if __name__ == '__main__':
    main()
