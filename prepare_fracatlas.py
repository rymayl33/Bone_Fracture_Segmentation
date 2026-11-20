"""Export FracAtlas COCO polygons and existing splits for FleXray packaging.
Run in project root containing FracAtlas/ and processed/splits/.
"""
import argparse, json
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageDraw


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path.cwd())
    p.add_argument('--out',type=Path,default=Path('flexray_data'))
    p.add_argument('--percent',type=int,choices=[10,20,30,100],required=True)
    args=p.parse_args()
    root=args.root.resolve(); out=args.out.resolve()/f'FracAtlas{args.percent}'
    (out/'images').mkdir(parents=True,exist_ok=True)
    (out/'masks').mkdir(parents=True,exist_ok=True)
    annotation=root/'FracAtlas/Annotations/COCO JSON/COCO_fracture_masks.json'
    coco=json.loads(annotation.read_text())
    by_name={x['file_name']:x for x in coco['images']}
    by_id=defaultdict(list)
    for ann in coco['annotations']: by_id[ann['image_id']].append(ann)
    paths={p.name:p for folder in ['Fractured','Non_fractured'] for p in (root/'FracAtlas/images'/folder).iterdir() if p.suffix.lower() in ('.jpg','.jpeg','.png')}
    splits={'train':pd.read_csv(root/f'processed/labeled_subsets/train_{args.percent}pct.csv'),
            'val':pd.read_csv(root/'processed/splits/val.csv'),
            'test':pd.read_csv(root/'processed/splits/test.csv')}
    samples=[]; seen=set(); counts={}
    for split,df in splits.items():
        counts[split]=len(df)
        for filename in df['image_id']:
            if filename=='IMG0002628.jpg': raise ValueError('Excluded mismatched image appears in splits')
            if filename in seen: raise ValueError(f'Duplicate across splits: {filename}')
            seen.add(filename)
            with Image.open(paths[filename]) as im: image=im.convert('L')
            w,h=image.size
            mask=Image.new('L',(w,h),0); draw=ImageDraw.Draw(mask)
            info=by_name.get(filename)
            if info:
                if (info['width'],info['height'])!=(w,h): raise ValueError(filename)
                for ann in by_id[info['id']]:
                    for poly in ann.get('segmentation',[]):
                        if isinstance(poly,list) and len(poly)>=6 and len(poly)%2==0:
                            draw.polygon(list(zip(poly[::2],poly[1::2])),fill=1)
                        elif not isinstance(poly,list):
                            raise ValueError(f'Unsupported COCO RLE annotation in {filename}')
            stem=Path(filename).stem
            image.save(out/'images'/f'{stem}.png')
            mask.save(out/'masks'/f'{stem}.png')
            samples.append({'sample_id':stem,'subject_id':stem,'split':split,
                            'image':f'images/{stem}.png','label':f'masks/{stem}.png'})
    manifest={'schema_version':1,'dataset_name':f'FracAtlas{args.percent}',
              'dataset_type':'xray-seg','stored_labels':{0:'background',1:'fracture'},
              'preprocessing':{'intensity':'per_image_minmax','pad_to_square':True,'output_size':[256,256]},
              'samples':samples}
    (out/'dataset.yml').write_text(yaml.safe_dump(manifest,sort_keys=False))
    print('Exported',counts,'to',out)
    print('WARNING: subject_id=image ID; verify patient-level independence if patient IDs exist.')

if __name__=='__main__': main()
