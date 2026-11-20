# FracAtlas → FleXray starter

This bundle **exports real images/masks and packages them** but the training YAML is a **template, not a validated executable fracture protocol**. The official packaged protocol `all_structures_flexray_v4` contains anatomical labels, not `fracture`. Do **not** alias fractures to an anatomical label. `--replace-head` alone does not register a new protocol.

## Install

```bash
python -m pip install 'flexray[train]' pandas pillow pyyaml
```

## Export (run in the original project directory)

```bash
python /path/to/prepare_fracatlas.py --root "$PWD" --out "$PWD/flexray_data" --percent 100
```

Repeat with 10, 20, 30. The export uses existing nested subset CSVs and original val/test splits. It preserves original grayscale pixels and COCO polygon masks, then lets the official packager perform pad-to-square + 256 resize.

## Package

```bash
fxr-dataset validate flexray_data/FracAtlas100/dataset.yml
fxr-dataset pack flexray_data/FracAtlas100/dataset.yml "$PWD/flexray_packed/FracAtlas100"
fxr-dataset check "$PWD/flexray_packed/FracAtlas100"
```

## Critical blocker before training

The example `train_fracture_TEMPLATE.yml` refers to `fracture_binary`, a *placeholder*. FleXray's documentation establishes that the bundled protocol is `all_structures_flexray_v4` and custom datasets map into that protocol. It does not document a complete procedure for registering a new fracture-only protocol. Check the installed `fxr.protocols` loader and packaged YAML schema, create and register a protocol with `background` and `fracture`, and validate `fxr-train ... --dry-run --smoke-data` **before** submitting a GPU job. The provided `dataset_spec` argument in the Slurm template likewise requires a matching fracture-specific spec; do not invent aliases. If the installed release does not support external custom protocols, a small custom PyTorch fine-tuning wrapper around `fxr.models.UNet` and the released backbone weights is required instead.

Use the released model's exact architecture and normalization, ensure one fracture output (plus background if required by the protocol), and test loss and logits shapes before a long run. The full checkpoint selection by *positive-only Dice* and test reporting from your old baseline are **not implemented** in this starter: FleXray's default validation may use different averaging. Keep the held-out test split untouched until final evaluation.

For the 10/20/30% experiments, use separate dataset names (`FracAtlas10`, etc.), matching configuration dataset keys and distinct run roots. Reinitialize each experiment from the same pretrained checkpoint, not the previous ratio's fine-tuned model.

Patient-level split integrity cannot be verified from image IDs alone. Also check COCO RLE annotations (this exporter only handles polygon annotations, matching your original baseline).

References:
- https://github.com/VictorButoi/FleXray/blob/main/docs/datasets.md
- https://github.com/VictorButoi/FleXray/blob/main/docs/protocols.md
- https://github.com/VictorButoi/FleXray/blob/main/docs/training.md
- https://github.com/VictorButoi/FleXray/tree/main/examples/custom_dataset
