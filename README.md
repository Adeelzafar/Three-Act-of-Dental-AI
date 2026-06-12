# Three Acts of Dental AI

**How Task Complexity Drove the Migration from CNNs to State Space Models in CBCT Segmentation**

This repository contains code and results for a controlled comparison of CNN and Transformer architectures on the [ToothFairy2](https://ditto.ing.unimore.it/toothfairy2/) dental CBCT segmentation benchmark.

## Key Finding

| Model | Type | Dice | HD95 (mm) | Parameters |
|-------|------|------|-----------|------------|
| **nnU-Net** | CNN | **0.526 ± 0.185** | **3.13** | ~31M |
| SwinUNETR | Transformer | 0.058 ± 0.020 | 13.59 | 18.3M |

nnU-Net (CNN) substantially outperforms SwinUNETR (Transformer) under matched training conditions on 44-class dental CBCT segmentation. SwinUNETR required reduced model capacity (feature size 24 vs 48) and patch-based inference due to GPU memory constraints on 24GB hardware — directly illustrating the **Scaling Wall** discussed in our paper.

## Repository Structure

```
├── train_swinunetr.py        # SwinUNETR training script (MONAI)
├── evaluate.py               # Unified evaluation: nnU-Net vs SwinUNETR
├── comparison_results.json   # Experiment results
└── README.md
```

## Experimental Setup

- **Dataset:** ToothFairy2 — 63 F-cases (full field-of-view), split 50 train / 13 validation
- **Classes:** 44 (teeth, jaws, canals, sinuses, implants)
- **nnU-Net:** `nnUNetTrainer_250epochs`, `3d_fullres`, fold 0, compile disabled
- **SwinUNETR:** MONAI v1.5.2, `use_v2=True`, feature_size=24, batch_size=1, 250 epochs
- **Hardware:** NVIDIA Quadro RTX 6000 (24GB)
- **Both models:** Dice + CE loss, no pre-training, identical data splits (seed=42)

## Reproducing Results

### Prerequisites

```bash
conda create -n toothfairy python=3.11 -y
conda activate toothfairy
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install nnunetv2 "monai[all]" SimpleITK
```

### 1. Download ToothFairy2 Dataset

Register and download from [https://ditto.ing.unimore.it/toothfairy2/](https://ditto.ing.unimore.it/toothfairy2/)

### 2. Fix dataset.json for nnU-Net

The original `dataset.json` requires two fixes for nnU-Net v2 compatibility:

```python
import json

with open("Dataset112_ToothFairy2/dataset.json", "r") as f:
    d = json.load(f)

# Fix 1: Rename key
d["channel_names"] = d.pop("channels_names")

# Fix 2: Lowercase background
d["labels"]["background"] = d["labels"].pop("Background")

# Fix 3: Set training count
d["numTraining"] = 480

# Fix 4: Remap labels to consecutive integers (0, 1, 2, ...)
sorted_items = sorted(d["labels"].items(), key=lambda x: x[1])
d["labels"] = {name: i for i, (name, _) in enumerate(sorted_items)}

with open("Dataset112_ToothFairy2/dataset.json", "w") as f:
    json.dump(d, f, indent=2)
```

After fixing `dataset.json`, remap label files to match:

```python
import SimpleITK as sitk
import numpy as np
from pathlib import Path

# Build lookup table from old->new label values
# (see evaluate.py for the full mapping)
labels_dir = Path("Dataset112_ToothFairy2/labelsTr")
for lf in sorted(labels_dir.glob("*.mha")):
    img = sitk.ReadImage(str(lf))
    arr = sitk.GetArrayFromImage(img)
    new_arr = lut[arr.astype(np.int32)]  # apply remapping
    new_img = sitk.GetImageFromArray(new_arr)
    new_img.CopyInformation(img)
    sitk.WriteImage(new_img, str(lf))
```

### 3. Train nnU-Net

```bash
export nnUNet_raw="/path/to/nnUNet_raw"
export nnUNet_preprocessed="/path/to/nnUNet_preprocessed"
export nnUNet_results="/path/to/nnUNet_results"
export nnUNet_compile=false

nnUNetv2_plan_and_preprocess -d 112 --verify_dataset_integrity
nnUNetv2_train 112 3d_fullres 0 -tr nnUNetTrainer_250epochs
```

### 4. Train SwinUNETR

```bash
CUDA_VISIBLE_DEVICES=1 python train_swinunetr.py
```

### 5. Evaluate Both Models

```bash
# First generate nnU-Net predictions
nnUNetv2_predict -d 112 -c 3d_fullres -f 0 -tr nnUNetTrainer_250epochs \
    -i $nnUNet_raw/Dataset112_ToothFairy2/imagesTr \
    -o predictions/nnunet

# Then run unified evaluation
python evaluate.py
```

## Context: The Three Acts

This experiment is part of a broader study analyzing the architectural evolution across the ToothFairy challenge series (MICCAI 2023–2025):

| Era | Challenge | Classes | Winner | Architecture |
|-----|-----------|---------|--------|-------------|
| Act I: Local Specialist | ToothFairy 1 (2023) | 1 | Liu et al. | nnU-Net |
| Act II: Scaling Ceiling | ToothFairy 2 (2024) | 42 | Kirchhoff et al. | nnU-Net (scaled) |
| Act III: Efficient Synthesizer | ToothFairy 3 (2025) | 77 | Tan et al. | U-Mamba2 (CNN-SSM) |

No pure Transformer or foundation model has ranked in the top-3 of any edition.

## Citation

```bibtex
@inproceedings{anonymous2025threeacts,
  title={Three Acts of Dental AI: How Task Complexity Drove the Migration 
         from CNNs to State Space Models in CBCT Segmentation},
  author={Anonymous},
  booktitle={MIRASOL Workshop, MICCAI},
  year={2025}
}
```

## License

This code is released for academic research purposes. The ToothFairy2 dataset is available under CC-BY-SA 4.0 license from the University of Modena and Reggio Emilia.

## Acknowledgments

- [ToothFairy Challenge](https://ditto.ing.unimore.it/toothfairy/) organizers (University of Modena)
- [nnU-Net](https://github.com/MIC-DKFZ/nnUNet) (DKFZ Heidelberg)
- [MONAI](https://monai.io/) (Project MONAI)
- [U-Mamba2](https://github.com/zhiqin1998/UMamba2) (King's College London)
