# 2D_seg Multi-Dataset ResUNet++ Training & Evaluation

This project is designed for **joint training on 4 cardiac MRI datasets**: `2ch`, `4ch`, `sa`, and `ras154`.
The model uses a **Shared Encoder + Dataset-Specific Decoder Heads** architecture, with round-robin data loading during training.

## 1. Project Structure

- `train.py`: Main training script (saves best models and logs).
- `test.py`: Evaluation script (calculates Dice, IoU, and HD95).
- `quick_sanity_check.py`: Rapid forward-pass validation (verifies shapes and logic).
- `config.py`: Configuration for data paths, class counts, sampling weights, losses, and post-processing.
- `dataset.py`: NIfTI data loading and slicing logic.
- `postprocess.py`: Decodes foreground logits into final multi-class labels.

## 2. Environment Setup

Python 3.10+ is recommended (3.9+ is also supported).

```bash
cd 2D_seg
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Data Preparation

Each `data_root` defined in `config.py` should follow this structure:

```text
<data_root>/
  image/
    *.nii.gz
  anno/
    *.nii.gz
```

Ensure that image and segmentation filenames match exactly (paired).

### Path Configuration
Check `config.py` to ensure `DATASET_CONFIGS[*]['data_root']` points to your local data. Typical paths involve:
- `2ch` (2CH): `../LGE_MULTI_train/2CH_TR`
- `4ch` (4CH): `../LGE_MULTI_train/4CH_TR`
- `sa` (SAX): `../LGE_MULTI_train/SAX_TR`
- `ras154` (RAS): `../LGE_MULTI_train/RAS_TR`

## 4. Quick Sanity Check (Recommended)

Run this to verify the model forward pass and decoding logic without loading real data.

```bash
python quick_sanity_check.py
```

## 5. Training

### 5.1 Minimal Command

```bash
python train.py --device cuda:0
```

### 5.2 Recommended Command

```bash
python train.py \
  --epochs 100 \
  --batch_size 4 \
  --lr 1e-4 \
  --image_size 256 \
  --num_workers 4 \
  --val_split 0.2 \
  --device cuda:0 \
  --use_weighted_sampler \
  --checkpoint_dir checkpoints
```

### 5.3 Outputs

- **Best Model**: `<checkpoint_dir>/best_model.pth`
- **Training Log**: `<checkpoint_dir>/train_log.csv`

## 6. Testing / Evaluation

> **Note**: `test.py` defaults to `checkpoints/best_model.pth`. Use the `--checkpoint` argument if your model is elsewhere.

```bash
python test.py \
  --checkpoint checkpoints/best_model.pth \
  --image_size 256 \
  --batch_size 4 \
  --num_workers 4
```

## 7. Visualization

```bash
python test.py \
  --checkpoint checkpoints/best_model.pth \
  --visualize \
  --vis_samples 4 \
  --vis_output_dir vis_results
```
This saves visual comparisons for 2ch, 4ch, and sa datasets.

## 8. Argument Overview

### `train.py`
- `--device`: `cuda:0`, `cuda:1`, or `cpu`.
- `--use_weighted_sampler`: Enables weighted sampling based on slice complexity (useful for imbalanced classes).
- `--bce_weight`, `--dice_weight`: Coefficients for the combined loss.
- `--checkpoint_dir`: Directory for model and log outputs.

### `test.py`
- `--checkpoint`: Path to the `.pth` file for evaluation.
- `--val_split`, `--seed`: Should match training settings for consistent validation split.
- `--voxel_spacing`: Voxel spacing (in mm) for HD95 calculation (default: 1.0).


## 9. Quickstart Example

```bash
# 1. Verify logic
python quick_sanity_check.py
# 2. Start training
python train.py --device cuda:0 --use_weighted_sampler --checkpoint_dir checkpoints
# 3. Evaluate
python test.py --checkpoint checkpoints/best_model.pth --batch_size 4
```

## 10. LGE Mass Utility (`calculate_lge_mass.py`)

This utility calculates scar-related mass statistics from all `.nii.gz` masks in one folder.

### What it computes
- **Target label**: `label == 3`
- **Volume**: voxel count × voxel spacing (`mm^3`) converted to `ml`
- **Mass**: `volume_ml × 1.05 g/ml`
- **Output fields**: `scar_quality` and `LGE_SA_Label3_Mass`

### Input and output
- **Input folder**: set by `--input_dir` (default is defined inside the script)
- **Output file**: CSV set by `--output_csv`

### Run example

```bash
python calculate_lge_mass.py \
  --input_dir ../LGE_MULTI_test/SAX_TR/anno \
  --output_csv lge_mass_test.csv
```

### Output format
The CSV contains one row per mask file with:
- `file_name`
- `file_path`
- `scar_quality`
- `LGE_SA_Label3_Mass`

---
