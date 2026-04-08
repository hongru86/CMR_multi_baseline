# 3D Multi-Head Cardiac Segmentation

This project performs **joint 3D NIfTI training** using:
- A shared 3D backbone network.
- Dedicated segmentation heads (multi-head) for each data source.
- Built-in support for `2ch`, `4ch`, `sa`, or custom sources.

## Core Scripts
- `train_3d_multihead.py`: Main training logic.
- `test_3d_multihead.py`: Evaluation and prediction export (`.nii.gz`).
- `run_3d.sh`: Shell entry point for one-click training/testing.
- `dataset_3d_multihead.py`: Data loading, pairing, and splitting.
- `model_3d_multihead.py`: Definition of the multi-head 3D architecture.

---

## 1. Environment Setup

Python 3.9+ is recommended.

```bash
cd 3D_seg
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch numpy scipy nibabel opencv-python
```

*Note: `test_3d_multihead.py` requires `opencv-python` (cv2).*

---

## 2. Data Structure

Default directory layout:

```text
DATA_ROOT/
  2CH_TR/
    image/
      xxx.nii.gz
    anno/
      xxx.nii.gz
  4CH_TR/
    image/
    anno/
  SAX_TR/
    image/
    anno/
  RAS_TR/
    image/
    anno/
```

Requirements:
- Image and mask files must have matching names (ignoring extensions).
- Mask values must fall within the range of `num-classes` for that specific source.

---

## 3. Training

### 3.1 Via Python (Recommended)

```bash
python train_3d_multihead.py \
  --data-root ../nas/ori_data/GK/CINE_MULTI \
  --output-dir checkpoints_3d \
  --source-order 2ch 4ch sa ras154 \
  --image-dirname image \
  --label-dirname anno \
  --num-classes-json '{"2ch":3,"4ch":5,"sa":5,"ras154":2}' \
  --input-size 64 160 160 \
  --batch-size 1 \
  --epochs 200 \
  --lr 1e-4
```

Outputs:
- **Best Weights**: `checkpoints_3d/best_model_3d_multihead.pth`
- **Logs**: `checkpoints_3d/train_log_3d_multihead.txt`

### 3.2 Via `run_3d.sh`

```bash
DATA_ROOT=../nas/ori_data/GK/CINE_MULTI \
OUTPUT_DIR=checkpoints_3d \
SOURCE_ORDER="2ch 4ch sa ras154" \
NUM_CLASSES_JSON='{"2ch":3,"4ch":5,"sa":5,"ras154":2}' \
bash run_3d.sh train
```

---

## 4. Evaluation & Export

### 4.1 Via Python (Recommended)

```bash
python test_3d_multihead.py \
  --data-root ../CINE_MULTI \
  --checkpoint checkpoints_3d/best_model_3d_multihead.pth \
  --output-dir results_3d \
  --source-order 2ch 4ch sa ras154 \
  --num-classes-json '{"2ch":3,"4ch":5,"sa":5,"ras154":2}' \
  --vis-per-source 3
```

Outputs:
- **Predicted NIfTIs**: `results_3d/*.nii.gz`
- **Visualizations**: `results_3d/visualization/<source>/*.png`
- **Metrics**: Dice, IoU, and HD95 printed per source.

---

## 5. Quick Start

```bash
cd /3D_seg

python train_3d_multihead.py \
  --data-root /path/to/CINE_MULTI \
  --output-dir files_3d \
  --source-order 2ch 4ch sa ras154 \
  --num-classes-json '{"2ch":3,"4ch":5,"sa":5,"ras154":2}'

python test_3d_multihead.py \
  --data-root /path/to/CINE_MULTI \
  --checkpoint files_3d/best_model_3d_multihead.pth \
  --output-dir results_3d_multihead \
  --source-order 2ch 4ch sa ras154 \
  --num-classes-json '{"2ch":3,"4ch":5,"sa":5,"ras154":2}'
```

---

## 6. LV_EF Batch Calculation (`calculate_lv_ef.py`)

Use this script to compute LV functional metrics from SAX segmentation masks, including:
- `LV_EDV`
- `LV_ESV`
- `LV_SV`
- `LV_EF`

### Required files
- SAX mask folder (configured by `DATA_DIR` inside the script)
- Slice mapping JSON (loaded in `read_id_slice_sax()`)

By default, `calculate_lv_ef.py` reads:
- SAX masks from `../CINE_MULTI_test/SAX_TR/anno`
- Slice info from `../CINE_MULTI_test/sax_slice_info.json`

### 🫀 Left Ventricular Ejection Fraction (LVEF) Calculation

This module calculates the LVEF based on the standard clinical formula using automated segmentation masks.

#### 1. Core Formula
The calculation follows the standard volumetric method:
$$LVEF = \frac{LV\_EDV - LV\_ESV}{LV\_EDV} \times 100\%$$

Where:
*   **$LV\_EDV$**: Left Ventricular End-Diastolic Volume (maximum volume).
*   **$LV\_ESV$**: Left Ventricular End-Systolic Volume (minimum volume).
*   **$LV\_SV$**: Left Ventricular Stroke Volume ($LV\_EDV - LV\_ESV$).

#### 2. Processing Pipeline

The calculation is performed in the following steps:

1.  **📽️ Temporal Phase Grouping**
2.  **🧮 Volume Quantification**
3.  **⚡ ED/ES Phase Identification**
4.  **📊 Final Computation**
    The script outputs the following metrics:
    *   `LV_EF`: The calculated Ejection Fraction (%).

### Run command

```bash
python calculate_lv_ef.py
```

### Outputs
- `lv_ef_results_test.json`: successful cases with LV metrics
- `lv_ef_errors.json`: failed cases and error reasons

### Notes
- The script extracts case IDs from filenames and matches them to JSON keys.
- If your IDs or paths differ, update `DATA_DIR` and `read_id_slice_sax()` in the script before running.
