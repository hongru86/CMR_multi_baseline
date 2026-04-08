# config.py
# Dataset-specific configurations for multi-dataset cardiac MRI segmentation.

DATASET_CONFIGS = {
    '2ch': {
        'num_classes': 4,
        'class_labels': [0, 1, 2, 3],
        'data_root': '/home/qutaiping/nas/ori_data/GK/AZLGE/2ch/resized_data',
        'description': '2-chamber view (AZLGE), 4 classes: background + 3 structures',
    },
    '4ch': {
        'num_classes': 5,
        'class_labels': [0, 1, 2, 3, 4],
        'data_root': '/home/qutaiping/nas/ori_data/GK/AZLGE/4ch/resized_data',
        'description': '4-chamber view (AZLGE), 5 classes: background + 4 structures',
    },
    'sa': {
        'num_classes': 5,
        'class_labels': [0, 1, 2, 3, 4],
        'data_root': '/home/qutaiping/nas/ori_data/GK/AZLGE/sa/resized_data',
        'description': 'Short-axis view (AZLGE), 5 classes: background + 4 structures',
    },
    'ras154': {
        'num_classes': 2,
        'class_labels': [0, 1],
        'data_root': '/home/qutaiping/nas/ori_data/GK/RAS_154/resized',
        'description': 'RAS-154 dataset, 2 classes: background + foreground',
    },
}

# ─── Training hyper-parameters (defaults, overridable via argparse) ───────────
DEFAULT_IMAGE_SIZE  = 256        # H × W after resize
DEFAULT_IN_CHANNELS = 3          # 3 consecutive slices → pseudo-RGB
DEFAULT_FILTERS     = [32, 64, 128, 256, 512]
DEFAULT_BATCH_SIZE  = 4
DEFAULT_LR          = 1e-4
DEFAULT_EPOCHS      = 100
DEFAULT_VAL_SPLIT   = 0.2        # fraction of data used for validation
DEFAULT_CHECKPOINT_DIR = 'checkpoints'
