import torch

from model import MultiDatasetResUNetPlusPlus
from config import DATASET_CONFIGS, DEFAULT_FILTERS
from postprocess import decode_with_rules


def main():
    model = MultiDatasetResUNetPlusPlus(in_channels=3, filters=DEFAULT_FILTERS)
    model.eval()

    with torch.no_grad():
        for dtype, cfg in DATASET_CONFIGS.items():
            x = torch.randn(2, 3, 256, 256)
            fg_logits = model(x, dtype)
            pred = decode_with_rules(fg_logits, cfg['postprocess_rules'])
            print(
                f"{dtype}: fg_logits={tuple(fg_logits.shape)}, "
                f"pred={tuple(pred.shape)}, classes=[0..{cfg['num_classes'] - 1}]"
            )


if __name__ == '__main__':
    main()
