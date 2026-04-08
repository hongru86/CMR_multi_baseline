# test.py
# Evaluation script: loads the best joint checkpoint and reports
# per-class Dice + IoU for every dataset type separately.
#
# Usage (on server):
#   python test.py \
#       --checkpoint checkpoints/best_model.pth \
#       --image_size 256 \
#       --batch_size 4  \
#       --num_workers 4

import argparse
import torch
from torch.utils.data import DataLoader

from model   import MultiDatasetResUNetPlusPlus
from dataset import NIfTISegDataset, make_split_datasets
from metrics import dice_score, iou_score, mean_dice, mean_iou
from config  import DATASET_CONFIGS, DEFAULT_FILTERS


# ─── Argument parser ─────────────────────────────────────────────────────────
def get_args():
    p = argparse.ArgumentParser(description='Evaluate multi-dataset ResUNet++')
    p.add_argument('--checkpoint',  type=str, default='checkpoints/best_model.pth')
    p.add_argument('--image_size',  type=int, default=256)
    p.add_argument('--batch_size',  type=int, default=4)
    p.add_argument('--val_split',   type=float, default=0.2)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--seed',        type=int, default=42)
    return p.parse_args()


# ─── Per-dataset evaluation ───────────────────────────────────────────────────
@torch.no_grad()
def evaluate_dataset(model, dataloader, dtype, num_classes, device):
    """
    Run inference on a single dataset's test loader.

    Returns:
        dice_per_class : List[float], length = num_classes
        iou_per_class  : List[float], length = num_classes
    """
    model.eval()
    dice_accum = [0.0] * num_classes
    iou_accum  = [0.0] * num_classes
    n_batches  = 0

    for images, masks, _ in dataloader:
        images = images.to(device)
        masks  = masks.to(device)

        logits = model(images, dtype)
        preds  = logits.argmax(dim=1)   # (B, H, W)

        dc  = dice_score(preds, masks, num_classes)
        iou = iou_score(preds,  masks, num_classes)

        for c in range(num_classes):
            dice_accum[c] += dc[c]
            iou_accum[c]  += iou[c]
        n_batches += 1

    if n_batches == 0:
        return dice_accum, iou_accum

    dice_per_class = [v / n_batches for v in dice_accum]
    iou_per_class  = [v / n_batches for v in iou_accum]
    return dice_per_class, iou_per_class


# ─── Pretty-print results table ───────────────────────────────────────────────
def print_results(dtype, num_classes, dice_list, iou_list):
    sep = '─' * 50
    print(f"\n{'═' * 50}")
    print(f"  Dataset: {dtype}   (num_classes={num_classes})")
    print(sep)
    print(f"  {'Class':<10} {'Dice':>10} {'IoU':>10}")
    print(sep)
    for c in range(num_classes):
        label = f"class_{c}" + (" (bg)" if c == 0 else "")
        print(f"  {label:<10} {dice_list[c]:>10.4f} {iou_list[c]:>10.4f}")
    print(sep)
    print(f"  {'Mean (fg)':<10} {mean_dice(dice_list):>10.4f} "
          f"{mean_iou(iou_list):>10.4f}")
    print(f"{'═' * 50}")


# ─── Main ────────────────────────────────────────────────────────────────────
def main():
    args   = get_args()
    device = torch.device('cuda:3' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"Loading checkpoint: {args.checkpoint}")

    # ── Load model ────────────────────────────────────────────────────────────
    model = MultiDatasetResUNetPlusPlus(in_channels=3,
                                         filters=DEFAULT_FILTERS).to(device)
    ckpt  = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    print(f"  Epoch: {ckpt.get('epoch', 'N/A')}  "
          f"Val mean Dice at save: {ckpt.get('val_mean_dice', 'N/A'):.4f}")

    # ── Evaluate each dataset ─────────────────────────────────────────────────
    all_mean_dice = []
    all_mean_iou  = []

    for dtype, cfg in DATASET_CONFIGS.items():
        num_classes = cfg['num_classes']

        # Reuse the held-out val split (same seed → same split as training)
        _, val_ds = make_split_datasets(
            cfg['data_root'], dtype,
            val_split=args.val_split,
            image_size=args.image_size,
            seed=args.seed,
        )
        loader = DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
        )

        print(f"\nEvaluating '{dtype}' ({len(val_ds)} samples) ...")
        dice_list, iou_list = evaluate_dataset(
            model, loader, dtype, num_classes, device
        )
        print_results(dtype, num_classes, dice_list, iou_list)

        all_mean_dice.append(mean_dice(dice_list))
        all_mean_iou.append(mean_iou(iou_list))

    # ── Overall summary ───────────────────────────────────────────────────────
    overall_dice = sum(all_mean_dice) / len(all_mean_dice)
    overall_iou  = sum(all_mean_iou)  / len(all_mean_iou)
    print(f"\n{'═' * 50}")
    print(f"  Overall across all datasets:")
    print(f"    Mean Dice (fg): {overall_dice:.4f}")
    print(f"    Mean IoU  (fg): {overall_iou:.4f}")
    print(f"{'═' * 50}\n")


if __name__ == '__main__':
    main()
