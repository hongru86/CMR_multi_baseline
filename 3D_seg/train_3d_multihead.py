import argparse
import importlib.util
import json
import os
import random
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


def _load_local_module(module_filename: str, module_name: str):
    current_dir = os.path.dirname(os.path.abspath(__file__))
    module_path = os.path.join(current_dir, module_filename)
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_dataset_module = _load_local_module("dataset_3d_multihead.py", "dataset_3d_multihead")
_model_module = _load_local_module("model_3d_multihead.py", "model_3d_multihead")

MultiSourceNiftiDataset3D = _dataset_module.MultiSourceNiftiDataset3D
collect_cases = _dataset_module.collect_cases
split_cases_by_source = _dataset_module.split_cases_by_source
ResUNetPP3DMultiHead = _model_module.ResUNetPP3DMultiHead


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_num_classes(config: str):
    if config:
        return json.loads(config)
    return {"2ch": 3, "4ch": 5, "sa": 4}


def multiclass_dice_iou(logits: torch.Tensor, target: torch.Tensor, num_classes: int):
    pred = torch.argmax(logits, dim=1)
    eps = 1e-6
    dice_scores = []
    iou_scores = []

    for class_id in range(1, num_classes):
        pred_mask = (pred == class_id).float()
        target_mask = (target == class_id).float()

        intersection = (pred_mask * target_mask).sum(dim=(1, 2, 3))
        pred_sum = pred_mask.sum(dim=(1, 2, 3))
        target_sum = target_mask.sum(dim=(1, 2, 3))

        dice = (2.0 * intersection + eps) / (pred_sum + target_sum + eps)
        union = pred_sum + target_sum - intersection
        iou = (intersection + eps) / (union + eps)

        dice_scores.append(dice.mean())
        iou_scores.append(iou.mean())

    if not dice_scores:
        return torch.tensor(0.0, device=logits.device), torch.tensor(0.0, device=logits.device)

    return torch.stack(dice_scores).mean(), torch.stack(iou_scores).mean()


def dice_ce_loss(logits: torch.Tensor, target: torch.Tensor, num_classes: int):
    if logits.shape[2:] != target.shape[1:]:
        logits = F.interpolate(logits, size=target.shape[1:], mode="trilinear", align_corners=False)

    ce = F.cross_entropy(logits, target)
    probs = F.softmax(logits, dim=1)
    target_onehot = F.one_hot(target, num_classes=num_classes).permute(0, 4, 1, 2, 3).float()

    probs_fg = probs[:, 1:]
    target_fg = target_onehot[:, 1:]

    dims = (0, 2, 3, 4)
    intersection = (probs_fg * target_fg).sum(dims)
    denominator = probs_fg.sum(dims) + target_fg.sum(dims)
    dice = (2.0 * intersection + 1e-6) / (denominator + 1e-6)
    dice_loss = 1.0 - dice.mean()

    return ce + dice_loss


def run_one_epoch(model, loader, optimizer, device, source_order, num_classes_by_source, is_train):
    if is_train:
        model.train()
    else:
        model.eval()

    epoch_loss = 0.0
    source_stats = defaultdict(lambda: {"dice": [], "iou": []})

    for batch in loader:
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)
        source_id = batch["source_id"].to(device)

        if is_train:
            optimizer.zero_grad()

        batch_loss = 0.0
        used_sources = 0

        with torch.set_grad_enabled(is_train):
            for src_index, src_name in enumerate(source_order):
                selected = source_id == src_index
                if not torch.any(selected):
                    continue

                src_images = images[selected]
                src_masks = masks[selected]
                logits = model.forward_source(src_images, src_name)
                num_classes = num_classes_by_source[src_name]

                if logits.shape[2:] != src_masks.shape[1:]:
                    logits = F.interpolate(logits, size=src_masks.shape[1:], mode="trilinear", align_corners=False)

                loss = dice_ce_loss(logits, src_masks, num_classes)
                batch_loss = batch_loss + loss
                used_sources += 1

                dice, iou = multiclass_dice_iou(logits, src_masks, num_classes)
                source_stats[src_name]["dice"].append(float(dice.detach().cpu().item()))
                source_stats[src_name]["iou"].append(float(iou.detach().cpu().item()))

            if used_sources == 0:
                continue

            batch_loss = batch_loss / used_sources

            if is_train:
                batch_loss.backward()
                optimizer.step()

        epoch_loss += float(batch_loss.detach().cpu().item())

    num_steps = max(len(loader), 1)
    epoch_loss = epoch_loss / num_steps

    summarized = {}
    for src in source_order:
        dice_values = source_stats[src]["dice"]
        iou_values = source_stats[src]["iou"]
        summarized[src] = {
            "dice": float(np.mean(dice_values)) if dice_values else 0.0,
            "iou": float(np.mean(iou_values)) if iou_values else 0.0,
        }

    return epoch_loss, summarized


def main():
    parser = argparse.ArgumentParser(description="Train 3D ResUNet++ multi-head on 2ch/4ch/sa NIfTI")
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="files_3d")
    parser.add_argument("--source-order", nargs="+", default=["2ch", "4ch", "sa"])
    parser.add_argument("--image-dirname", type=str, default="image")
    parser.add_argument("--label-dirname", type=str, default="seg")
    parser.add_argument("--num-classes-json", type=str, default='{"2ch":3,"4ch":5,"sa":4}')
    parser.add_argument("--input-size", nargs=3, type=int, default=[64, 160, 160])
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    num_classes_by_source = parse_num_classes(args.num_classes_json)

    all_cases = collect_cases(
        data_root=args.data_root,
        source_names=args.source_order,
        image_dirname=args.image_dirname,
        label_dirname=args.label_dirname,
    )
    train_cases, val_cases = split_cases_by_source(
        all_cases,
        source_names=args.source_order,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    print(f"Total cases: {len(all_cases)}, train: {len(train_cases)}, val: {len(val_cases)}")

    train_dataset = MultiSourceNiftiDataset3D(
        cases=train_cases,
        output_size=args.input_size,
        source_num_classes=num_classes_by_source,
        augment=True,
    )
    val_dataset = MultiSourceNiftiDataset3D(
        cases=val_cases,
        output_size=args.input_size,
        source_num_classes=num_classes_by_source,
        augment=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    device = torch.device("cuda:2" if torch.cuda.is_available() else "cpu")
    model = ResUNetPP3DMultiHead(
        in_channels=1,
        source_order=args.source_order,
        num_classes_by_source=num_classes_by_source,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=5)

    best_val_dice = -1.0
    best_ckpt = os.path.join(args.output_dir, "best_model_3d_multihead.pth")
    log_path = os.path.join(args.output_dir, "train_log_3d_multihead.txt")

    with open(log_path, "w", encoding="utf-8") as file:
        file.write("3D multi-source multi-head training log\n")

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()

        train_loss, train_stats = run_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            source_order=args.source_order,
            num_classes_by_source=num_classes_by_source,
            is_train=True,
        )

        val_loss, val_stats = run_one_epoch(
            model=model,
            loader=val_loader,
            optimizer=optimizer,
            device=device,
            source_order=args.source_order,
            num_classes_by_source=num_classes_by_source,
            is_train=False,
        )

        scheduler.step(val_loss)

        val_dice_values = [val_stats[src]["dice"] for src in args.source_order]
        mean_val_dice = float(np.mean(val_dice_values)) if val_dice_values else 0.0

        if mean_val_dice > best_val_dice:
            best_val_dice = mean_val_dice
            torch.save(
                {
                    "model": model.state_dict(),
                    "source_order": args.source_order,
                    "num_classes_by_source": num_classes_by_source,
                    "input_size": args.input_size,
                },
                best_ckpt,
            )

        elapsed = time.time() - epoch_start

        line = (
            f"Epoch {epoch:03d} | {elapsed:.1f}s | "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} mean_val_dice={mean_val_dice:.4f}\n"
        )
        for src in args.source_order:
            line += (
                f"  {src}: train_dice={train_stats[src]['dice']:.4f}, train_iou={train_stats[src]['iou']:.4f}, "
                f"val_dice={val_stats[src]['dice']:.4f}, val_iou={val_stats[src]['iou']:.4f}\n"
            )

        print(line, end="")
        with open(log_path, "a", encoding="utf-8") as file:
            file.write(line)

    print(f"Training done. Best checkpoint: {best_ckpt}")


if __name__ == "__main__":
    main()
