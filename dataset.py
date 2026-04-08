# dataset.py
# NIfTI-based dataset loader for multi-dataset cardiac MRI segmentation.
#
# Each dataset directory is expected to contain:
#   img_resized/   ← *.nii.gz  (3D image volumes)
#   seg_resized/   ← *.nii.gz  (3D label volumes, same filename)
#
# For each volume the **center slice ± 1** is extracted and stacked into a
# 3-channel pseudo-RGB image.  Masks are taken from the **center** slice only.

import os
import glob
import numpy as np
import nibabel as nib
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF
from typing import Tuple, Optional


# ─── Helper utilities ────────────────────────────────────────────────────────
def _load_volume(path: str) -> np.ndarray:
    """Load a .nii.gz file and return numpy array (H, W, D) or (H, W, D, ...)."""
    img = nib.load(path)
    return img.get_fdata().astype(np.float32)


def _minmax_norm_slice(arr: np.ndarray) -> np.ndarray:
    """Min-max normalize a 2D slice to [0, 1]."""
    lo, hi = arr.min(), arr.max()
    if hi - lo > 1e-8:
        return (arr - lo) / (hi - lo)
    return arr - lo          # all-zero if constant


def _extract_pseudo_rgb(vol: np.ndarray) -> np.ndarray:
    """
    Given a 3D volume with shape (H, W, D) select slices
    [center-1, center, center+1] and stack into (3, H, W).
    Edge cases: if D < 3 the center slice is repeated.
    """
    # Support volumes stored as (H, W, D) or (D, H, W) — detect by convention
    # nibabel loads anatomical volumes as (X, Y, Z) where Z is the slice dim.
    # Shape convention assumed: last axis = slice dimension.
    if vol.ndim == 4:
        vol = vol[..., 0]   # drop time / extra dim if any

    D = vol.shape[-1]
    center = D // 2

    idx = [max(0, center - 1), center, min(D - 1, center + 1)]
    slices = []
    for i in idx:
        s = vol[..., i]          # (H, W)
        s = _minmax_norm_slice(s)
        slices.append(s)

    img = np.stack(slices, axis=0)    # (3, H, W)
    return img


def _extract_mask(seg_vol: np.ndarray) -> np.ndarray:
    """
    Return the center-slice mask as (H, W) integer array.
    """
    if seg_vol.ndim == 4:
        seg_vol = seg_vol[..., 0]
    D = seg_vol.shape[-1]
    center = D // 2
    mask = seg_vol[..., center].astype(np.int64)
    return mask


# ─── Dataset class ───────────────────────────────────────────────────────────
class NIfTISegDataset(Dataset):
    """
    Loads paired (image, mask) samples from a NIfTI dataset directory.

    Args:
        root_dir     : directory containing img_resized/ and seg_resized/
        dataset_type : key in config.DATASET_CONFIGS
        image_size   : target (H, W) after resizing (both image and mask)
        indices      : optional list of integer indices to restrict the split
    """

    def __init__(
        self,
        root_dir: str,
        dataset_type: str,
        image_size: int = 256,
        indices: Optional[list] = None,
    ):
        super().__init__()
        self.root_dir     = root_dir
        self.dataset_type = dataset_type
        self.image_size   = image_size

        img_dir = os.path.join(root_dir, 'img_resized')
        seg_dir = os.path.join(root_dir, 'seg_resized')

        # Collect all image files; look for matching segmentation
        img_files = sorted(glob.glob(os.path.join(img_dir, '*.nii.gz')))
        if not img_files:
            raise FileNotFoundError(
                f"No .nii.gz files found in '{img_dir}'. "
                "Check that the data path is correct."
            )

        pairs = []
        for img_path in img_files:
            fname  = os.path.basename(img_path)
            seg_path = os.path.join(seg_dir, fname)
            if os.path.isfile(seg_path):
                pairs.append((img_path, seg_path))
            else:
                print(f"[WARN] No matching segmentation for '{fname}', skipping.")

        if not pairs:
            raise FileNotFoundError(
                f"No paired (image, segmentation) files found in '{root_dir}'."
            )

        self.pairs = pairs
        if indices is not None:
            self.pairs = [pairs[i] for i in indices]

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        img_path, seg_path = self.pairs[idx]

        img_vol  = _load_volume(img_path)
        seg_vol  = _load_volume(seg_path)

        # ── Pseudo-RGB image (3, H_orig, W_orig) ──────────────────────────
        img_arr  = _extract_pseudo_rgb(img_vol)   # float32, [0,1]
        mask_arr = _extract_mask(seg_vol)          # int64

        # ── Convert to tensors ─────────────────────────────────────────────
        img_t  = torch.from_numpy(img_arr)                        # (3, H, W)
        mask_t = torch.from_numpy(mask_arr).unsqueeze(0).float()  # (1, H, W)

        # ── Resize both to (image_size, image_size) ────────────────────────
        img_t  = TF.resize(img_t,  [self.image_size, self.image_size],
                            interpolation=TF.InterpolationMode.BILINEAR,
                            antialias=True)
        mask_t = TF.resize(mask_t, [self.image_size, self.image_size],
                            interpolation=TF.InterpolationMode.NEAREST)

        mask_t = mask_t.squeeze(0).long()    # (H, W) integer labels

        return img_t, mask_t, self.dataset_type


# ─── Split helpers ───────────────────────────────────────────────────────────
def make_split_datasets(
    root_dir: str,
    dataset_type: str,
    val_split: float = 0.2,
    image_size: int = 256,
    seed: int = 42,
) -> Tuple[NIfTISegDataset, NIfTISegDataset]:
    """
    Create train/val datasets from a single root directory using a random split.

    Returns:
        (train_dataset, val_dataset)
    """
    # Determine total count from full dataset
    full = NIfTISegDataset(root_dir, dataset_type, image_size=image_size)
    n = len(full)

    rng      = np.random.default_rng(seed)
    indices  = rng.permutation(n).tolist()
    n_val    = max(1, int(n * val_split))
    n_train  = n - n_val

    train_ds = NIfTISegDataset(root_dir, dataset_type, image_size,
                                indices=indices[:n_train])
    val_ds   = NIfTISegDataset(root_dir, dataset_type, image_size,
                                indices=indices[n_train:])
    return train_ds, val_ds


# ─── Multi-dataset DataLoader factory ────────────────────────────────────────
class MultiDatasetLoader:
    """
    Wraps multiple per-dataset DataLoaders and returns batches in round-robin
    order.  Each batch is (images, masks, dataset_type_string).

    Usage:
        loader = MultiDatasetLoader(configs, split='train', batch_size=4)
        for images, masks, dtype in loader:
            logits = model(images, dtype)
    """

    def __init__(
        self,
        dataset_configs: dict,
        split: str = 'train',
        batch_size: int = 4,
        val_split: float = 0.2,
        image_size: int = 256,
        num_workers: int = 4,
        seed: int = 42,
    ):
        self.loaders   = {}
        self.iterators = {}
        self.split     = split
        is_train       = (split == 'train')

        for dtype, cfg in dataset_configs.items():
            train_ds, val_ds = make_split_datasets(
                cfg['data_root'], dtype,
                val_split=val_split,
                image_size=image_size,
                seed=seed,
            )
            ds = train_ds if is_train else val_ds
            self.loaders[dtype] = DataLoader(
                ds,
                batch_size=batch_size,
                shuffle=is_train,
                num_workers=num_workers,
                pin_memory=True,
                drop_last=is_train,
            )

        # Number of batches = max across all loaders (larger datasets cycle round)
        self.lengths = {k: len(v) for k, v in self.loaders.items()}
        self.max_len = max(self.lengths.values()) if self.lengths else 0
        self.dtype_order = list(dataset_configs.keys())

    def __len__(self) -> int:
        """Total number of (dtype, batch) pairs in one epoch."""
        return self.max_len * len(self.dtype_order)

    def __iter__(self):
        self.iterators = {k: iter(v) for k, v in self.loaders.items()}
        self._step = 0
        return self

    def __next__(self):
        if self._step >= len(self):
            raise StopIteration
        # Round-robin over dataset types
        dtype = self.dtype_order[self._step % len(self.dtype_order)]
        self._step += 1
        try:
            batch = next(self.iterators[dtype])
        except StopIteration:
            # Re-start exhausted iterator
            self.iterators[dtype] = iter(self.loaders[dtype])
            batch = next(self.iterators[dtype])
        images, masks, _ = batch
        return images, masks, dtype
