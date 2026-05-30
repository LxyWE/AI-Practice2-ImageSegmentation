"""
STU_CamCrack792 crack segmentation dataset.
792 image–mask pairs (640×480), 4 crack types in subfolders.
Binary segmentation: 0=background, 1=crack.
"""
import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torchvision.transforms.functional as TF


class CrackDataset(Dataset):
    """
    STU_CamCrack792 crack segmentation dataset.

    Expected layout:
        root/
          Raw images/
            c/  i/  b/  a/    ← 792 PNG images across 4 subfolders
          Annotations/
            c/  i/  b/  a/    ← 792 binary mask PNGs (255=crack, 0=bg)

    Args:
        root:         path to STU_CamCrack792/
        image_ids:    list of (subfolder, filename) tuples for this split
        augment:      whether to apply data augmentation
        base_size:    (H, W) to resize to
    """

    def __init__(self, root, image_ids, augment=False, base_size=(256, 256)):
        self.root = root
        self.image_ids = image_ids
        self.augment = augment
        self.base_size = base_size
        self.norm = T.Normalize(mean=[0.485, 0.456, 0.406],
                                std=[0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        subfolder, fname = self.image_ids[idx]

        img_path = os.path.join(self.root, 'Raw images', subfolder, fname)
        mask_path = os.path.join(self.root, 'Annotations', subfolder, fname)

        image = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')  # grayscale: 0 or 255

        # Resize
        image = image.resize(self.base_size[::-1], Image.BILINEAR)
        mask = mask.resize(self.base_size[::-1], Image.NEAREST)

        # Binarize mask: 255 → 1, 0 → 0
        mask_np = (np.array(mask) > 127).astype(np.int64)

        if self.augment:
            if np.random.random() > 0.5:
                image = TF.hflip(image)
                mask_np = np.fliplr(mask_np).copy()
            if np.random.random() > 0.5:
                image = TF.vflip(image)
                mask_np = np.flipud(mask_np).copy()
            image = T.ColorJitter(brightness=0.3, contrast=0.3)(image)

        image_tensor = self.norm(TF.to_tensor(image))
        label_tensor = torch.from_numpy(mask_np).long()

        return image_tensor, label_tensor


def collect_ids(root):
    """Collect all (subfolder, filename) pairs across all crack type folders."""
    ids = []
    for subfolder in ['c', 'i', 'b', 'a']:
        img_dir = os.path.join(root, 'Raw images', subfolder)
        if os.path.isdir(img_dir):
            for fname in sorted(os.listdir(img_dir)):
                if fname.endswith('.png'):
                    ids.append((subfolder, fname))
    return ids


def split_ids(all_ids, train_r=0.7, val_r=0.2, test_r=0.1, seed=42):
    """Split image IDs into train/val/test sets."""
    np.random.seed(seed)
    np.random.shuffle(all_ids)
    n = len(all_ids)
    n_train = int(n * train_r)
    n_val = int(n * val_r)
    return all_ids[:n_train], all_ids[n_train:n_train + n_val], all_ids[n_train + n_val:]


def build_crack_loaders(root, batch_size=16, num_workers=4):
    """Build DataLoaders for Crack train/val/test splits."""
    all_ids = collect_ids(root)
    train_ids, val_ids, test_ids = split_ids(all_ids)

    train_set = CrackDataset(root, train_ids, augment=True)
    val_set = CrackDataset(root, val_ids, augment=False)
    test_set = CrackDataset(root, test_ids, augment=False)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                               num_workers=num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False,
                              num_workers=num_workers, pin_memory=True)

    print(f"Crack dataset: train={len(train_set)}, val={len(val_set)}, test={len(test_set)}")
    return train_loader, val_loader, test_loader


if __name__ == '__main__':
    root = r'E:\人工智能综合设计\实践二\STU_CamCrack792'
    ids = collect_ids(root)
    print(f"Total samples: {len(ids)}")
    print(f"Sample: {ids[0]}")
