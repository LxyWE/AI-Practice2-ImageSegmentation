"""
DSB 2018 nuclei segmentation dataset.
Decodes RLE (run-length encoding) labels from CSV to binary masks.
Splits 670 images into train/val/test (7:2:1).
"""
import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torchvision.transforms.functional as TF


def rle_decode(mask_rle, shape):
    """
    Decode a run-length encoded mask into a binary numpy array.

    RLE format: "start1 len1 start2 len2 ..." (space-separated, 1-indexed).
    Multiple rows per image = multiple nuclei, merged into one binary mask.

    Args:
        mask_rle: RLE string or list of strings
        shape: (height, width) of original image

    Returns:
        mask: (H, W) binary numpy array
    """
    if isinstance(mask_rle, str):
        mask_rle = [mask_rle]

    mask = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    for rle in mask_rle:
        if not isinstance(rle, str) or rle.strip() == '':
            continue
        s = np.array(rle.split(), dtype=np.int64)
        starts, lengths = s[0::2] - 1, s[1::2]  # convert to 0-indexed
        for start, length in zip(starts, lengths):
            mask[start:start + length] = 1

    return mask.reshape(shape, order='F')  # DSB uses Fortran order


def prepare_rle_dict(csv_path):
    """
    Read RLE CSV and build a dict: image_id -> list of RLE strings.

    Expected CSV format:
        ImageId,EncodedPixels
        hash1,rle_string1
        hash1,rle_string2   # multiple nuclei in same image
        hash2,rle_string1
    """
    import csv
    rle_dict = {}
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_id = row['ImageId'].strip()
            rle = row['EncodedPixels'].strip()
            if img_id not in rle_dict:
                rle_dict[img_id] = []
            rle_dict[img_id].append(rle)
    return rle_dict


class DSBDataset(Dataset):
    """
    DSB 2018 nuclei segmentation dataset.

    Args:
        root: path to stage1_train/ directory
        csv_path: path to stage1_train_labels.csv
        image_ids: list of image IDs for this split
        augment: whether to apply data augmentation
        base_size: (height, width) to resize images to
    """

    def __init__(self, root, csv_path, image_ids, augment=False, base_size=(256, 256)):
        self.root = root
        self.image_ids = image_ids
        self.augment = augment
        self.base_size = base_size

        self.rle_dict = prepare_rle_dict(csv_path)

        self.norm = T.Normalize(mean=[0.485, 0.456, 0.406],
                                std=[0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        img_id = self.image_ids[idx]

        # DSB 2018: each sample is a folder: {root}/{hash}/images/{hash}.png
        img_path = os.path.join(self.root, img_id, 'images', f'{img_id}.png')

        # Load image
        image = Image.open(img_path).convert('RGB')
        orig_size = image.size  # (W, H)

        # Load mask (RLE decode with original size)
        rle_list = self.rle_dict.get(img_id, [])
        mask = rle_decode(rle_list, (orig_size[1], orig_size[0]))  # (H, W)

        # Resize
        image = image.resize(self.base_size[::-1], Image.BILINEAR)
        mask_img = Image.fromarray(mask * 255)
        mask_img = mask_img.resize(self.base_size[::-1], Image.NEAREST)
        mask = np.array(mask_img) // 255  # back to binary

        if self.augment:
            if np.random.random() > 0.5:
                image = TF.hflip(image)
                mask = np.fliplr(mask).copy()
            if np.random.random() > 0.5:
                image = TF.vflip(image)
                mask = np.flipud(mask).copy()
            image = T.ColorJitter(brightness=0.3, contrast=0.3)(image)

        image_tensor = self.norm(TF.to_tensor(image))
        label_tensor = torch.from_numpy(mask).long()

        return image_tensor, label_tensor


def split_ids(all_ids, train_r=0.7, val_r=0.2, test_r=0.1, seed=42):
    """Split image IDs into train/val/test sets."""
    np.random.seed(seed)
    ids = sorted(all_ids)
    np.random.shuffle(ids)

    n = len(ids)
    n_train = int(n * train_r)
    n_val = int(n * val_r)

    train_ids = ids[:n_train]
    val_ids = ids[n_train:n_train + n_val]
    test_ids = ids[n_train + n_val:]

    return train_ids, val_ids, test_ids


def build_dsb_loaders(root, csv_path, batch_size=8, num_workers=4):
    """Build DataLoaders for DSB 2018 train/val/test splits."""
    all_ids = sorted([d for d in os.listdir(root)
                      if os.path.isdir(os.path.join(root, d))])

    train_ids, val_ids, test_ids = split_ids(all_ids)

    train_set = DSBDataset(root, csv_path, train_ids, augment=True)
    val_set = DSBDataset(root, csv_path, val_ids, augment=False)
    test_set = DSBDataset(root, csv_path, test_ids, augment=False)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                               num_workers=num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False,
                              num_workers=num_workers, pin_memory=True)

    print(f"DSB 2018 loaded: train={len(train_set)}, val={len(val_set)}, test={len(test_set)}")
    return train_loader, val_loader, test_loader


if __name__ == '__main__':
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    root = r'E:\人工智能综合设计\实践二\data-science-bowl-2018\stage1_train'
    csv_path = r'E:\人工智能综合设计\实践二\data-science-bowl-2018\stage1_train_labels.csv\stage1_train_labels.csv'

    # Quick test
    rle_dict = prepare_rle_dict(csv_path)
    print(f"Images with labels: {len(rle_dict)}")

    img_id = list(rle_dict.keys())[0]
    img_path = os.path.join(root, img_id)
    pil_img = Image.open(img_path)
    print(f"Example: {img_id[:16]}..., size={pil_img.size}")

    mask = rle_decode(rle_dict[img_id], (pil_img.size[1], pil_img.size[0]))
    print(f"Mask: shape={mask.shape}, nuclei={mask.max()}, coverage={mask.mean():.3f}")

    # Test dataset
    try:
        ds = DSBDataset(root, csv_path, [img_id], augment=False, base_size=(256, 256))
        img, lbl = ds[0]
        print(f"Dataset test: img={tuple(img.shape)}, lbl={lbl.shape}, unique={lbl.unique().tolist()}")
    except Exception as e:
        print(f"Full dataset test failed: {e}")
