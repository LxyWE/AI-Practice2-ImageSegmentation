"""
CamVid dataset loader for semantic segmentation.
Maps 32 RGB-coloured labels to class indices (0–31).
"""
import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torchvision.transforms.functional as TF


class CamVidClassMapper:
    """Map RGB colours in CamVid label images to class indices."""

    # (R, G, B) -> class_index
    COLOUR_TO_CLASS = {
        (64, 128, 64): 0,     # Animal
        (192, 0, 128): 1,     # Archway
        (0, 128, 192): 2,     # Bicyclist
        (0, 128, 64): 3,      # Bridge
        (128, 0, 0): 4,       # Building
        (64, 0, 128): 5,      # Car
        (64, 0, 192): 6,      # CartLuggagePram
        (192, 128, 64): 7,    # Child
        (192, 192, 128): 8,   # Column_Pole
        (64, 64, 128): 9,     # Fence
        (128, 0, 192): 10,    # LaneMkgsDriv
        (192, 0, 64): 11,     # LaneMkgsNonDriv
        (128, 128, 64): 12,   # Misc_Text
        (192, 0, 192): 13,    # MotorcycleScooter
        (128, 64, 64): 14,    # OtherMoving
        (64, 192, 128): 15,   # ParkingBlock
        (64, 64, 0): 16,      # Pedestrian
        (128, 64, 128): 17,   # Road
        (128, 128, 192): 18,  # RoadShoulder
        (0, 0, 192): 19,      # Sidewalk
        (192, 128, 128): 20,  # SignSymbol
        (128, 128, 128): 21,  # Sky
        (64, 128, 192): 22,   # SUVPickupTruck
        (0, 0, 64): 23,       # TrafficCone
        (0, 64, 64): 24,      # TrafficLight
        (192, 64, 128): 25,   # Train
        (128, 128, 0): 26,    # Tree
        (192, 128, 192): 27,  # Truck_Bus
        (64, 0, 64): 28,      # Tunnel
        (192, 192, 0): 29,    # VegetationMisc
        (0, 0, 0): 30,        # Void
        (64, 192, 0): 31,     # Wall
    }

    CLASS_NAMES = [
        'Animal', 'Archway', 'Bicyclist', 'Bridge', 'Building', 'Car',
        'CartLuggagePram', 'Child', 'Column_Pole', 'Fence', 'LaneMkgsDriv',
        'LaneMkgsNonDriv', 'Misc_Text', 'MotorcycleScooter', 'OtherMoving',
        'ParkingBlock', 'Pedestrian', 'Road', 'RoadShoulder', 'Sidewalk',
        'SignSymbol', 'Sky', 'SUVPickupTruck', 'TrafficCone', 'TrafficLight',
        'Train', 'Tree', 'Truck_Bus', 'Tunnel', 'VegetationMisc',
        'Void', 'Wall'
    ]

    @classmethod
    def label_to_class(cls, label_img):
        """
        Convert an RGB label image (H, W, 3) to a class-index map (H, W).

        Args:
            label_img: numpy array of shape (H, W, 3), dtype uint8

        Returns:
            class_map: numpy array of shape (H, W), dtype int64
        """
        label_img = np.array(label_img)
        class_map = np.full(label_img.shape[:2], 30, dtype=np.int64)  # default Void
        for (r, g, b), cls_idx in cls.COLOUR_TO_CLASS.items():
            mask = (label_img[:, :, 0] == r) & (label_img[:, :, 1] == g) & (label_img[:, :, 2] == b)
            class_map[mask] = cls_idx
        return class_map

    @classmethod
    def class_to_rgb(cls, class_map):
        """Convert class-index map back to RGB for visualisation."""
        h, w = class_map.shape
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        idx_to_colour = {v: k for k, v in cls.COLOUR_TO_CLASS.items()}
        for cls_idx, (r, g, b) in idx_to_colour.items():
            rgb[class_map == cls_idx] = [r, g, b]
        return rgb


class CamVidDataset(Dataset):
    """
    CamVid semantic segmentation dataset.

    Expected directory structure:
        root/
          train/          # input images
          train_labels/   # RGB label images (suffixed with _L)
          val/
          val_labels/
          test/
          test_labels/
    """

    def __init__(self, root, split='train', augment=False, base_size=(720, 960)):
        self.root = root
        self.split = split
        self.augment = augment
        self.base_size = base_size

        img_dir = os.path.join(root, split)
        label_dir = os.path.join(root, f'{split}_labels')

        self.image_paths = sorted(
            [os.path.join(img_dir, f) for f in os.listdir(img_dir) if f.endswith('.png')])
        self.label_paths = sorted(
            [os.path.join(label_dir, f) for f in os.listdir(label_dir) if f.endswith('.png')])

        assert len(self.image_paths) == len(self.label_paths), \
            f"Mismatch: {len(self.image_paths)} images vs {len(self.label_paths)} labels"

        # Normalisation: ImageNet stats
        self.norm = T.Normalize(mean=[0.485, 0.456, 0.406],
                                std=[0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert('RGB')
        label_rgb = Image.open(self.label_paths[idx]).convert('RGB')

        # Resize
        image = image.resize(self.base_size[::-1], Image.BILINEAR)
        label_rgb = label_rgb.resize(self.base_size[::-1], Image.NEAREST)

        # Augmentation (training only)
        if self.augment:
            # Random resize crop → resize back (scale variation)
            if np.random.random() > 0.5:
                scale = np.random.uniform(0.5, 1.0)
                crop_h, crop_w = int(self.base_size[0] * scale), int(self.base_size[1] * scale)
                i, j, h, w = T.RandomCrop.get_params(image, (crop_h, crop_w))
                image = TF.crop(image, i, j, h, w)
                label_rgb = TF.crop(label_rgb, i, j, h, w)
                image = image.resize(self.base_size[::-1], Image.BILINEAR)
                label_rgb = label_rgb.resize(self.base_size[::-1], Image.NEAREST)
            # Random horizontal flip
            if np.random.random() > 0.5:
                image = TF.hflip(image)
                label_rgb = TF.hflip(label_rgb)
            # Stronger colour jitter
            image = T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1)(image)

        # Convert to tensors
        image_tensor = TF.to_tensor(image)
        image_tensor = self.norm(image_tensor)

        # Convert RGB label to class indices
        label_np = np.array(label_rgb)
        class_map = CamVidClassMapper.label_to_class(label_np)
        class_tensor = torch.from_numpy(class_map).long()

        return image_tensor, class_tensor


def build_camvid_loaders(root, batch_size=8, num_workers=4):
    """Build DataLoaders for train, val and test splits."""
    train_set = CamVidDataset(root, 'train', augment=True)
    val_set = CamVidDataset(root, 'val', augment=False)
    test_set = CamVidDataset(root, 'test', augment=False)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                               num_workers=num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False,
                              num_workers=num_workers, pin_memory=True)

    print(f"CamVid loaded: train={len(train_set)}, val={len(val_set)}, test={len(test_set)}")
    return train_loader, val_loader, test_loader


if __name__ == '__main__':
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    # Quick sanity check
    root = r'E:\人工智能综合设计\实践二\CamVid\CamVid'
    ds = CamVidDataset(root, 'train', augment=True)
    img, label = ds[0]
    print(f"Image: {img.shape}, Label: {label.shape}, unique classes: {label.unique().tolist()}")
