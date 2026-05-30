"""
Train PIDNet on CamVid dataset.
Usage: python train.py
"""
import os
import sys
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, SequentialLR, LinearLR
from torch.utils.tensorboard import SummaryWriter

# Add parent dir to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.pidnet import PIDNet, count_parameters
from dataset.camvid import build_camvid_loaders
from utils.metrics import compute_iou, compute_pixel_accuracy
from utils.loss import OhemCrossEntropy


def train_one_epoch(model, loader, criterion, optimizer, device, epoch, writer):
    model.train()
    total_loss = 0.0
    start = time.time()

    for i, (images, labels) in enumerate(loader):
        images = images.to(device)
        labels = labels.to(device).long()

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        if i % 20 == 0:
            step = epoch * len(loader) + i
            writer.add_scalar('train/loss', loss.item(), step)
            print(f"  Epoch {epoch:3d} | Iter {i:4d}/{len(loader):4d} | Loss {loss.item():.4f}")

    avg_loss = total_loss / len(loader)
    elapsed = time.time() - start
    print(f"Epoch {epoch:3d} complete | Avg Loss: {avg_loss:.4f} | Time: {elapsed:.1f}s")
    return avg_loss


@torch.no_grad()
def validate(model, loader, criterion, device, num_classes=32, ignore_index=30):
    model.eval()
    total_loss = 0.0
    all_ious = []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device).long()

        outputs = model(images)
        loss = criterion(outputs, labels)
        total_loss += loss.item()

        preds = outputs.argmax(dim=1)  # (N, H, W)
        for j in range(preds.size(0)):
            ious, _, _ = compute_iou(preds[j].cpu(), labels[j].cpu(), num_classes, ignore_index)
            all_ious.append(ious)

    avg_loss = total_loss / len(loader)
    all_ious = np.array(all_ious)
    miou = np.nanmean(all_ious, axis=0)
    miou_overall = np.nanmean(miou)  # mean over classes, mean over batches

    print(f"Validation | Loss: {avg_loss:.4f} | mIoU: {miou_overall:.4f}")
    return avg_loss, miou, miou_overall


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str,
                    default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'CamVid'))
    parser.add_argument('--variant', type=str, default='s', choices=['s', 'm', 'l'])
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--num_classes', type=int, default=32)
    parser.add_argument('--ignore_index', type=int, default=30)
    parser.add_argument('--patience', type=int, default=15,
                        help='early stopping patience (epochs without improvement)')
    parser.add_argument('--save_dir', type=str, default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'checkpoints'))
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Data
    train_loader, val_loader, _ = build_camvid_loaders(args.data_root, args.batch_size)

    # Model
    model = PIDNet(num_classes=args.num_classes, variant=args.variant).to(device)
    print(f"PIDNet-{args.variant.upper()}: {count_parameters(model):.2f}M params")

    # Loss, optimiser, scheduler
    criterion = OhemCrossEntropy(ignore_index=args.ignore_index)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=5)
    cosine = CosineAnnealingLR(optimizer, T_max=args.epochs - 5, eta_min=1e-6)
    scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[5])

    # Logger
    writer = SummaryWriter(log_dir=os.path.join(args.save_dir, 'logs'))

    best_miou = 0.0
    best_epoch = 0
    patience_counter = 0
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch, writer)
        val_loss, val_miou_per_class, val_miou = validate(model, val_loader, criterion, device,
                                                           args.num_classes, args.ignore_index)

        writer.add_scalar('val/loss', val_loss, epoch)
        writer.add_scalar('val/mIoU', val_miou, epoch)
        scheduler.step()

        # Early stopping check
        if val_miou > best_miou + 1e-4:  # tolerance to avoid floating point noise
            best_miou = val_miou
            best_epoch = epoch
            patience_counter = 0
            ckpt = {
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'miou': val_miou,
                'variant': args.variant,
                'num_classes': args.num_classes
            }
            save_path = os.path.join(args.save_dir, 'best_model.pth')
            torch.save(ckpt, save_path)
            print(f"  >> Best model saved → {os.path.abspath(save_path)}")
            print(f"     mIoU={val_miou:.4f}, file_size={os.path.getsize(save_path)} bytes")
        else:
            patience_counter += 1
            print(f"  No improvement: {patience_counter}/{args.patience}")

        if patience_counter >= args.patience:
            print(f"\nEarly stopping at epoch {epoch}. Best mIoU={best_miou:.4f} (epoch {best_epoch})")
            break

    if patience_counter < args.patience:
        print(f"\nTraining complete. Best mIoU: {best_miou:.4f} (epoch {best_epoch})")

    # Print per-class IoU for best model
    ckpt = torch.load(os.path.join(args.save_dir, 'best_model.pth'), map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state'])
    _, final_per_class, final_miou = validate(model, val_loader, criterion, device,
                                                args.num_classes, args.ignore_index)
    print("\nPer-class IoU (best model):")
    class_names = ['Animal', 'Archway', 'Bicyclist', 'Bridge', 'Building', 'Car',
                   'CartLugg.', 'Child', 'Column', 'Fence', 'LaneMkgsDr', 'LaneMkgsNDr',
                   'MiscText', 'MotoScoot', 'OtherMov', 'ParkingBl', 'Pedestrian',
                   'Road', 'RoadShldr', 'Sidewalk', 'SignSymb', 'Sky',
                   'SUV', 'TraffCone', 'TraffLigh', 'Train', 'Tree', 'TruckBus',
                   'Tunnel', 'Vegetatn', 'Void', 'Wall']
    for i, name in enumerate(class_names):
        print(f"  {name:>12s}: {final_per_class[i]:.4f}")
    print(f"  {'mIoU':>12s}: {final_miou:.4f}")

    writer.close()


if __name__ == '__main__':
    main()
