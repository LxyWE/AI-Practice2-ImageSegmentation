"""
Train PIDNet on DSB 2018 nuclei dataset (binary segmentation).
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
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.pidnet import PIDNet, count_parameters
from dataset.dsb import build_dsb_loaders
from utils.metrics import compute_iou
from utils.loss import OhemCrossEntropy


def compute_dice(pred, target, smooth=1e-6):
    """Compute Dice coefficient for binary segmentation."""
    intersection = (pred * target).sum()
    return (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)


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

    avg_loss = total_loss / len(loader)
    elapsed = time.time() - start
    print(f"Epoch {epoch:3d} | Avg Loss: {avg_loss:.4f} | Time: {elapsed:.1f}s")
    return avg_loss


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_ious = []
    all_dice = []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device).long()

        outputs = model(images)
        loss = criterion(outputs, labels)
        total_loss += loss.item()

        preds = outputs.argmax(dim=1)
        for j in range(preds.size(0)):
            ious, _, _ = compute_iou(preds[j].cpu(), labels[j].cpu(), 2)
            all_ious.append(ious)
            d = compute_dice(preds[j].cpu(), labels[j].cpu())
            all_dice.append(d.item())

    avg_loss = total_loss / len(loader)
    all_ious = np.array(all_ious)
    miou = np.nanmean(all_ious, axis=0)
    miou_overall = np.nanmean(miou)
    mdice = np.mean(all_dice)

    print(f"Val | Loss: {avg_loss:.4f} | mIoU: {miou_overall:.4f} | Dice: {mdice:.4f}")
    return avg_loss, miou, miou_overall, mdice


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str,
                        default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                            'data-science-bowl-2018', 'stage1_train'))
    parser.add_argument('--csv_path', type=str,
                        default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                            'data-science-bowl-2018', 'stage1_train_labels.csv',
                                            'stage1_train_labels.csv'))
    parser.add_argument('--variant', type=str, default='s', choices=['s', 'm', 'l'])
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--num_classes', type=int, default=2)
    parser.add_argument('--base_size', type=int, default=256)
    parser.add_argument('--save_dir', type=str, default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'checkpoints'))
    parser.add_argument('--patience', type=int, default=15)
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Data
    train_loader, val_loader, _ = build_dsb_loaders(
        args.data_root, args.csv_path, args.batch_size)

    # Model
    model = PIDNet(num_classes=args.num_classes, variant=args.variant).to(device)
    print(f"PIDNet-{args.variant.upper()}: {count_parameters(model):.2f}M params")

    # Binary segmentation: use standard CrossEntropy (OHEM not needed for 2 classes)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    writer = SummaryWriter(log_dir=os.path.join(args.save_dir, 'logs'))

    best_miou = 0.0
    best_epoch = 0
    patience_counter = 0
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch, writer)
        val_loss, val_per_class, val_miou, val_dice = validate(
            model, val_loader, criterion, device)

        writer.add_scalar('val/loss', val_loss, epoch)
        writer.add_scalar('val/mIoU', val_miou, epoch)
        writer.add_scalar('val/Dice', val_dice, epoch)
        scheduler.step()

        if val_miou > best_miou + 1e-4:
            best_miou = val_miou
            best_epoch = epoch
            patience_counter = 0
            ckpt = {
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'miou': val_miou,
                'dice': val_dice,
                'variant': args.variant,
                'num_classes': args.num_classes
            }
            torch.save(ckpt, os.path.join(args.save_dir, 'best_model.pth'))
            print(f"  >> Best model saved (mIoU={val_miou:.4f}, Dice={val_dice:.4f})")
        else:
            patience_counter += 1
            print(f"  No improvement: {patience_counter}/{args.patience}")

        if patience_counter >= args.patience:
            print(f"\nEarly stopping at epoch {epoch}. Best mIoU={best_miou:.4f} (epoch {best_epoch})")
            break

    if patience_counter < args.patience:
        print(f"\nTraining complete. Best mIoU: {best_miou:.4f} (epoch {best_epoch})")

    print(f"\nTraining complete. Best mIoU: {best_miou:.4f}")
    writer.close()


if __name__ == '__main__':
    main()
