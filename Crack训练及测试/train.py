"""
Train PIDNet on STU_CamCrack792 (binary crack segmentation).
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.pidnet import PIDNet, count_parameters
from dataset.crack import build_crack_loaders
from utils.metrics import compute_iou


def compute_dice(pred, target, smooth=1e-6):
    intersection = (pred * target).sum()
    return (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)


def train_one_epoch(model, loader, criterion, optimizer, device, epoch, writer):
    model.train()
    total_loss = 0.0
    for i, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device).long()
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        if i % 10 == 0:
            writer.add_scalar('train/loss', loss.item(), epoch * len(loader) + i)
    return total_loss / len(loader)


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss, all_dice = 0.0, []
    all_ious = []

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device).long()
        outputs = model(images)
        total_loss += criterion(outputs, labels).item()

        preds = outputs.argmax(dim=1)
        for j in range(preds.size(0)):
            ious, _, _ = compute_iou(preds[j].cpu(), labels[j].cpu(), 2)
            all_ious.append(ious)
            all_dice.append(compute_dice(preds[j].cpu(), labels[j].cpu()).item())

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
                                            'STU_CamCrack792'))
    parser.add_argument('--variant', type=str, default='s')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--patience', type=int, default=12)
    parser.add_argument('--num_classes', type=int, default=2)
    parser.add_argument('--save_dir', type=str,
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'checkpoints'))
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    train_loader, val_loader, _ = build_crack_loaders(args.data_root, args.batch_size)

    model = PIDNet(num_classes=args.num_classes, variant=args.variant).to(device)
    print(f"PIDNet-{args.variant.upper()}: {count_parameters(model):.2f}M params")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=5)
    cosine = CosineAnnealingLR(optimizer, T_max=args.epochs - 5, eta_min=1e-6)
    scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[5])

    writer = SummaryWriter(log_dir=os.path.join(args.save_dir, 'logs'))

    best_miou, best_epoch, patience_counter = 0.0, 0, 0
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch, writer)
        val_loss, _, val_miou, val_dice = validate(model, val_loader, criterion, device)

        writer.add_scalar('val/loss', val_loss, epoch)
        writer.add_scalar('val/mIoU', val_miou, epoch)
        writer.add_scalar('val/Dice', val_dice, epoch)
        scheduler.step()

        if val_miou > best_miou + 1e-4:
            best_miou, best_epoch, patience_counter = val_miou, epoch, 0
            save_path = os.path.join(args.save_dir, 'best_model.pth')
            torch.save({'epoch': epoch, 'model_state': model.state_dict(),
                        'miou': val_miou, 'dice': val_dice,
                        'variant': args.variant, 'num_classes': args.num_classes}, save_path)
            print(f"  >> Best model saved → {os.path.abspath(save_path)}")
        else:
            patience_counter += 1
            print(f"  No improvement: {patience_counter}/{args.patience}")

        if patience_counter >= args.patience:
            print(f"\nEarly stopping at epoch {epoch}. Best mIoU={best_miou:.4f} (epoch {best_epoch})")
            break

    if patience_counter < args.patience:
        print(f"\nTraining complete. Best mIoU: {best_miou:.4f} (epoch {best_epoch})")
    writer.close()


if __name__ == '__main__':
    main()
