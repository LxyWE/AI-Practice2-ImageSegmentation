"""
Evaluate a trained PIDNet model on CamVid test set.
Generates: predicted mask visualisations, per-class IoU table, confusion matrix.
Usage: python test.py --checkpoint checkpoints/best_model.pth
"""
import os
import sys
import argparse
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.pidnet import PIDNet
from dataset.camvid import CamVidDataset, CamVidClassMapper
from utils.metrics import compute_iou, compute_pixel_accuracy, ConfusionMatrix


@torch.no_grad()
def evaluate(model, loader, device, num_classes, ignore_index, save_dir):
    model.eval()
    cm = ConfusionMatrix(num_classes)
    pixel_accs = []

    os.makedirs(os.path.join(save_dir, 'visuals'), exist_ok=True)

    for i, (images, labels) in enumerate(loader):
        images = images.to(device)
        labels = labels.to(device).long()

        outputs = model(images)
        preds = outputs.argmax(dim=1)  # (N, H, W)

        # Update confusion matrix
        for j in range(preds.size(0)):
            pred_np = preds[j].cpu().numpy()
            label_np = labels[j].cpu().numpy()
            cm.update(pred_np, label_np)
            acc = compute_pixel_accuracy(preds[j].cpu(), labels[j].cpu(), ignore_index)
            pixel_accs.append(acc)

        # Save visualisation for first 20 samples
        if i < 20:
            pred_np = preds[0].cpu().numpy()
            label_np = labels[0].cpu().numpy()
            pred_rgb = CamVidClassMapper.class_to_rgb(pred_np)
            label_rgb = CamVidClassMapper.class_to_rgb(label_np)

            Image.fromarray(pred_rgb).save(
                os.path.join(save_dir, 'visuals', f'{i:04d}_pred.png'))
            Image.fromarray(label_rgb).save(
                os.path.join(save_dir, 'visuals', f'{i:04d}_gt.png'))

    ious, miou = cm.compute_iou()
    mean_pix_acc = np.mean(pixel_accs) if pixel_accs else 0.0
    return ious, miou, mean_pix_acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str,
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'checkpoints', 'best_model.pth'))
    parser.add_argument('--data_root', type=str,
                    default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'CamVid'))
    parser.add_argument('--num_classes', type=int, default=32)
    parser.add_argument('--ignore_index', type=int, default=30)
    parser.add_argument('--save_dir', type=str, default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results'))
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load model
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = PIDNet(num_classes=args.num_classes, variant=ckpt.get('variant', 's')).to(device)
    model.load_state_dict(ckpt['model_state'])
    print(f"Loaded checkpoint from epoch {ckpt['epoch']}, mIoU (val) = {ckpt['miou']:.4f}")

    # Data
    test_set = CamVidDataset(args.data_root, 'test', augment=False)
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)
    print(f"Test set: {len(test_set)} images")

    # Evaluate
    ious, miou, pix_acc = evaluate(model, test_loader, device, args.num_classes,
                                    args.ignore_index, args.save_dir)

    # Print results
    print(f"\n{'='*50}")
    print(f"Test Results")
    print(f"{'='*50}")
    print(f"Pixel Accuracy: {pix_acc:.4f}")
    print(f"Mean IoU:       {miou:.4f}")
    print(f"\nPer-class IoU:")

    classes = CamVidClassMapper.CLASS_NAMES
    name_width = max(len(c) for c in classes)
    for i, (name, iou_val) in enumerate(zip(classes, ious)):
        marker = " (ignored)" if i == args.ignore_index else ""
        print(f"  {name:>{name_width}s}: {iou_val:.4f}{marker}")

    # Save to file
    with open(os.path.join(args.save_dir, 'test_results.txt'), 'w') as f:
        f.write(f"Pixel Accuracy: {pix_acc:.4f}\n")
        f.write(f"Mean IoU: {miou:.4f}\n\n")
        f.write("Per-class IoU:\n")
        for name, iou_val in zip(classes, ious):
            marker = " (ignored)" if i == args.ignore_index else ""
            f.write(f"  {name}: {iou_val:.4f}{marker}\n")

    print(f"\nResults saved to {args.save_dir}/")


if __name__ == '__main__':
    main()
