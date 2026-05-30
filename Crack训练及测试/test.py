"""
Evaluate trained PIDNet on STU_CamCrack792 test set.
Usage: python test.py
"""
import os
import sys
import argparse
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.pidnet import PIDNet
from dataset.crack import CrackDataset, collect_ids, split_ids
from utils.metrics import compute_iou


def compute_dice(pred, target, smooth=1e-6):
    pred, target = pred.flatten().float(), target.flatten().float()
    intersection = (pred * target).sum()
    return ((2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)).item()


@torch.no_grad()
def evaluate(model, loader, device, save_dir):
    model.eval()
    all_dice, all_iou_bg, all_iou_fg = [], [], []

    os.makedirs(os.path.join(save_dir, 'visuals'), exist_ok=True)

    for i, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device).long()
        preds = model(images).argmax(dim=1)

        for j in range(preds.size(0)):
            pred_np, label_np = preds[j].cpu().numpy(), labels[j].cpu().numpy()
            all_dice.append(compute_dice(torch.from_numpy(pred_np), torch.from_numpy(label_np)))
            ious, _, _ = compute_iou(torch.from_numpy(pred_np), torch.from_numpy(label_np), 2)
            all_iou_bg.append(ious[0])
            all_iou_fg.append(ious[1])

            if i < 20:
                vis = np.zeros((pred_np.shape[0], pred_np.shape[1], 3), dtype=np.uint8)
                tp = (pred_np == 1) & (label_np == 1)
                fn = (pred_np == 0) & (label_np == 1)
                fp = (pred_np == 1) & (label_np == 0)
                vis[tp], vis[fn], vis[fp] = [0, 255, 0], [255, 0, 0], [0, 0, 255]
                Image.fromarray(vis).save(os.path.join(save_dir, 'visuals', f'{i:04d}_overlay.png'))
                Image.fromarray(pred_np.astype(np.uint8) * 255).save(os.path.join(save_dir, 'visuals', f'{i:04d}_pred.png'))

    print(f"\n{'='*50}\nCrack Test Results ({len(all_dice)} images)\n{'='*50}")
    print(f"Mean Dice:          {np.mean(all_dice):.4f} +/- {np.std(all_dice):.4f}")
    print(f"Mean IoU (bg):      {np.nanmean(all_iou_bg):.4f}")
    print(f"Mean IoU (crack):   {np.nanmean(all_iou_fg):.4f}")
    print(f"Mean mIoU:          {np.nanmean([all_iou_bg, all_iou_fg]):.4f}")

    with open(os.path.join(save_dir, 'test_results.txt'), 'w') as f:
        f.write(f"Mean Dice: {np.mean(all_dice):.4f} +/- {np.std(all_dice):.4f}\n")
        f.write(f"Mean IoU (bg): {np.nanmean(all_iou_bg):.4f}\n")
        f.write(f"Mean IoU (crack): {np.nanmean(all_iou_fg):.4f}\n")
        f.write(f"Mean mIoU: {np.nanmean([all_iou_bg, all_iou_fg]):.4f}\n")

    return np.mean(all_dice)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str,
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'checkpoints', 'best_model.pth'))
    parser.add_argument('--data_root', type=str,
                        default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'STU_CamCrack792'))
    parser.add_argument('--save_dir', type=str,
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results'))
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = PIDNet(num_classes=2, variant=ckpt.get('variant', 's')).to(device)
    model.load_state_dict(ckpt['model_state'])
    print(f"Loaded checkpoint epoch {ckpt['epoch']}, val mIoU={ckpt['miou']:.4f}")

    all_ids = collect_ids(args.data_root)
    _, _, test_ids = split_ids(all_ids)
    test_set = CrackDataset(args.data_root, test_ids, augment=False)
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)
    print(f"Test set: {len(test_set)} images")

    evaluate(model, test_loader, device, args.save_dir)
    print(f"\nResults saved to {args.save_dir}/")


if __name__ == '__main__':
    main()
