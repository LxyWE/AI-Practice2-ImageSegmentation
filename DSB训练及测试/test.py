"""
Evaluate trained PIDNet on DSB 2018 test set.
Outputs: predicted masks, per-image Dice/IoU, summary statistics.
Usage: python test.py --checkpoint checkpoints/best_model.pth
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
from dataset.dsb import DSBDataset, split_ids
from utils.metrics import compute_iou


def compute_dice(pred, target, smooth=1e-6):
    pred = pred.flatten().float()
    target = target.flatten().float()
    intersection = (pred * target).sum()
    return ((2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)).item()


@torch.no_grad()
def evaluate(model, loader, device, save_dir):
    model.eval()
    all_dice = []
    all_iou_bg = []
    all_iou_fg = []

    os.makedirs(os.path.join(save_dir, 'visuals'), exist_ok=True)

    for i, (images, labels) in enumerate(loader):
        images = images.to(device)
        labels = labels.to(device).long()

        outputs = model(images)
        preds = outputs.argmax(dim=1)

        for j in range(preds.size(0)):
            pred_np = preds[j].cpu().numpy()
            label_np = labels[j].cpu().numpy()

            dice = compute_dice(torch.from_numpy(pred_np), torch.from_numpy(label_np))
            ious, _, _ = compute_iou(torch.from_numpy(pred_np), torch.from_numpy(label_np), 2)

            all_dice.append(dice)
            all_iou_bg.append(ious[0])
            all_iou_fg.append(ious[1])

            if i < 20:
                # Save overlay visualisation: green=TP, red=FN, blue=FP
                vis = np.zeros((pred_np.shape[0], pred_np.shape[1], 3), dtype=np.uint8)
                tp = (pred_np == 1) & (label_np == 1)
                fn = (pred_np == 0) & (label_np == 1)
                fp = (pred_np == 1) & (label_np == 0)
                vis[tp] = [0, 255, 0]
                vis[fn] = [255, 0, 0]
                vis[fp] = [0, 0, 255]
                Image.fromarray(vis).save(
                    os.path.join(save_dir, 'visuals', f'{i:04d}_overlay.png'))

                # Save binary prediction
                Image.fromarray(pred_np.astype(np.uint8) * 255).save(
                    os.path.join(save_dir, 'visuals', f'{i:04d}_pred.png'))

    print(f"\n{'='*50}")
    print(f"DSB 2018 Test Results ({len(all_dice)} images)")
    print(f"{'='*50}")
    print(f"Mean Dice:          {np.mean(all_dice):.4f} +/- {np.std(all_dice):.4f}")
    print(f"Mean IoU (bg):      {np.nanmean(all_iou_bg):.4f}")
    print(f"Mean IoU (nuclei):  {np.nanmean(all_iou_fg):.4f}")
    print(f"Mean mIoU:          {np.nanmean([all_iou_bg, all_iou_fg]):.4f}")

    with open(os.path.join(save_dir, 'test_results.txt'), 'w') as f:
        f.write(f"Mean Dice: {np.mean(all_dice):.4f} +/- {np.std(all_dice):.4f}\n")
        f.write(f"Mean IoU (bg): {np.nanmean(all_iou_bg):.4f}\n")
        f.write(f"Mean IoU (nuclei): {np.nanmean(all_iou_fg):.4f}\n")
        f.write(f"Mean mIoU: {np.nanmean([all_iou_bg, all_iou_fg]):.4f}\n")

    return np.mean(all_dice)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str,
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'checkpoints', 'best_model.pth'))
    parser.add_argument('--data_root', type=str,
                        default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                            'data-science-bowl-2018', 'stage1_train'))
    parser.add_argument('--csv_path', type=str,
                        default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                            'data-science-bowl-2018', 'stage1_train_labels.csv',
                                            'stage1_train_labels.csv'))
    parser.add_argument('--num_classes', type=int, default=2)
    parser.add_argument('--save_dir', type=str, default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results'))
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load model
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = PIDNet(num_classes=args.num_classes, variant=ckpt.get('variant', 's')).to(device)
    model.load_state_dict(ckpt['model_state'])
    print(f"Loaded checkpoint epoch {ckpt['epoch']}, val mIoU={ckpt['miou']:.4f}")

    # Build test set (fixed split)
    all_ids = sorted([d for d in os.listdir(args.data_root)
                      if os.path.isdir(os.path.join(args.data_root, d))])
    _, _, test_ids = split_ids(all_ids)
    test_set = DSBDataset(args.data_root, args.csv_path, test_ids, augment=False)
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)
    print(f"Test set: {len(test_set)} images")

    evaluate(model, test_loader, device, args.save_dir)
    print(f"\nResults saved to {args.save_dir}/")


if __name__ == '__main__':
    main()
