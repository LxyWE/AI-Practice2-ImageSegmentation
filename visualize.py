"""
Generate visualisation and statistical analysis for all three segmentation experiments.
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out_dir = os.path.dirname(os.path.abspath(__file__))

# ═══════════════════ DATA ═══════════════════

# --- CamVid ---
camvid_classes = [
    'Animal', 'Archway', 'Bicyclist', 'Bridge', 'Building', 'Car',
    'CartLugg.', 'Child', 'Column', 'Fence', 'LaneDriv', 'LaneNonDr',
    'MiscText', 'MotoScoot', 'OtherMov', 'ParkingBl', 'Pedestrian',
    'Road', 'RoadShdr', 'Sidewalk', 'SignSymb', 'Sky', 'SUV',
    'TraffCone', 'TraffLigh', 'Train', 'Tree', 'TruckBus', 'Tunnel',
    'Vegetatn', 'Void', 'Wall'
]
camvid_iou = np.array([
    0.0000, 0.0730, 0.5630, 0.5669, 0.8099, 0.6392,
    0.0065, 0.2688, 0.2796, 0.5234, 0.4695, 0.0000,
    0.1966, 0.0071, 0.4144, 0.4647, 0.4154,
    0.8844, 0.3288, 0.7853, 0.3829, 0.9095, 0.1664,
    0.0000, 0.5643, np.nan, 0.7441, 0.1081, np.nan,
    0.4584, 0.0000, 0.5622
])
camvid_miou = 0.3877
camvid_pix_acc = 0.8890

# --- DSB ---
dsb_dice_mean, dsb_dice_std = 0.8970, 0.0873
dsb_iou_bg, dsb_iou_nuclei = 0.9617, 0.8230
dsb_miou = 0.8924

# --- Crack ---
crack_dice_mean, crack_dice_std = 0.7796, 0.1121
crack_iou_bg, crack_iou_crack = 0.9832, 0.6509
crack_miou = 0.8171

# ═══════════════════ FIGURE 1: Summary comparison ═══════════════════
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# mIoU bar
datasets = ['CamVid\n(32-class, street)', 'DSB 2018\n(2-class, nuclei)', 'Crack\n(2-class, pavement)']
mious = [camvid_miou, dsb_miou, crack_miou]
colors = ['#4472C4', '#ED7D31', '#70AD47']
ax = axes[0]
bars = ax.bar(datasets, mious, color=colors, edgecolor='white', linewidth=1.2)
for bar, val in zip(bars, mious):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015,
            f'{val:.3f}', ha='center', va='bottom', fontsize=13, fontweight='bold')
ax.set_ylabel('Mean IoU', fontsize=13)
ax.set_title('Test mIoU Comparison Across Datasets', fontsize=14, fontweight='bold')
ax.set_ylim(0, 1.05)
ax.grid(axis='y', alpha=0.3)

# Pixel accuracy + Dice
ax = axes[1]
x = np.arange(3)
w = 0.35
ax.bar(x - w/2, [camvid_pix_acc, dsb_miou, crack_miou], w,
       label='mIoU', color='#4472C4', edgecolor='white')
ax.bar(x + w/2, [0.0, dsb_dice_mean, crack_dice_mean], w,
       label='Dice', color='#ED7D31', edgecolor='white')
ax.set_xticks(x)
ax.set_xticklabels(datasets)
ax.set_ylabel('Score', fontsize=13)
ax.set_title('Binary: mIoU vs Dice', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.set_ylim(0, 1.05)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
fig.savefig(os.path.join(out_dir, 'summary_comparison.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: summary_comparison.png")

# ═══════════════════ FIGURE 2: CamVid per-class IoU ═══════════════════
fig, ax = plt.subplots(figsize=(16, 6))
valid_mask = ~np.isnan(camvid_iou)
x_idx = np.arange(len(camvid_classes))[valid_mask]
values = camvid_iou[valid_mask]
labels = [camvid_classes[i] for i in x_idx]

# Sort by IoU
order = np.argsort(values)
x_sorted = np.arange(len(order))
vals_sorted = values[order]
labels_sorted = [labels[i] for i in order]

bar_colors = []
for v in vals_sorted:
    if v < 0.1:
        bar_colors.append('#E74C3C')
    elif v < 0.4:
        bar_colors.append('#F39C12')
    elif v < 0.6:
        bar_colors.append('#3498DB')
    else:
        bar_colors.append('#27AE60')

ax.barh(x_sorted, vals_sorted, color=bar_colors, edgecolor='white', linewidth=0.5)
ax.set_yticks(x_sorted)
ax.set_yticklabels(labels_sorted, fontsize=9)
ax.set_xlabel('IoU', fontsize=13)
ax.set_title('CamVid Per-Class IoU (Test Set, mIoU=0.388)', fontsize=14, fontweight='bold')
ax.axvline(x=camvid_miou, color='red', linestyle='--', linewidth=1.5, label=f'mIoU={camvid_miou:.3f}')
ax.legend(fontsize=11)
ax.set_xlim(0, 1.0)
ax.grid(axis='x', alpha=0.3)

plt.tight_layout()
fig.savefig(os.path.join(out_dir, 'camvid_per_class.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: camvid_per_class.png")

# ═══════════════════ FIGURE 3: Foreground IoU (the hard part) ═══════════════════
fig, ax = plt.subplots(figsize=(8, 5))
fg_labels = ['DSB\nNuclei', 'Crack\nCrack', 'CamVid\n(avg fg)']
fg_ious = [dsb_iou_nuclei, crack_iou_crack, np.nanmean(camvid_iou[~np.isnan(camvid_iou)])]
colors_fg = ['#ED7D31', '#70AD47', '#4472C4']
bars = ax.bar(fg_labels, fg_ious, color=colors_fg, edgecolor='white', linewidth=1.2)
for bar, val in zip(bars, fg_ious):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
            f'{val:.3f}', ha='center', va='bottom', fontsize=13, fontweight='bold')
ax.set_ylabel('IoU (foreground / positive class)', fontsize=13)
ax.set_title('Foreground IoU: The Real Challenge', fontsize=14, fontweight='bold')
ax.set_ylim(0, 1.05)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
fig.savefig(os.path.join(out_dir, 'foreground_iou.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: foreground_iou.png")

# ═══════════════════ FIGURE 4: Dice distribution comparison ═══════════════════
fig, ax = plt.subplots(figsize=(7, 5))
x_pos = [1, 2]
means = [dsb_dice_mean, crack_dice_mean]
stds = [dsb_dice_std, crack_dice_std]
ax.bar(x_pos, means, yerr=stds, capsize=10, color=['#ED7D31', '#70AD47'],
       edgecolor='white', linewidth=1.2, width=0.5)
ax.set_xticks(x_pos)
ax.set_xticklabels(['DSB 2018 (Nuclei)', 'Crack (Pavement)'])
ax.set_ylabel('Dice Score', fontsize=13)
ax.set_title('Binary Segmentation: Dice Score Comparison', fontsize=14, fontweight='bold')
for i, (m, s) in enumerate(zip(means, stds), 1):
    ax.text(i, m + s + 0.02, f'{m:.3f} +/- {s:.3f}', ha='center', fontsize=12, fontweight='bold')
ax.set_ylim(0, 1.05)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
fig.savefig(os.path.join(out_dir, 'dice_comparison.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: dice_comparison.png")

# ═══════════════════ FIGURE 5: CamVid class distribution analysis ═══════════════════
# Split by frequency: high-frequency (road/sky/building) vs low-frequency
high_freq = ['Road', 'Sky', 'Building', 'Tree', 'Sidewalk', 'Car']
low_freq = ['Animal', 'CartLugg.', 'MotoScoot', 'TraffCone', 'LaneNonDr',
            'Train', 'Tunnel', 'SUV', 'TruckBus']

high_vals = [camvid_iou[camvid_classes.index(c)] for c in high_freq]
low_vals = [camvid_iou[camvid_classes.index(c)] for c in low_freq]

fig, ax = plt.subplots(figsize=(8, 5))
x = np.arange(2)
w = 0.4
h_bar = ax.bar(x[0], np.nanmean(high_vals), w, yerr=np.nanstd(high_vals),
               capsize=8, color='#27AE60', edgecolor='white', linewidth=1.2)
l_bar = ax.bar(x[1], np.nanmean(low_vals), w, yerr=np.nanstd(low_vals),
               capsize=8, color='#E74C3C', edgecolor='white', linewidth=1.2)
ax.set_xticks(x)
ax.set_xticklabels(['High-frequency\n(Road/Sky/Building...)', 'Low-frequency\n(Animal/Train/Tunnel...)'])
ax.set_ylabel('Mean IoU', fontsize=13)
ax.set_title('CamVid: High vs Low Frequency Classes', fontsize=14, fontweight='bold')
ax.set_ylim(0, 1.0)
ax.grid(axis='y', alpha=0.3)
ax.text(x[0] - w/2, np.nanmean(high_vals) + 0.03,
        f'{np.nanmean(high_vals):.3f}', ha='center', fontsize=13, fontweight='bold')
ax.text(x[1] + w/2, np.nanmean(low_vals) + 0.03,
        f'{np.nanmean(low_vals):.3f}', ha='center', fontsize=13, fontweight='bold')
plt.tight_layout()
fig.savefig(os.path.join(out_dir, 'camvid_frequency_analysis.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: camvid_frequency_analysis.png")

print(f"\nAll figures saved to: {out_dir}")
