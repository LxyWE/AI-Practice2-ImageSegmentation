# 实践二：图像分割算法实验

人工智能综合设计课程，占比 40%。

## 算法

调研对比 **PIDNet**（CVPR 2023）与 **SegNeXt**（2023），选择 PIDNet-S 在三类数据集上完成从零训练实验。

## 数据集

| 数据集 | 链接 | 类型 | 训练/测试 |
|--------|------|------|-----------|
| CamVid | [Kaggle](https://www.kaggle.com/datasets/carlolepelaars/camvid) | 街景 32 类 | 369 / 232 |
| DSB 2018 | [Kaggle](https://www.kaggle.com/competitions/data-science-bowl-2018) | 细胞核 2 类 | 469 / 67 |
| CamCrack792 | [Kaggle](https://www.kaggle.com/datasets/guijiezhu/stu-camcrack792) | 路面裂缝 2 类 | 554 / 80 |

## 环境

```
Python 3.10+
PyTorch 2.6+ / torchvision
pip install tensorboard pillow
```

## 运行

每个子文件夹（`CamVid训练及测试/`、`DSB训练及测试/`、`Crack训练及测试/`）独立运行：

```bash
# 训练
python train.py --data_root <数据集路径>

# 测试
python test.py
```

## 结果

| 数据集 | mIoU | 正面类别 IoU | Dice |
|--------|------|-------------|------|
| CamVid | 0.388 | 0.46 (均值) | — |
| DSB 2018 | 0.892 | 0.823 (核) | 0.897 |
| Crack | 0.817 | 0.651 (裂缝) | 0.780 |

训练平台：AutoDL RTX 4090 (24GB)，从零训练，未使用预训练权重。
