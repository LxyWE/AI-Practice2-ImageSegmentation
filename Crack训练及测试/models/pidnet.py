"""
PIDNet: A Real-time Semantic Segmentation Network (CVPR 2023)
Pure PyTorch re-implementation for CamVid dataset.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

BatchNorm2d = nn.BatchNorm2d


class ConvBNReLU(nn.Module):
    """Conv + BatchNorm + ReLU combo."""
    def __init__(self, in_c, out_c, k=3, s=1, p=1, bias=False):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, k, s, p, bias=bias)
        self.bn = BatchNorm2d(out_c)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class BasicBlock(nn.Module):
    """Residual basic block: two 3x3 convs with skip connection."""
    expansion = 1

    def __init__(self, in_c, out_c, stride=1, downsample=None):
        super().__init__()
        self.conv1 = ConvBNReLU(in_c, out_c, k=3, s=stride, p=1)
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_c, out_c, 3, 1, 1, bias=False),
            BatchNorm2d(out_c))
        self.downsample = downsample
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = x if self.downsample is None else self.downsample(x)
        out = self.conv1(x)
        out = self.conv2(out)
        out += residual
        return self.relu(out)


class Bottleneck(nn.Module):
    """Residual bottleneck: 1x1 -> 3x3 -> 1x1."""
    expansion = 4

    def __init__(self, in_c, out_c, stride=1, downsample=None):
        super().__init__()
        mid_c = out_c // 4
        self.conv1 = ConvBNReLU(in_c, mid_c, k=1, s=1, p=0)
        self.conv2 = ConvBNReLU(mid_c, mid_c, k=3, s=stride, p=1)
        self.conv3 = nn.Sequential(
            nn.Conv2d(mid_c, out_c, 1, bias=False),
            BatchNorm2d(out_c))
        self.downsample = downsample
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = x if self.downsample is None else self.downsample(x)
        out = self.conv1(x)
        out = self.conv2(out)
        out = self.conv3(out)
        out += residual
        return self.relu(out)


class LayerBuilder:
    """Build a stack of residual blocks for one stage."""

    @staticmethod
    def make_layer(block, in_c, out_c, blocks, stride=1):
        downsample = None
        if stride != 1 or in_c != out_c * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(in_c, out_c * block.expansion, 1, stride, bias=False),
                BatchNorm2d(out_c * block.expansion))

        layers = [block(in_c, out_c * block.expansion, stride, downsample)]
        in_c = out_c * block.expansion
        for _ in range(1, blocks):
            layers.append(block(in_c, out_c * block.expansion))
        return nn.Sequential(*layers)


class Stem(nn.Module):
    """Input stem: two conv layers reducing spatial size by 4x."""
    def __init__(self, in_c=3, out_c=64):
        super().__init__()
        self.conv1 = ConvBNReLU(in_c, out_c, k=3, s=2, p=1)
        self.conv2 = ConvBNReLU(out_c, out_c, k=3, s=2, p=1)

    def forward(self, x):
        return self.conv2(self.conv1(x))


class BagModule(nn.Module):
    """
    Boundary-Attention-Guided (BAG) fusion module.
    Fuses P-branch (detail), I-branch (semantic), and D-branch (boundary) features.
    """
    def __init__(self, p_c, i_c, d_c, out_c=None):
        super().__init__()
        out_c = out_c or p_c
        # Detail → Semantic: downsample P to match I's resolution
        self.p_to_i = nn.Sequential(
            ConvBNReLU(p_c, p_c, k=3, s=2, p=1),
            ConvBNReLU(p_c, i_c, k=3, s=1, p=1))
        # Semantic → Detail: upsample I to match P's resolution
        self.i_to_p = nn.Sequential(
            ConvBNReLU(i_c, i_c, k=1),
            ConvBNReLU(i_c, p_c, k=3, s=1, p=1))
        # Boundary guided fusion
        self.d_conv = nn.Sequential(
            ConvBNReLU(d_c, d_c, k=3, s=1, p=1),
            nn.Conv2d(d_c, 1, kernel_size=1, bias=False),
            nn.Sigmoid())
        # Output projection
        self.out_conv = ConvBNReLU(p_c + p_c, out_c, k=3, s=1, p=1)

    def forward(self, p, i, d):
        # Detail features to I branch (downsampled)
        p_down = self.p_to_i(p)
        # Semantic features to P branch (upsampled)
        height, width = p.size(2), p.size(3)
        i_up = F.interpolate(self.i_to_p(i), size=(height, width), mode='bilinear', align_corners=True)
        # Boundary attention
        d_attn = F.interpolate(self.d_conv(d), size=(height, width), mode='bilinear', align_corners=True)
        # Fuse: i_up weighted by boundary, concatenated with p
        fused = torch.cat([p, i_up * d_attn], dim=1)
        return self.out_conv(fused), p_down


class PIDNet(nn.Module):
    """
    PIDNet for semantic segmentation.

    Args:
        num_classes: number of output classes (e.g., 32 for CamVid including Void)
        variant: 's' (small), 'm' (medium), 'l' (large)
    """
    def __init__(self, num_classes=32, variant='s'):
        super().__init__()
        self.num_classes = num_classes

        # Variant configs: (m, n, base_c)
        # m: number of basic blocks, n: number of bottleneck blocks, base_c: base channels
        if variant == 's':
            m, n, base_c = 2, 3, 32
        elif variant == 'm':
            m, n, base_c = 2, 3, 64
        else:  # 'l'
            m, n, base_c = 3, 4, 64

        # --- Stem ---
        self.stem = Stem(3, base_c * 2)  # output: H/4 x W/4

        # --- P Branch (Detail) ---
        # Stage P1: H/4 → H/4, channels base_c*2
        self.p_layer1 = LayerBuilder.make_layer(BasicBlock, base_c * 2, base_c, m)
        # Stage P2: H/4 → H/8
        self.p_layer2 = self._make_p_stage(base_c, base_c * 2, m, stride=2)
        # Stage P3: H/8 → H/16
        self.p_layer3 = self._make_p_stage(base_c * 2, base_c * 4, m, stride=2)

        # --- I Branch (Semantic) ---
        # Stage I1: H/4 → H/8
        self.i_layer1 = LayerBuilder.make_layer(Bottleneck, base_c * 2, base_c, n, stride=2)
        # Stage I2: H/8 → H/16
        self.i_layer2 = LayerBuilder.make_layer(Bottleneck, base_c * 4, base_c * 2, n, stride=2)
        # Stage I3: H/16 → H/32
        self.i_layer3 = LayerBuilder.make_layer(Bottleneck, base_c * 8, base_c * 4, n, stride=2)

        # --- D Branch (Boundary) ---
        self.d_layer1 = LayerBuilder.make_layer(BasicBlock, base_c * 2, base_c, m)
        self.d_layer2 = self._make_p_stage(base_c, base_c * 2, m, stride=2)
        self.d_layer3 = self._make_p_stage(base_c * 2, base_c * 4, m, stride=2)

        # --- BAG Modules ---
        self.bag1 = BagModule(base_c, base_c * 4, base_c)
        self.bag2 = BagModule(base_c * 2, base_c * 8, base_c * 2)
        self.bag3 = BagModule(base_c * 4, base_c * 16, base_c * 4)

        # --- Segmentation Head ---
        seg_in_c = base_c + base_c * 2 + base_c * 4
        self.seg_head = nn.Sequential(
            ConvBNReLU(seg_in_c, base_c * 4, k=3, p=1),
            nn.Dropout2d(0.1),
            nn.Conv2d(base_c * 4, num_classes, kernel_size=1))

    def _make_p_stage(self, in_c, out_c, blocks, stride=1):
        """Make a P-branch stage with a custom first block for stride."""
        layers = []
        if stride != 1:
            layers.append(nn.Sequential(
                ConvBNReLU(in_c, in_c, k=3, s=stride, p=1),
                ConvBNReLU(in_c, out_c, k=3, s=1, p=1)))
        else:
            layers.append(ConvBNReLU(in_c, out_c, k=3, s=1, p=1))
        for _ in range(1, blocks):
            layers.append(ConvBNReLU(out_c, out_c, k=3, s=1, p=1))
        return nn.Sequential(*layers)

    def forward(self, x):
        h, w = x.size(2), x.size(3)

        # Stem
        feat = self.stem(x)  # H/4

        # --- Layer 1 ---
        p1 = self.p_layer1(feat)
        i1 = self.i_layer1(feat)
        d1 = self.d_layer1(feat)
        p1_out, p1_down = self.bag1(p1, i1, d1)

        # --- Layer 2 ---
        p2 = self.p_layer2(p1_out)
        i2 = self.i_layer2(p1_down)
        d2 = self.d_layer2(d1)
        p2_out, p2_down = self.bag2(p2, i2, d2)

        # --- Layer 3 ---
        p3 = self.p_layer3(p2_out)
        i3 = self.i_layer3(p2_down)
        d3 = self.d_layer3(d2)
        p3_out, _ = self.bag3(p3, i3, d3)

        # --- Fuse multi-scale P outputs ---
        p2_up = F.interpolate(p2_out, size=p1_out.size()[2:], mode='bilinear', align_corners=True)
        p3_up = F.interpolate(p3_out, size=p1_out.size()[2:], mode='bilinear', align_corners=True)
        fused = torch.cat([p1_out, p2_up, p3_up], dim=1)

        # Segmentation head
        seg = self.seg_head(fused)
        seg = F.interpolate(seg, size=(h, w), mode='bilinear', align_corners=True)

        return seg


def count_parameters(model):
    """Return total trainable parameters in millions."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6


if __name__ == '__main__':
    model = PIDNet(num_classes=32, variant='s')
    print(f"PIDNet-S: {count_parameters(model):.2f}M params")

    x = torch.randn(2, 3, 720, 960)
    with torch.no_grad():
        out = model(x)
    print(f"Input: {x.shape} -> Output: {out.shape}")
