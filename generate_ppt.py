"""
实践二 PPT — minimal visual style, rich content, original vs prediction comparison.
"""
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
import os

# ═══════════ Design system (minimal) ═══════════
DARK    = RGBColor(0x1A, 0x1A, 0x1A)
GRAY    = RGBColor(0x55, 0x55, 0x55)
LIGHT   = RGBColor(0xAA, 0xAA, 0xAA)
ACCENT  = RGBColor(0x2F, 0x54, 0x96)
WHITE   = RGBColor(0xFF, 0xFF, 0xFF)
BG      = RGBColor(0xFA, 0xFA, 0xFA)
LINE    = RGBColor(0xE0, 0xE0, 0xE0)
W = Inches(13.333)
H = Inches(7.5)

prs = Presentation()
prs.slide_width = W
prs.slide_height = H

BASE = os.path.dirname(os.path.abspath(__file__))
CAM = os.path.join(BASE, '..', 'CamVid训练及测试', 'results', 'visuals')
DSB = os.path.join(BASE, 'DSB训练及测试', 'results', 'visuals')
CRK = os.path.join(BASE, 'Crack训练及测试', 'results', 'visuals')
ORIG = os.path.join(BASE, 'originals')
PROJ = os.path.join(BASE, '..', 'projects', '实践二_image_segmentation_ppt169_20260530', 'images')

# ═══════════ Helpers ═══════════
def set_bg(s, c=WHITE):
    s.background.fill.solid(); s.background.fill.fore_color.rgb = c

def T(s, l, t, w, h, txt, sz=13, c=GRAY, b=False, al=PP_ALIGN.LEFT, fn='Microsoft YaHei'):
    bx = s.shapes.add_textbox(l, t, w, h)
    tf = bx.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.text = txt; p.font.size = Pt(sz); p.font.color.rgb = c
    p.font.bold = b; p.font.name = fn; p.alignment = al
    return tf

def B(s, l, t, w, h, items, sz=12, c=GRAY):
    bx = s.shapes.add_textbox(l, t, w, h)
    tf = bx.text_frame; tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = item; p.font.size = Pt(sz); p.font.color.rgb = c
        p.font.name = 'Microsoft YaHei'; p.space_after = Pt(4)
    return tf

def HR(s, y):
    ln = s.shapes.add_shape(1, Inches(0.8), y, Inches(11.7), Inches(0.01))
    ln.fill.solid(); ln.fill.fore_color.rgb = LINE; ln.line.fill.background()

def page_num(s, n):
    T(s, Inches(12.5), Inches(7.1), Inches(0.6), Inches(0.3), str(n), 9, LIGHT, al=PP_ALIGN.RIGHT)

def header(s, title, subtitle=None):
    T(s, Inches(0.8), Inches(0.3), Inches(11.5), Inches(0.5), title, 24, DARK, True)
    T(s, Inches(0.8), Inches(0.7), Inches(11.5), Inches(0.3), subtitle or '', 11, LIGHT)
    HR(s, Inches(1.05))

def table(s, l, t, w, data, col_w=None):
    rows, cols = len(data), len(data[0])
    sh = s.shapes.add_table(rows, cols, l, t, w, Inches(rows * 0.38))
    tbl = sh.table
    if col_w:
        for i, cw in enumerate(col_w):
            tbl.columns[i].width = cw
    for r in range(rows):
        for c in range(cols):
            cell = tbl.cell(r, c); cell.text = ''
            p = cell.text_frame.paragraphs[0]; p.text = str(data[r][c])
            p.font.size = Pt(9); p.font.name = 'Microsoft YaHei'
            p.alignment = PP_ALIGN.CENTER
            if r == 0:
                p.font.bold = True; p.font.color.rgb = WHITE
                cell.fill.solid(); cell.fill.fore_color.rgb = ACCENT
            else:
                p.font.color.rgb = GRAY
                cell.fill.solid()
                cell.fill.fore_color.rgb = WHITE if r % 2 == 1 else RGBColor(0xF5,0xF7,0xFA)
    return tbl

def pic(s, path, l, t, w, h=None):
    if h: s.shapes.add_picture(path, l, t, w, h)
    else: s.shapes.add_picture(path, l, t, w)

# ═══════════════════ SLIDES ═══════════════════
BB = prs.slide_layouts[6]

# ── S1: Cover ──
s = prs.slides.add_slide(BB); set_bg(s, WHITE)
T(s, Inches(0.8), Inches(2.0), Inches(11.5), Inches(1.2), '实践二：图像分割算法实验', 36, DARK, True)
T(s, Inches(0.8), Inches(3.2), Inches(11.5), Inches(0.5), 'PIDNet vs SegNeXt 算法对比  ×  三数据集跨域评估', 16, LIGHT)
HR(s, Inches(4.0))
T(s, Inches(0.8), Inches(4.3), Inches(11.5), Inches(0.35), '人工智能综合设计课程  ·  占比 40%  ·  AutoDL RTX 5090  ·  PyTorch 2.6', 11, LIGHT)

# ── S2: TOC ──
s = prs.slides.add_slide(BB); header(s, '目录')
B(s, Inches(1.5), Inches(1.4), Inches(10), Inches(5.5), [
    '01  算法对比 —— PIDNet vs SegNeXt',
    '02  PIDNet 模型结构', '03  数据集介绍',
    '04  实验设置', '05  实验结果与统计分析', '06  总结'], sz=15, c=DARK); page_num(s, 2)

# ── S3: Comparison overview ──
s = prs.slides.add_slide(BB); header(s, '02  算法对比 —— 核心思想')

for col, (title, color, items) in enumerate([
    ('PIDNet', ACCENT, [
        '全称: Proportional-Integral-Derivative Network',
        '发表: CVPR 2023 (Xu et al.)',
        '路线: 多分支并行 + 控制理论映射',
        '核心: PID 控制器 → P/I/D 三支路',
        'P 支: 细节保留 (高分辨率, 浅通道)',
        'I 支: 语义聚合 (低分辨率, 深通道)',
        'D 支: 边界检测 (修正边缘超调)',
        '融合: BAG 边界注意力引导交互',
        '定位: 实时分割, 93.2 FPS (S)',
        '实现: 纯 PyTorch, 无重框架依赖',
    ]),
    ('SegNeXt', RGBColor(0xC0, 0x60, 0x00), [
        '全称: Segment Next (无官方缩写展开)',
        '发表: 2023 (Guo et al.)',
        '路线: 编码器-解码器 + 大核卷积注意力',
        '核心: MSCAN 多尺度卷积注意力',
        '编码器: 深度可分离大核 Conv (7×7→21×21)',
        '条带卷积: Strip Conv 替代全局自注意力',
        '解码头: Hamburger 低秩分解模块',
        '继承: 纯 CNN, 不引入 Transformer',
        '定位: 精度优先, 速度非设计目标',
        '实现: 依赖 MMSegmentation + mmcv',
    ]),
]):
    left = Inches(0.5 + col * 6.3)
    T(s, left, Inches(1.3), Inches(6), Inches(0.4), title, 18, color, True)
    ln = s.shapes.add_shape(1, left, Inches(1.22), Inches(5.8), Inches(0.02))
    ln.fill.solid(); ln.fill.fore_color.rgb = color; ln.line.fill.background()
    B(s, left, Inches(1.7), Inches(5.8), Inches(4), items, sz=11)
page_num(s, 3)

# ── S5: Architecture deep comparison ──
s = prs.slides.add_slide(BB); header(s, '02  架构设计对比 —— 宏观视图与微观机制')
B(s, Inches(0.8), Inches(1.3), Inches(11.5), Inches(2.2), [
    '▎架构设计哲学的分野',
    '   PIDNet 采用多分支并行架构 —— 细节、语义、边界三类信息在独立分支中各自由专门化的卷积层处理，通过 Bag 模块在 stage 末尾进行显式交互。',
    '   这种设计受 PID 控制理论的启发：D (微分) 分支输出的边界信号类似控制系统的微分预测项，用于抑制 P 和 I 融合时的超调 —— 即边缘区域的语义误分类。',
    '   SegNeXt 坚持经典编码器-解码器结构，将改进集中在算子层面。MSCAN 用大核深度卷积 + 条带卷积实现近似自注意力的感受野，无需引入 Transformer 的计算开销。',
    '',
    '▎特征融合策略对比',
    '   PIDNet: 显式跨分支交互 —— P→I (下采样注入细节), I→P (上采样注入语义), D 注意力图对流入 P 的语义做逐像素选择性加权。',
    '   边缘区域 D 激活高 → I→P 语义被抑制 → 避免跨类语义扩散；平坦区域 D 激活低 → I→P 语义充分流入 → 增强分类置信度。',
    '   SegNeXt: 隐式融合 —— 编码器内部 MSCAN 逐 stage 聚合多尺度上下文，解码器 Hamburger 模块压缩全局信息，无语义-细节显式分离设计。',
], sz=12); page_num(s, 4)

# ── S5: Performance comparison (table) ──
s = prs.slides.add_slide(BB); header(s, '02  性能对比')
table(s, Inches(0.8), Inches(1.3), Inches(11.5), [
    ['指标', 'PIDNet-S', 'SegNeXt-T', '差距与解读'],
    ['参数量', '7.9M (论文) / 4.95M (本实现)', '4.3M', '同量级; PIDNet 三支路独立卷积带来额外参数, SegNeXt 深度可分离卷积压缩更激进'],
    ['FLOPs (1024×2048)', '~44.7 GFLOPs', '~20.3 GFLOPs (估算)', 'SegNeXt FLOPs 更低; PIDNet 的 P 支路高分辨率 (H/4) 贡献主要计算量'],
    ['Cityscapes mIoU', '78.6% (test)', '81.3% (S, Cityscapes test)', 'SegNeXt +2.7pp, 但其 S 变体 (11.5M) > T 变体, 非 S-vs-T 严格对比'],
    ['推理速度', '93.2 FPS (RTX 3090)', '论文未报告 Cityscapes FPS', 'PIDNet 明确面向实时场景; SegNeXt Strip Conv 算子调度开销更大'],
    ['感受野', 'I 分支: 逐 stage 堆叠 ~128²', 'MSCAN 大核: 21×21', 'SegNeXt 单层感受野更大; PIDNet 靠逐级下采样 + 堆叠获得等效大视野'],
    ['边缘处理', 'D 分支 + BAG 显式边界注意力', '大核 Conv 隐式平滑', 'PIDNet 边缘优化是显式设计目标; SegNeXt 无专门边界机制'],
],
    col_w=[Inches(1.7), Inches(3.0), Inches(3.1), Inches(3.7)])

B(s, Inches(0.8), Inches(3.8), Inches(11.5), Inches(1.5), [
    '▎两模型代表了语义分割的两种不同优化方向: PIDNet 以速度为导向, 通过三支路并行 + 边界显式建模实现实时推理',
    '   SegNeXt 以精度为导向, 在大核深度可分离卷积的算子里寻找 CNN 路线的精度上限',
], sz=11); page_num(s, 5)

# ── S6: Structural efficiency analysis ──
s = prs.slides.add_slide(BB); header(s, '02  结构效率深度分析', '为什么 FLOPs 低 ≠ 推理快？')
B(s, Inches(0.8), Inches(1.3), Inches(11.5), Inches(5.8), [
    '▎PIDNet 为什么快 —— 架构层面的三个加速因素',
    '   (1) P 分支高分辨率保留: 输入 1/4 分辨率持续保持, 分割头无需从低分辨率逐级上采样, 省去反卷积/插值的计算和内存开销。',
    '   (2) 三支路 GPU 并发: P/I/D 分支在计算图上没有串行依赖, GPU 调度器可以将不同分支的 kernel 并发发射, 有效隐藏内存访问延迟。',
    '   (3) 标准卷积算子: 所有分支使用 Conv3×3 + BatchNorm + ReLU, 不包含非标准算子供 GPU 指令优化的路径成熟。',
    '   代价: Bag 模块的显式跨分支交互 (下采样/上采样/注意力融合) 引入了额外的参数 (~10-15% overhead) 和分支间同步点。',
    '',
    '▎SegNeXt 的"FLOPs 陷阱" —— 为什么计算量低不等于推理快',
    '   深度可分离卷积将标准卷积的乘加操作拆分为 depthwise (逐通道) + pointwise (1×1)。',
    '   以 21×21 大核为例: 标准 Conv 的 FLOPs = 21²×C×C ≈ 441C²; depthwise 降为 21²×C ≈ 441C, pointwise 为 C²。',
    '   参数和 FLOPs 确实压缩了, 但 depthwise 卷积的 arithmetic intensity (每次内存读取可执行的计算次数) 极低 —— 每个输入元素只参与一次乘法, 内存带宽成为瓶颈。',
    '   条带卷积 (H-strip 7×1 + V-strip 1×7) 进一步加剧了问题: 两个分离方向需要独立的输入特征图加载, 导致内存访问量翻倍,',
    '   且拆分为两次卷积增加了 kernel launch 次数, 对小 batch (推理时 batch=1) 尤其不利。',
    '   结论: SegNeXt 在 GPU 上的有效计算利用率可能不及 PIDNet, 虽然理论 FLOPs 更低但 wall-clock 推理时间未必占优。',
    '',
    '▎选 PIDNet 做实验的原因:',
    '   1. 架构可解释性强 —— P/I/D 分支与 PID 控制理论的映射关系清晰, 每个模块有明确的设计目的, 适合课程"理解模型为什么这样设计"。',
    '   2. 实时分割的应用价值明确 —— 93.2 FPS 使模型可直接用于自动驾驶、视频分析等延迟敏感场景。',
    '   3. 代码独立, 实验可控 —— 纯 PyTorch 实现不依赖任何重框架, 便于从头理解、修改和调试。',
], sz=11); page_num(s, 6)

# ── S7: PIDNet deep dive 1 ──
s = prs.slides.add_slide(BB); header(s, '03  PIDNet 模型结构', '从 PID 控制思想到三支路网络设计')
B(s, Inches(0.8), Inches(1.3), Inches(11.5), Inches(2.2), [
    '▎PIDNet 的核心创新在于将自动控制领域的 PID (比例-积分-微分) 控制器思想引入卷积网络架构设计。',
    '   PID 控制器通过三个并联组件来调节系统输出：P (比例项) 对当前误差做出快速比例响应；',
    '   I (积分项) 累积历史误差以消除稳态偏差；D (微分项) 预测误差趋势以抑制超调 (overshoot)。',
    '   Xu et al. 观察到：双分支分割网络 (细节支+语义支) 存在类似控制系统的"超调"问题 —— ',
    '   语义信息在边缘区域的扩散导致边界像素被误分类。引入第三条边界分支 (D) 提供边缘引导信号，',
    '   正好对应 PID 控制中 D 项的"抑制超调"功能。',
    '',
    '▎三支路设计',
], sz=12)

# Three column layout for branches
for col, (title, color, lines) in enumerate([
    ('P 分支 — Detail', ACCENT, [
        '空间分辨率: H/4 (最高)',
        '通道配置: 浅 (base_c → 2× → 4×)',
        '模块类型: BasicBlock (2×3×3 Conv)',
        '设计意图: 纹理、边缘、空间位置',
        '信息流: 保持高分辨率的细节信号',
    ]),
    ('I 分支 — Context', RGBColor(0xC0,0x60,0x00), [
        '空间分辨率: H/8 → H/16 → H/32',
        '通道配置: 深 (2× → 4× → 8× base_c)',
        '模块类型: Bottleneck (1×1→3×3→1×1)',
        '设计意图: 语义类别、全局上下文',
        '信息流: 快速下采样获取大感受野',
    ]),
    ('D 分支 — Boundary', RGBColor(0x50,0x80,0x50), [
        '空间分辨率: 跟随 P 分支',
        '输入来源: P 分支底层特征',
        '输出: Sigmoid → [0,1] 边界权重图',
        '设计意图: 识别物体边界位置',
        '信息流: 生成注意力图调控 P/I 融合',
    ]),
]):
    left = Inches(0.5 + col * 4.2)
    T(s, left, Inches(3.6), Inches(4), Inches(0.35), title, 13, color, True)
    ln = s.shapes.add_shape(1, left, Inches(3.55), Inches(3.8), Inches(0.015))
    ln.fill.solid(); ln.fill.fore_color.rgb = color; ln.line.fill.background()
    B(s, left, Inches(4.0), Inches(3.8), Inches(3), lines, sz=10)
page_num(s, 7)

# ── S8: BAG module ──
s = prs.slides.add_slide(BB); header(s, '03  BAG (Boundary-Attention-Guided) 融合模块')
B(s, Inches(0.8), Inches(1.3), Inches(11.5), Inches(5.5), [
    '▎BAG 模块是 PIDNet 的核心创新 —— 部署于每个 Stage 的末尾，负责三支路之间的特征交互。',
    '',
    '▎BAG 模块的三路数据流 (以第 k 个 Stage 为例)：',
    '   Step 1 — P → I 路径：P 分支当前输出经过 stride=2 下采样 (两个 3×3 Conv) → 注入 I 分支，作为下一 Stage I 分支的输入。',
    '       这一步将高分辨率的细节信息传递给语义分支，帮助 I 分支在更大的感受野下仍能保留空间定位。',
    '   Step 2 — I → P 路径：I 分支当前输出经过 1×1 + 3×3 Conv 转换通道后，bilinear 上采样至 P 分支的分辨率。',
    '       这一步将全局语义信息注入细节分支，使 P 分支的每个高分辨率位置获得类别感知的上下文。',
    '   Step 3 — D 注意力加权：D 分支输出通过 3×3 Conv → 1×1 Conv → Sigmoid，生成 [0,1] 的边界注意力图。',
    '       该注意力图对 Step 2 中 I→P 的语义信息进行逐像素加权 —— 边界区域 (D≈1) 语义被抑制，平坦区域 (D≈0) 语义充分流入。',
    '',
    '▎关键效果：物体内部像素获得强语义信号 → 类别判别置信度高；边界像素避免语义跨类扩散 → 边缘分割精度提升。',
    '   三个 Stage 依次递进：分辨率逐级降低、语义信息逐级增强、细节信息通过 P 分支的残差连接持续保留。',
    '',
    '▎分割头：三个 Stage 的 P 输出统一上采样至 H/4 → 通道拼接 → Conv(3×3) + Dropout(0.1) → Conv(1×1)→32 类 → bilinear 恢复原图分辨率。',
    '▎损失函数：OHEM (Online Hard Example Mining) CrossEntropy，ignore_index=30 (Void 类)，仅对 top-30% 困难像素回传梯度，防止简单像素主导训练。',
], sz=11); page_num(s, 8)

# ── S9: Datasets ──
s = prs.slides.add_slide(BB); header(s, '04  数据集介绍', '三类不同视觉域的语义分割数据')

table(s, Inches(0.8), Inches(1.3), Inches(11.5), [
    ['', 'CamVid', 'DSB 2018', 'CamCrack792'],
    ['领域', '城市街景 (自动驾驶)', '医学图像 (细胞核检测)', '工业视觉 (路面裂缝)'],
    ['图像数', '训练 369 / 测试 232', '训练 469 / 测试 67', '训练 554 / 测试 80'],
    ['输入尺寸', '720 × 960 px', '256 × 256 px (resized)', '256 × 256 px (resized)'],
    ['类别数', '32 (含 Void 忽略类)', '2 (细胞核 / 背景)', '2 (裂缝 / 背景)'],
    ['标注格式', 'RGB 彩色 PNG (32 色映射)', 'RLE 游程编码 (CSV)', '二值 PNG (255=裂缝)'],
    ['数据划分', '官方预置 train/val/test', '7:2:1 随机 (seed=42)', '7:2:1 随机 (seed=42)'],
    ['特征', '大类多 + 类别严重不均衡', '二分类 + 前景清晰', '二分类 + 前景极细 (<5%像素)'],
],
    col_w=[Inches(1.8), Inches(3.2), Inches(3.2), Inches(3.3)])

B(s, Inches(0.8), Inches(4.6), Inches(11.5), Inches(2.5), [
    '▎三类数据覆盖了城市场景、医学图像、工业检测三个截然不同的视觉域，满足课程对图像类型多样性的要求。',
    '▎任务难度谱系：CamVid (32 类多分类) >> DSB (2 类,前景清晰) > Crack (2 类,前景极细)。',
    '  预期从 CamVid 到 DSB 再到 Crack，模型性能将依次反映任务复杂度的递减和前景分割难度的递增。',
    '▎Crack 裂缝四种子类型 (横向/交错/块状/龟裂) 均合并为单一批次 "裂缝" 类做二分类任务。',
], sz=12); page_num(s, 9)

# ── S10: Experiment setup ──
s = prs.slides.add_slide(BB); header(s, '05  实验设置')
B(s, Inches(0.8), Inches(1.3), Inches(5.5), Inches(5.5), [
    '▎模型: PIDNet-S, 4.95M 可训练参数',
    '▎训练平台: AutoDL RTX 5090 (24 GB)',
    '▎框架: PyTorch 2.6 + CUDA 12.4',
    '▎优化器: AdamW (lr=1e-3, wd=5e-4)',
    '▎LR 策略: 5 轮 linear warmup (0.1→1.0)',
    '          → CosineAnnealing (eta_min=1e-6)',
    '▎早停: patience=15 (CamVid/DSB), 12 (Crack)',
    '▎无 ImageNet 预训练, 全部从零训练',
    '▎CamVid 增强: RandomResizedCrop (0.5~1.0×)',
    '        + 水平翻转 + ColorJitter (0.4,0.4,0.4,0.1)',
    '▎DSB/Crack 增强: 水平+竖直翻转 + ColorJitter',
    '▎评价: mIoU (全部), Dice (二分类), 像素准确率 (CamVid)',
    '▎CamVid 损失: OHEM CrossEntropy (top-30% 困难像素)',
    '▎DSB/Crack 损失: 标准 CrossEntropy',
    '▎类别数: 32 / 2 / 2 (num_classes 参数)',
], sz=11)

table(s, Inches(6.8), Inches(1.3), Inches(5.8), [
    ['', 'CamVid', 'DSB 2018', 'Crack'],
    ['输入尺寸', '720×960', '256×256', '256×256'],
    ['Batch Size', '8', '16', '16'],
    ['Epochs (max)', '100', '80', '60'],
    ['实际训练轮数', '100 (未早停)', '58 (早停触发)', '41 (早停触发)'],
    ['单轮耗时', '~12 秒', '~2 秒', '~2 秒'],
    ['总训练时间', '~22 分钟', '~4 分钟', '~3 分钟'],
    ['验证 mIoU (best)', '0.343', '0.894', 'N/A'],
],
    col_w=[Inches(1.5), Inches(1.4), Inches(1.4), Inches(1.4)])
page_num(s, 10)

# ── S11: Overall results ──
s = prs.slides.add_slide(BB); header(s, '06  实验结果总览')

table(s, Inches(0.8), Inches(1.3), Inches(11.5), [
    ['数据集', '类别', '测试集', 'mIoU', '正面类别 IoU', 'Dice', '像素准确率', '背景 IoU'],
    ['CamVid', '32', '232', '0.388', '0.46 (均值)', '—', '0.889', '—'],
    ['DSB 2018', '2', '67', '0.892', '0.823 (核)', '0.897 ± 0.087', '—', '0.962'],
    ['Crack', '2', '80', '0.817', '0.651 (裂缝)', '0.780 ± 0.112', '—', '0.983'],
],
    col_w=[Inches(1.4), Inches(0.6), Inches(0.8), Inches(0.9), Inches(1.7), Inches(1.9), Inches(1.5), Inches(1.2)])

B(s, Inches(0.8), Inches(2.8), Inches(11.5), Inches(4.5), [
    '▎发现 1: 任务复杂度主导分割性能上限。',
    '   CamVid (32 类) mIoU=0.39, DSB (2 类) mIoU=0.89, Crack (2 类) mIoU=0.82。',
    '   不能简单归结为"CamVid 模型差"——三类任务难度不在同一量级，直接对比 mIoU 数值没有意义。',
    '',
    '▎发现 2: 像素准确率是误导性指标。',
    '   CamVid 像素准确率 88.9% 但 mIoU 仅 38.8%。这是因为 Sky/Road/Building 等大类占据了绝大多数像素，',
    '   模型只需正确分类这几个大类即可获得高像素准确率，完全掩盖了 28 个小类的糟糕表现。',
    '',
    '▎发现 3: 二分类中背景 IoU 接近饱和，毫无区分度。',
    '   DSB 背景 IoU 0.962, Crack 背景 IoU 0.983 —— 两者都接近 1.0, 因为背景面积占比极大 (>90%)。',
    '   真正具有区分度的指标是正面类别 (细胞核/裂缝) 的 IoU 和 Dice，报告时应以这些指标为主。',
    '',
    '▎发现 4: 裂缝分割难度 > 细胞核分割。',
    '   DSB 核 IoU=0.82 vs Crack 裂缝 IoU=0.65。裂缝像素占比 <5%，宽度 <3px 的裂缝几乎完全漏检。',
    '   Dice 标准差 (Crack 0.112 > DSB 0.087) 说明不同裂缝形态的分割难度差异大于不同细胞密度的差异。',
], sz=11); page_num(s, 11)

# ── S12: CamVid per-class ──
s = prs.slides.add_slide(BB); header(s, '06  CamVid 逐类 IoU 分析')

pic(s, os.path.join(PROJ, 'camvid_per_class.png'), Inches(0.3), Inches(1.2), Inches(7.5), Inches(3.3))
pic(s, os.path.join(PROJ, 'camvid_frequency_analysis.png'), Inches(8.2), Inches(1.2), Inches(4.8), Inches(2.5))

B(s, Inches(0.3), Inches(4.6), Inches(12.5), Inches(2.8), [
    '▎左图：32 类按 IoU 升序排列 (红: <0.10 / 橙: 0.10-0.40 / 蓝: 0.40-0.60 / 绿: >0.60)。',
    '   IoU >0.80: Sky (0.91), Road (0.88), Building (0.81) —— 面积大、视觉特征稳定、样本充足',
    '   IoU 0.40-0.80: Sidewalk (0.79), Tree (0.74), Car (0.68), LaneMkgsDriv (0.47), Wall (0.56) —— 可接受',
    '   IoU <0.10: Animal (0.00), LaneNonDriv (0.00), CartLugg. (0.01), MotoScoot (0.01), TrafficCone (0.00) —— 完全失败',
    '   NaN: Train 和 Tunnel 在测试集中未出现任何像素',
    '',
    '▎右图：高频类均值 IoU=0.79 vs 低频类均值 IoU≈0.01, 差距 78 个百分点。',
    '   原因: (1) 训练集中低频类出现次数 <5 次; (2) 无预训练权重, 模型无法从少量样本中泛化;',
    '   (3) OHEM 损失倾向于关注高频类的困难像素而非低频类的稀有像素。',
], sz=10); page_num(s, 12)

# ── S13: CamVid visuals ──
s = prs.slides.add_slide(BB); header(s, '06  CamVid 分割效果', '每格: 上 = 原始街景图像  /  下 = PIDNet-S 预测分割图')
IMG_W = Inches(5.9)
IMG_H = Inches(1.25)
for i in range(4):
    col, row = i % 2, i // 2
    left = Inches(0.5 + col * 6.3)
    top_orig = Inches(1.25 + row * 3.05)
    top_pred = Inches(2.55 + row * 3.05)
    orig_path = os.path.join(ORIG, 'camvid', f'{i:04d}_orig.png')
    pred_path = os.path.join(CAM, f'{i:04d}_pred.png')
    # Label above each column pair
    T(s, left, Inches(top_orig.inches - 0.18), Inches(2.5), Inches(0.15),
      f'Sample {i+1}', 9, ACCENT, True)
    if os.path.exists(orig_path): pic(s, orig_path, left, top_orig, IMG_W, IMG_H)
    if os.path.exists(pred_path): pic(s, pred_path, left, top_pred, IMG_W, IMG_H)
    # Sub-labels
    T(s, left, Inches(top_orig.inches - 0.02), Inches(1), Inches(0.12), 'Original', 6, LIGHT)
    T(s, left, Inches(top_pred.inches - 0.02), Inches(1.8), Inches(0.12), 'PIDNet Prediction', 6, LIGHT)
page_num(s, 13)

# ── S14: DSB visuals ──
s = prs.slides.add_slide(BB); header(s, '06  DSB 2018 分割效果', 'Original  |  Prediction  |  Overlay (绿=TP / 红=FN / 蓝=FP)')
COL_W = Inches(1.7)
COL_GAP = Inches(0.08)
LABEL_Y = Inches(1.05)
IMG_Y = Inches(1.22)
IMG_H = Inches(1.7)
for i, idx in enumerate(['0000', '0005']):
    left = Inches(0.5 + i * 6.3)
    # Column labels
    for ci, (lbl, dx) in enumerate([('Original', 0), ('Prediction', COL_W + COL_GAP), ('Overlay', (COL_W + COL_GAP) * 2)]):
        T(s, left + dx, Inches(1.05), COL_W, Inches(0.15), lbl, 7, ACCENT, True)
    # Images
    orig_path = os.path.join(ORIG, 'dsb', f'{idx}_orig.png')
    pred_path = os.path.join(DSB, f'{idx}_pred.png')
    over_path = os.path.join(DSB, f'{idx}_overlay.png')
    if os.path.exists(orig_path): pic(s, orig_path, left, IMG_Y, COL_W, IMG_H)
    if os.path.exists(pred_path): pic(s, pred_path, left + COL_W + COL_GAP, IMG_Y, COL_W, IMG_H)
    if os.path.exists(over_path): pic(s, over_path, left + (COL_W + COL_GAP) * 2, IMG_Y, COL_W, IMG_H)
    T(s, left, Inches(3.0), Inches(5.5), Inches(0.12), f'Sample {i+1}', 8, LIGHT)

B(s, Inches(0.5), Inches(3.4), Inches(12), Inches(1.0), [
    '▎假阴性 (红色) 集中在细胞核边缘 — 模型对边界像素趋于保守。假阳性 (蓝色) 极少',
], sz=10, c=GRAY); page_num(s, 14)

# ── S15: Crack visuals ──
s = prs.slides.add_slide(BB); header(s, '06  CamCrack792 分割效果', 'Prediction  |  Overlay (绿=TP / 红=FN / 蓝=FP) — 无本地原图')
for i, idx in enumerate(['0000', '0005']):
    left = Inches(0.5 + i * 6.3)
    for ci, (lbl, dx) in enumerate([('Prediction', 0), ('Overlay', COL_W + COL_GAP)]):
        T(s, left + dx, LABEL_Y, COL_W, Inches(0.15), lbl, 7, ACCENT, True)
    pred_path = os.path.join(CRK, f'{idx}_pred.png')
    over_path = os.path.join(CRK, f'{idx}_overlay.png')
    if os.path.exists(pred_path): pic(s, pred_path, left, IMG_Y, COL_W, IMG_H)
    if os.path.exists(over_path): pic(s, over_path, left + COL_W + COL_GAP, IMG_Y, COL_W, IMG_H)
    T(s, left, Inches(3.0), Inches(5.5), Inches(0.12), f'Sample {i+1}', 8, LIGHT)

B(s, Inches(0.5), Inches(3.4), Inches(12), Inches(1.0), [
    '▎裂缝极细 (<3px) 几乎完全漏检 (红色为主), 宽度 >10px 检测率较好。Dice std=0.112 反映样本间难度差异',
], sz=10, c=GRAY); page_num(s, 15)

# ── S16: DSB + Crack data analysis ──
s = prs.slides.add_slide(BB); header(s, '06  DSB 2018 & Crack 统计对比')

table(s, Inches(0.8), Inches(1.3), Inches(11.5), [
    ['指标', 'DSB 2018', 'CamCrack792', '差距', '解读'],
    ['mIoU (test)', '0.892', '0.817', '+0.075', 'DSB 整体更高'],
    ['正面类别 IoU', '0.823 (细胞核)', '0.651 (裂缝)', '+0.172', '核心差距来自前景分割难度'],
    ['背景 IoU', '0.962', '0.983', '-0.021', '二者背景分割均接近饱和'],
    ['Dice 均值', '0.897', '0.780', '+0.117', 'DSB 前景分割更可靠'],
    ['Dice 标准差', '±0.087', '±0.112', '+0.025', 'Crack 样本间难度差异更大'],
    ['训练收敛轮数', '58 (早停)', '41 (早停)', '—', 'Crack 更快达到上限'],
],
    col_w=[Inches(2.2), Inches(2.2), Inches(2.2), Inches(1.4), Inches(3.5)])

pic(s, os.path.join(PROJ, 'dice_comparison.png'), Inches(0.8), Inches(4.1), Inches(6.0), Inches(3.0))
pic(s, os.path.join(PROJ, 'foreground_iou.png'), Inches(7.2), Inches(4.1), Inches(5.5), Inches(3.0))
page_num(s, 16)

# ── S17: Summary ──
s = prs.slides.add_slide(BB); header(s, '07  总结')

B(s, Inches(0.8), Inches(1.3), Inches(5.8), Inches(5.5), [
    '▎完成内容',
    '· 调研对比 PIDNet vs SegNeXt 两种语义分割算法',
    '· 深入分析了 PIDNet 的 P/I/D 三支路架构、',
    '  BAG 边界注意力融合机制、OHEM 损失函数',
    '· 在 CamVid / DSB 2018 / CamCrack792 三类',
    '  不同图像域上完成从零训练 + 测试评估',
    '· 进行了逐类 IoU、高低频对比、Dice 分布、',
    '  预测可视化等系统统计分析',
    '',
    '▎关键发现',
    '· 分割性能由任务复杂度主导 (32类 vs 2类)',
    '· 类别不平衡是 CamVid 最大瓶颈',
    '· 二分类中正面类别 IoU 才是核心指标',
    '· 裂缝比细胞核更难分割 (前景占比 <5%)',
    '· 像素准确率在类别不平衡数据集上具有',
    '  误导性 (CamVid 0.89 掩盖小类 0.01)',
], sz=11)

B(s, Inches(7.0), Inches(1.3), Inches(5.8), Inches(5.5), [
    '▎可改进方向',
    '· 加载 ImageNet 预训练 → CamVid +0.20 mIoU',
    '· 类别加权损失 → 缓解低频类欠拟合',
    '· 过采样小类样本 → 改善长尾分布',
    '· PIDNet-M/L → 精度提升 (牺牲速度)',
    '· 多尺度测试 + CRF 后处理 → 边缘优化',
    '· MixUp/CutMix → 提升泛化能力',
    '',
    '▎代码与数据',
    '· 完整代码: 实践二/CamVid训练及测试/',
    '        DSB训练及测试/ Crack训练及测试/',
    '· 数据集: Kaggle CamVid / DSB 2018 / STU_CamCrack792',
    '· 训练平台: AutoDL RTX 5090 (24GB)',
    '· 模型权重: 各文件夹 checkpoints/best_model.pth',
    '',
    '',
], sz=11)
page_num(s, 17)

# ═══════════════ Save ═══════════════
out = os.path.join(BASE, '实践二_图像分割算法实验.pptx')
prs.save(out)
print(f"Saved: {out} ({len(prs.slides)} slides)")
