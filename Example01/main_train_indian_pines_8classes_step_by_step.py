"""使用上部建模区训练 8 类 CNN，并在下部空间留出区验证。
依赖：python -m pip install numpy rasterio matplotlib torch
把本脚本放在包含四个 TIFF 的 data 文件夹旁边。
"""

from pathlib import Path  # 定位输入 TIFF 和输出结果。
import matplotlib.pyplot as plt  # 绘制验证结果。
from matplotlib.colors import BoundaryNorm, ListedColormap  # 为各标签编号固定颜色。
import numpy as np  # 处理影像数组和混淆矩阵。
import rasterio  # 读取 TIFF 并保存预测标签。
import torch  # 构造张量并训练网络。
from torch import nn  # 导入卷积层及其他网络组件。
from matplotlib import font_manager  # 查找简体中文字体。
from matplotlib.patches import Patch  # 绘制图例色块。

DATA_DIR = Path(__file__).resolve().parent / "data"  # 读取步骤 1 生成的四个 TIFF。
SIZE = 5  # 每个图块包含 5×5 个像元。
BATCH = 64  # 每批最多处理 64 个图块。
EPOCHS = 24  # 预设训练轮数，下部数据只在训练结束后用于评价。
NAMES = ("苜蓿", "玉米", "草地", "燕麦", "大豆", "小麦", "林地", "其他")  # 依次对应 1～8。
N_CLASSES = len(NAMES)  # 标签共 8 类，另有 0 表示未标注。
torch.manual_seed(42)  # 固定初始化和打乱训练样本的随机种子。
torch.set_num_threads(2)  # 在 CPU 上使用两个计算线程。


def cut_patches(image, labels):  # 以每个有参考标签的中心像元为一个样本。
    radius = SIZE // 2  # 奇数窗口在中心像元两侧各延伸两个像元。
    padded = np.pad(image, ((0, 0), (radius, radius), (radius, radius)), mode="edge")  # 只用本分区的边缘值补边。
    rows, cols = np.nonzero(labels)  # 跳过编号 0，保留所有已标注中心。
    patches = np.empty((len(rows), image.shape[0], SIZE, SIZE), dtype=np.float32)  # 一次分配图块数组。
    for index, (row, col) in enumerate(zip(rows, cols)):  # 按中心坐标依次切图块。
        patches[index] = padded[:, row:row + SIZE, col:col + SIZE]  # 读取中心对应的 5×5 全波段窗口。
    targets = torch.from_numpy(labels[rows, cols].astype(np.int64))  # 保持原始类别编号 1～8。
    return torch.from_numpy(patches), targets, rows, cols  # 返回图块、标签和回填位置。


# 第一步：分别读取建模影像和建模标签。
with rasterio.open(DATA_DIR / "train_image.tif") as src:  # 打开上部建模影像。
    train_image = src.read(out_dtype="float32")  # 读取全部波段，得到（波段、行、列）三维数组。
    train_grid = (src.shape, src.transform, src.crs)  # 记下影像的尺寸、网格位置与坐标系。
with rasterio.open(DATA_DIR / "train_labels.tif") as src:  # 打开上部建模标签。
    train_labels = src.read(1)  # 只读第 1 个波段，得到（行、列）二维标签。


    if src.count != 1 or (src.shape, src.transform, src.crs) != train_grid:  # 检查建模影像与标签是否对齐。
        raise ValueError("建模影像和单波段标签的网格不一致。")  # 提示检查对应的 TIFF。

# 第二步：以同样方式分别读取验证影像和验证标签。
with rasterio.open(DATA_DIR / "val_image.tif") as src:  # 打开下部验证影像。
    val_image = src.read(out_dtype="float32")  # 读取全部波段，得到（波段、行、列）三维数组。
    val_grid = (src.shape, src.transform, src.crs)  # 记下验证影像的网格信息。
with rasterio.open(DATA_DIR / "val_labels.tif") as src:  # 打开下部验证标签。
    val_labels = src.read(1)  # 只读第 1 个波段，得到（行、列）二维标签。
    val_profile = src.profile.copy()  # 复制 TIFF 属性，以便预测图写回同一网格。
    if src.count != 1 or (src.shape, src.transform, src.crs) != val_grid:  # 检查验证影像与标签是否对齐。
        raise ValueError("验证影像和单波段标签的网格不一致。")  # 提示检查对应的 TIFF。
# 以像元自己的平均光谱亮度为参照，减轻整体亮度差异。
train_image = train_image / np.maximum(train_image.mean(axis=0, keepdims=True), 1e-6)  # 上部：按像元计算波段比值。
val_image = val_image / np.maximum(val_image.mean(axis=0, keepdims=True), 1e-6)  # 下部：用同一公式独立计算每个像元。
mean = train_image.mean(axis=(1, 2), keepdims=True)  # 只从建模区计算各波段均值。
scale = np.maximum(train_image.std(axis=(1, 2), keepdims=True), 1e-6)  # 建模区标准差，设下限以避免除零。
x_train, y_train, _, _ = cut_patches((train_image - mean) / scale, train_labels)  # 提取训练区所有已标注图块。
x_val, y_val, rows, cols = cut_patches((val_image - mean) / scale, val_labels)  # 使用同一组参数标准化验证影像。

print("建模图块", tuple(x_train.shape), "验证图块", tuple(x_val.shape))  # 输出样本数、波段数及图块大小。

train_counts = torch.bincount(y_train, minlength=N_CLASSES + 1)[1:]  # 按编号 1～8 统计建模样本数。
seen = train_counts > 0  # 记录哪些类别有实际建模样本。
weights = train_counts.clamp_min(1).float().rsqrt()  # 用平方根倒数缓解训练样本不均衡。
weights = train_counts.clamp_min(1).float().rsqrt()  # 用平方根倒数缓解训练样本不均衡。
# 第三步：在一个 nn.Sequential 中定义完整 CNN。
model = nn.Sequential(  # 图块依次经过卷积、池化和全连接层。
    nn.Conv2d(x_train.shape[1], 8, kernel_size=3, padding=1),  # 输入所有 200 个波段，输出 8 张 5×5 特征图。
    nn.ReLU(),  # 将负值置零，引入非线性。
    nn.Conv2d(8, 16, kernel_size=3, padding=1),  # 输出 16 张 5×5 特征图。
    nn.ReLU(),  # 再次引入非线性。
    nn.AdaptiveAvgPool2d((4, 4)),  # 将每张特征图汇总为 4×4。
    nn.Flatten(),  # 将 16 张 4×4 特征图展开为 256 个特征。
    nn.Linear(16 * 4 * 4, N_CLASSES),  # 每个图块输出 8 个原始类别分数。
)  # 完成网络定义。
optimizer = torch.optim.Adam(model.parameters(), lr=0.003)  # 使用 Adam 更新网络参数。
loss_fn = nn.CrossEntropyLoss(weight=weights)  # 设置加权交叉熵。

# 第四步：训练 CNN。
model.train()  # 切换到训练模式。
for epoch in range(EPOCHS):  # 执行预设轮数。
    for index in torch.randperm(len(y_train)).split(BATCH):  # 每轮打乱并按批取样。
        optimizer.zero_grad()  # 清除上一批梯度。
        scores = model(x_train[index])  # 输入图块并获得 8 个类别分数。
        scores = scores.masked_fill(~seen, -torch.inf)  # 屏蔽没有训练样本的类别。
        loss = loss_fn(scores, y_train[index] - 1)  # 用 0～7 的临时索引计算损失。
        loss.backward()  # 计算模型参数梯度。
        optimizer.step()  # 更新卷积层和分类器参数。
    if (epoch + 1) % 4 == 0:  # 每四轮打印一次进度。
        print(f"第 {epoch + 1:02d} 轮，最后一批损失 {loss.item():.4f}")  # 输出当前的训练损失。

# 第五步：预测并评价下部验证区。
model.eval()  # 切换到验证模式。
with torch.no_grad():  # 降低预测阶段的开销。
    chunks = []  # 收集各批预测结果。
    for batch in x_val.split(BATCH):  # 对下部图块分批预测。
        scores = model(batch)  # 用同一个模型计算验证图块的类别分数。
        scores = scores.masked_fill(~seen, -torch.inf)  # 屏蔽没有训练样本的类别。
        chunks.append(scores.argmax(dim=1) + 1)  # 将模型索引恢复为标签编号 1～8。
predicted = torch.cat(chunks).numpy()  # 按原坐标顺序得到预测编号。
truth = y_val.numpy()  # 取得原始验证类别编号。
matrix = np.zeros((N_CLASSES, N_CLASSES), dtype=int)  # 定义行是真值、列是预测的混淆矩阵。
np.add.at(matrix, (truth - 1, predicted - 1), 1)  # 逐像元累计混淆矩阵。
accuracy = (predicted == truth).mean()  # 所有已标注验证像元均纳入总体准确率。
shared = seen.numpy()[truth - 1]  # 识别建模区有相同类别的验证像元。
shared_accuracy = (predicted[shared] == truth[shared]).mean() if shared.any() else np.nan  # 计算共有类别准确率。
print("混淆矩阵（行是真值、列是预测，编号为 1～8）\n", matrix)  # 输出全部类别的混淆矩阵。
for i, name in enumerate(NAMES):  # 分别说明各类的训练覆盖及召回率。
    count = matrix[i].sum()  # 当前类别有多少个验证像元。
    recall = f"{matrix[i, i] / count:.2%}" if count else "无验证样本"  # 只对有参考样本的类别计算召回率。
    note = "（无建模样本）" if not seen[i] else ""  # 提示模型未学习的类别。
    print(f"{i + 1} {name}｜建模 {train_counts[i]:4d}｜验证 {count:4d}｜召回率 {recall}{note}")  # 展示各类结果。
print(f"下部验证总体准确率：{accuracy:.2%}（{len(truth):,} 像元）")  # 包含未学习类别的所有验证样本。
if shared.any():  # 只有存在共有类别时才报告该子集的精度。
    print(f"共有类别准确率：{shared_accuracy:.2%}（{shared.sum():,} 像元）")  # 明确标出子集分母。
    common_ids = seen.numpy() & (matrix.sum(axis=1) > 0)  # 两区都有样本的类别才计入宏平均召回率。
    common_recalls = matrix.diagonal()[common_ids] / matrix.sum(axis=1)[common_ids]  # 计算每个共有类别的召回率。
    print(f"共有类别宏平均召回率：{common_recalls.mean():.2%}（{common_ids.sum()} 类）")  # 每个共有类别等权平均。

# 第六步：保存 TIFF 并绘制验证结果。
pred_map = np.zeros_like(val_labels, dtype=np.uint8)  # 预先用 0 填充未标注位置。
pred_map[rows, cols] = predicted  # 将预测编号写回验证中心坐标。
val_profile.update(dtype="uint8", count=1, nodata=0)  # 设置预测 TIFF 的数据类型和无数据编号。
with rasterio.open(DATA_DIR / "val_predictions_8classes_legend.tif", "w", **val_profile) as dst:  # 创建预测文件。
    dst.write(pred_map, 1)  # 写出空间对齐的预测标签。
colors = ListedColormap(["#e6ebe7", "#bc8ca5", "#e5a33b", "#8bc56e", "#ab7859", "#187b5e", "#e77b89", "#374b35", "#647082"])  # 沿用 8 类图的颜色。
norm = BoundaryNorm(np.arange(N_CLASSES + 2) - 0.5, colors.N)  # 将编号准确映射到颜色。
available_fonts = {font.name for font in font_manager.fontManager.ttflist}  # 获取系统字体名称。
font_candidates = ("Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei", "Noto Sans CJK JP")  # 常用中文字体。
chinese_font = next((font for font in font_candidates if font in available_fonts), None)  # 找到第一款可用字体。
if chinese_font:  # 找到中文字体时使用中文标题和类别名。
    plt.rcParams["font.family"] = chinese_font  # 设置 Matplotlib 字体。
    map_titles = ("下部验证区参考标签", f"下部验证区预测图（总体准确率 {accuracy:.2%}）")  # 两幅图的中文标题。
    legend_names = ("未标注", *NAMES)  # 图例按新编号 0～8 排列。
    legend_title = "类别编号与名称"  # 图例标题。
else:  # 没有中文字体时使用英文，避免出现乱码方框。
    map_titles = ("Bottom reference", f"Bottom prediction | OA {accuracy:.2%}")  # 两幅图的备用标题。
    legend_names = ("Unlabeled", "Alfalfa", "Corn", "Grass", "Oats", "Soybean", "Wheat", "Woods", "Other")  # 英文类名。
    legend_title = "Class ID and name"  # 英文图例标题。
fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.35), gridspec_kw={"width_ratios": (1, 1, 0.30)}, layout="constrained")  # 并排显示参考、预测和图例。
fig.patch.set_facecolor("#f6f8f4")  # 设置适合课件阅读的浅色背景。
for ax, labels, title in zip(axes[:2], (val_labels, pred_map), map_titles):  # 依次绘制参考值与预测值。
    ax.imshow(labels, cmap=colors, norm=norm, interpolation="nearest")  # 同一编号在两图中使用同一颜色。
    ax.axis("off")  # 隐藏行列坐标轴。
    ax.set_title(title, loc="left", pad=9)  # 在每幅图上方标明内容。
handles = []  # 保存每个标签的颜色块与名称。
for label_id, name in enumerate(legend_names):  # 遍历全部编号，包含 0 未标注。
    handles.append(Patch(facecolor=colors.colors[label_id], edgecolor="#829088" if label_id == 0 else "none", label=f"{label_id}  {name}"))  # 显示“编号＋名称”。
axes[2].axis("off")  # 第三栏仅用来放图例。
axes[2].legend(handles=handles, title=legend_title, loc="center left", frameon=False, fontsize=10, title_fontsize=10.5, labelspacing=0.48)  # 添加共享图例。
fig.savefig(DATA_DIR / "val_comparison_8classes_legend.png", dpi=1200, facecolor=fig.get_facecolor())  # 保存带类别名称的高清图。
plt.show()  # 在 PyCharm 中显示图形。
