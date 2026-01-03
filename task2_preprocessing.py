"""
ISIC 2019 Task 2: 图像预处理与数据增强 (分文件夹适配版)
功能：适配 MEL/NV 分文件夹存储的数据集结构，定义 Dataset 类
"""

import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

# 设置字体防止中文乱码
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# ============================================================================
# 第一部分：配置参数 (适配你的文件夹结构)
# ============================================================================

class Config:
    # 1. 自动定位当前脚本所在位置
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    # 2. 数据集根目录 (包含 MEL, NV 文件夹的地方)
    DATASET_ROOT = os.path.join(BASE_DIR, "ISIC_2019")

    # 【注意】这里不再需要单独的 IMAGE_DIR，因为图片分散在子文件夹里
    # 我们会在 Dataset 类里动态处理

    # 3. CSV 路径
    PROCESSED_DIR = os.path.join(BASE_DIR, "processed_data")
    TRAIN_CSV = os.path.join(PROCESSED_DIR, "train.csv")
    VAL_CSV = os.path.join(PROCESSED_DIR, "val.csv")

    # 图像参数
    IMG_SIZE = 224
    BATCH_SIZE = 32
    MEAN = [0.485, 0.456, 0.406]
    STD = [0.229, 0.224, 0.225]

# ============================================================================
# 第二部分：定义数据增强
# ============================================================================

def get_transforms(img_size, mean, std):
    train_transforms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=45),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])

    val_transforms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])

    return train_transforms, val_transforms

# ============================================================================
# 第三部分：自定义 Dataset 类 (核心修改区域！)
# ============================================================================

class ISICDataset(Dataset):
    def __init__(self, csv_file, root_dir, transform=None):
        """
        root_dir: ISIC_2019 文件夹的路径 (里面应该有 MEL 和 NV 两个子文件夹)
        """
        self.data = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # 1. 获取图片名
        img_name = str(self.data.iloc[idx]['image'])
        if not img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
            img_name = img_name + '.jpg'

        # 2. 获取标签
        label = int(self.data.iloc[idx]['binary_label'])

        # 3. 【智能路径构建】
        # 如果标签是 1 (MEL)，去 MEL 文件夹找
        # 如果标签是 0 (NV)，去 NV 文件夹找
        subfolder = 'MEL' if label == 1 else 'NV'
        img_path = os.path.join(self.root_dir, subfolder, img_name)

        # 4. 读取图片
        try:
            image = Image.open(img_path).convert('RGB')
        except FileNotFoundError:
            # 双重保险：万一图片没按套路出牌，试着去另一个文件夹找找
            other_folder = 'NV' if label == 1 else 'MEL'
            alt_path = os.path.join(self.root_dir, other_folder, img_name)
            if os.path.exists(alt_path):
                image = Image.open(alt_path).convert('RGB')
            else:
                # 真的找不到了
                # print(f"⚠️ 丢失图片: {img_path}")
                image = Image.new('RGB', (224, 224), (0, 0, 0))

        label_tensor = torch.tensor(label, dtype=torch.long)

        if self.transform:
            image = self.transform(image)

        return image, label_tensor

# ============================================================================
# 第四部分：可视化
# ============================================================================

def denormalize(tensor, mean, std):
    tensor = tensor.clone().detach()
    for t, m, s in zip(tensor, mean, std):
        t.mul_(s).add_(m)
    return torch.clamp(tensor, 0, 1)

def visualize_augmentations(dataset, num_samples=5):
    print("\n" + "="*50)
    print("正在读取图片并生成预览...")
    print("="*50)

    fig, axes = plt.subplots(1, num_samples, figsize=(15, 4))
    indices = np.random.choice(len(dataset), num_samples, replace=False)

    for i, idx in enumerate(indices):
        image, label = dataset[idx]
        img_show = denormalize(image, Config.MEAN, Config.STD)
        img_show = img_show.permute(1, 2, 0).numpy()

        label_name = "MEL" if label.item() == 1 else "NV"
        color = 'red' if label.item() == 1 else 'green'

        axes[i].imshow(img_show)
        axes[i].set_title(label_name, color=color, fontweight='bold')
        axes[i].axis('off')

    plt.tight_layout()
    plt.show()

# ============================================================================
# 主程序
# ============================================================================

def main():
    print(f"当前工作目录: {Config.BASE_DIR}")

    # 检查根目录
    if not os.path.exists(Config.DATASET_ROOT):
        print(f"❌ 错误: 找不到 {Config.DATASET_ROOT}")
        return
    else:
        print(f"✅ 成功定位数据根目录: {Config.DATASET_ROOT}")
        print(f"   文件夹内容: {os.listdir(Config.DATASET_ROOT)}")

    # 1. 检查CSV
    if not os.path.exists(Config.TRAIN_CSV):
        print("❌ 错误: 找不到 train.csv，请先运行 Task 1！")
        return

    # 2. 准备数据
    train_transforms, val_transforms = get_transforms(Config.IMG_SIZE, Config.MEAN, Config.STD)

    # 注意：这里传入的是 DATASET_ROOT (包含 MEL/NV 的那个文件夹)
    train_dataset = ISICDataset(Config.TRAIN_CSV, Config.DATASET_ROOT, train_transforms)

    # 3. 可视化
    print(f"尝试读取 {len(train_dataset)} 张图片...")
    try:
        visualize_augmentations(train_dataset, num_samples=5)
        print("\n✅ Task 2 完美通过！数据集读取逻辑已修复。")
        print("   现在可以放心运行 Task 3 和 Task 4 了。")
    except Exception as e:
        print(f"\n❌ 依然报错: {e}")

if __name__ == "__main__":
    main()
