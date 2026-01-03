"""
ISIC 2019 皮肤镜图像数据准备脚本 (绝对路径修复版)
任务：准备黑色素瘤(MEL) vs 良性痣(NV)的二分类数据集
功能：自动定位脚本位置，确保数据读取和保存路径准确无误
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt


# ============================================================================
# 第一部分：配置参数 (这里的修改解决了你的问题)
# ============================================================================

class Config:
    """数据准备的配置参数"""

    # --- 核心修改：使用绝对路径 ---
    # 1. 获取当前这个脚本文件 (.py) 所在的电脑绝对路径
    # 例如: C:\Users\Screwyou\Desktop\MySkinProject
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    # 2. 拼接数据路径
    # 代码会自动去 BASE_DIR 下面找 ISIC_2019 文件夹
    DATASET_ROOT = os.path.join(BASE_DIR, "ISIC_2019")

    # 图片文件夹路径
    IMAGE_DIR = os.path.join(DATASET_ROOT, "ISIC_2019_Training_Input")

    # 标签文件路径 (确保文件名和这里一模一样)
    METADATA_FILE = os.path.join(DATASET_ROOT, "ISIC_2019_Training_GroundTruth.csv")

    # 3. 拼接输出路径
    # 代码会自动在 BASE_DIR 下面创建一个 processed_data 文件夹
    OUTPUT_DIR = os.path.join(BASE_DIR, "processed_data")

    # --- 下面的参数保持不变 ---
    # 数据划分比例 (7:1:2)
    TRAIN_RATIO = 0.7
    VAL_RATIO = 0.1
    TEST_RATIO = 0.2

    # 随机种子
    RANDOM_SEED = 42

    # 目标类别
    TARGET_CLASSES = {
        'MEL': 1,  # 恶性黑色素瘤
        'NV': 0  # 良性痣
    }


# ============================================================================
# 第二部分：数据加载与探索
# ============================================================================

def load_and_explore_metadata(metadata_path):
    print("=" * 80)
    print("第一步：加载元数据文件")
    print(f"正在读取: {metadata_path}")
    print("=" * 80)

    # 检查文件是否存在
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(
            f"❌ 致命错误: 找不到文件!\n期望路径: {metadata_path}\n请确认文件是否真的在那里，且文件名完全一致。")

    df = pd.read_csv(metadata_path)
    print(f"\n✓ 成功加载! 总样本数: {len(df)}")
    return df


# ============================================================================
# 第三部分：数据筛选
# ============================================================================

def filter_target_classes(df, target_classes):
    print("\n" + "=" * 80)
    print("第二步：筛选目标类别 (MEL vs NV)")
    print("=" * 80)

    mel_mask = df['MEL'] == 1
    nv_mask = df['NV'] == 1
    filtered_df = df[mel_mask | nv_mask].copy()

    filtered_df['binary_label'] = filtered_df['MEL'].astype(int)
    filtered_df['class_name'] = filtered_df['binary_label'].map({1: 'MEL', 0: 'NV'})

    print(f"✓ 筛选完成! 剩余样本数: {len(filtered_df)}")
    return filtered_df


# ============================================================================
# 第四部分：数据划分
# ============================================================================

def split_dataset(df, train_ratio=0.7, val_ratio=0.1, test_ratio=0.2, random_seed=42):
    print("\n" + "=" * 80)
    print("第三步：划分数据集")
    print("=" * 80)

    # 第一次划分：分离出训练集
    train_df, temp_df = train_test_split(
        df, test_size=(1 - train_ratio), stratify=df['binary_label'], random_state=random_seed
    )
    # 第二次划分：分离验证和测试
    val_size_relative = val_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df, test_size=(1 - val_size_relative), stratify=temp_df['binary_label'], random_state=random_seed
    )

    print(f"✓ 划分完成! Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    return train_df, val_df, test_df


# ============================================================================
# 第五部分：保存数据
# ============================================================================

def save_processed_data(train_df, val_df, test_df, output_dir):
    print("\n" + "=" * 80)
    print(f"第四步：保存数据到 {output_dir}")
    print("=" * 80)

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"✓ 已创建文件夹: {output_dir}")

    train_path = os.path.join(output_dir, 'train.csv')
    val_path = os.path.join(output_dir, 'val.csv')
    test_path = os.path.join(output_dir, 'test.csv')

    cols = ['image', 'binary_label', 'class_name']
    train_df[cols].to_csv(train_path, index=False)
    val_df[cols].to_csv(val_path, index=False)
    test_df[cols].to_csv(test_path, index=False)

    print(f"✓ 成功保存 train.csv, val.csv, test.csv")


# ============================================================================
# 第六部分：可视化分布
# ============================================================================

def visualize_data_distribution(train_df, val_df, test_df, output_dir):
    print("\n" + "=" * 80)
    print("第五步：生成可视化图表")
    print("=" * 80)

    datasets = ['Train', 'Val', 'Test']
    mel_counts = [(df['binary_label'] == 1).sum() for df in [train_df, val_df, test_df]]
    nv_counts = [(df['binary_label'] == 0).sum() for df in [train_df, val_df, test_df]]

    plt.figure(figsize=(10, 5))
    x = np.arange(len(datasets))
    plt.bar(x, mel_counts, width=0.5, label='MEL (恶性)', color='red', alpha=0.7)
    plt.bar(x, nv_counts, width=0.5, bottom=mel_counts, label='NV (良性)', color='green', alpha=0.7)

    plt.xticks(x, datasets)
    plt.legend()
    plt.title('Dataset Distribution')

    save_path = os.path.join(output_dir, 'data_distribution.png')
    plt.savefig(save_path)
    print(f"✓ 图表已保存: {save_path}")


# ============================================================================
# 主函数
# ============================================================================

def main():
    print("正在启动数据准备程序...")
    print(f"当前工作目录: {Config.BASE_DIR}")

    try:
        # 1. 加载
        df = load_and_explore_metadata(Config.METADATA_FILE)
        # 2. 筛选
        filtered_df = filter_target_classes(df, Config.TARGET_CLASSES)
        # 3. 划分
        train_df, val_df, test_df = split_dataset(filtered_df)
        # 4. 保存
        save_processed_data(train_df, val_df, test_df, Config.OUTPUT_DIR)
        # 5. 可视化
        visualize_data_distribution(train_df, val_df, test_df, Config.OUTPUT_DIR)

        print("\n" + "=" * 30)
        print("✅ 数据准备完成！(SUCCESS)")
        print("=" * 30)
        print(f"请检查文件夹: {Config.OUTPUT_DIR}")

    except Exception as e:
        print("\n❌ 程序运行出错:")
        print(e)


if __name__ == "__main__":
    main()
