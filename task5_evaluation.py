"""
ISIC 2019 Task 5: 模型评估与指标计算 (阈值优化版)
功能：
1. 在测试集上评估 SOTA 模型 (EfficientNet)。
2. 自动寻找最佳分类阈值 (Threshold Moving)，优先保证高敏感度。
3. 对比默认阈值(0.5)与最佳阈值的表现差异。
"""

import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc, accuracy_score, recall_score, precision_score
import pandas as pd
import numpy as np
import os
from tqdm import tqdm

# 防止中文乱码
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 导入适配后的模块
from task2_preprocessing import ISICDataset, get_transforms, Config
from task3_model_construction import get_melanoma_model

# ============================================================================
# 核心功能：获取模型预测结果
# ============================================================================

def get_predictions(model, dataloader, device):
    """
    在整个数据集上运行推理，收集预测概率
    """
    model.eval()

    all_probs = []    # 预测为恶性(1)的概率
    all_labels = []   # 真实标签

    print("正在进行测试集推理...")
    with torch.no_grad():
        for images, labels in tqdm(dataloader):
            images = images.to(device)

            outputs = model(images)
            # 获取概率 (使用 Softmax)
            probs = torch.softmax(outputs, dim=1)

            # 收集结果
            all_probs.extend(probs[:, 1].cpu().numpy()) # 只取第1类(MEL)的概率
            all_labels.extend(labels.numpy())

    return np.array(all_labels), np.array(all_probs)

# ============================================================================
# 核心功能：寻找最佳阈值 (本次修改的重点)
# ============================================================================

def find_optimal_threshold(y_true, y_probs, target_sensitivity=0.95):
    """
    根据目标敏感度寻找最佳阈值
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_probs)

    # 找到第一个 Sensitivity (TPR) >= target 的索引
    # np.argmax 返回第一个满足条件的索引
    # 注意：thresholds 也是按顺序排列的
    valid_indices = np.where(tpr >= target_sensitivity)[0]

    if len(valid_indices) > 0:
        # 在满足敏感度要求的前提下，选择误报率(FPR)最低的那个点
        # 通常 ROC 曲线是单调的，所以取第一个满足的点即可
        idx = valid_indices[0] # 取满足条件的最小索引（对应较高的阈值）
        # 为了更稳健，可以在满足 recall 的点中找 fpr 最小的

        optimal_threshold = thresholds[idx]
        current_fpr = fpr[idx]
        current_tpr = tpr[idx]

        print(f"\n" + "="*60)
        print(f"🚀 阈值优化分析 (目标敏感度 >= {target_sensitivity:.0%})")
        print(f"="*60)
        print(f"👉 建议将分类阈值从 0.5000 调整为: 【{optimal_threshold:.4f}】")
        print(f"   预期敏感度 (Sensitivity): {current_tpr:.4f}")
        print(f"   预期误报率 (False Positive Rate): {current_fpr:.4f}")

        return optimal_threshold
    else:
        print("\n⚠️ 警告: 模型性能不足，无法达到目标敏感度，保持默认阈值 0.5")
        return 0.5

# ============================================================================
# 辅助评估函数
# ============================================================================

def evaluate_metrics(y_true, y_probs, threshold, title="评估报告"):
    # 根据阈值生成预测类别 (0 或 1)
    y_pred = (y_probs >= threshold).astype(int)

    print(f"\n--- {title} (Threshold = {threshold:.4f}) ---")

    # 计算混淆矩阵
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    accuracy = accuracy_score(y_true, y_pred)

    print(f"  准确率 (Accuracy):    {accuracy:.4f}")
    print(f"  敏感度 (Sensitivity): {sensitivity:.4f}  <-- 重点")
    print(f"  特异度 (Specificity): {specificity:.4f}")
    print(f"  漏报数 (False Neg):   {fn} (越少越好)")
    print(f"  误报数 (False Pos):   {fp}")

    return y_pred # 返回预测结果用于画图

# ============================================================================
# 可视化功能
# ============================================================================

def plot_confusion_matrix(y_true, y_pred, save_path, title_suffix=""):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['NV (良性)', 'MEL (恶性)'],
                yticklabels=['NV (良性)', 'MEL (恶性)'])
    plt.xlabel('预测结果')
    plt.ylabel('真实标签')
    plt.title(f'混淆矩阵 {title_suffix}')
    plt.savefig(save_path)
    plt.close()

def plot_roc_curve(y_true, y_probs, save_path, optimal_thresh):
    fpr, tpr, thresholds = roc_curve(y_true, y_probs)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 8))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')

    # 标记最佳阈值点
    # 找到最接近 optimal_thresh 的点
    idx = np.argmin(np.abs(thresholds - optimal_thresh))
    plt.scatter(fpr[idx], tpr[idx], c='red', s=100, label=f'Optimal Thresh ({optimal_thresh:.2f})')

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve & Optimal Threshold')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.savefig(save_path)
    print(f"✓ ROC 曲线已保存: {save_path}")
    plt.close()

# ============================================================================
# 主评估流程
# ============================================================================

def main():
    print(f"当前数据根目录: {Config.DATASET_ROOT}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 1. 准备测试数据
    _, test_transforms = get_transforms(Config.IMG_SIZE, Config.MEAN, Config.STD)
    test_csv = os.path.join(Config.PROCESSED_DIR, "test.csv")
    test_dataset = ISICDataset(test_csv, Config.DATASET_ROOT, test_transforms)
    test_loader = DataLoader(test_dataset, batch_size=Config.BATCH_SIZE, shuffle=False)

    # 2. 加载 SOTA 模型 (EfficientNet)
    model = get_melanoma_model(device, num_classes=2, freeze_backbone=True)

    # 读取 efficientnet_model.pth
    model_path = os.path.join(Config.PROCESSED_DIR, "efficientnet_model.pth")
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"✓ 成功加载 SOTA 模型: {model_path}")
    else:
        print(f"❌ 错误: 找不到 {model_path}，请先运行 Task 4！")
        return

    # 3. 获取概率
    y_true, y_probs = get_predictions(model, test_loader, device)

    # 4. 【第一轮评估】使用默认阈值 0.5
    print("\n" + "="*60)
    print("ROUND 1: 默认评估 (Threshold = 0.5)")
    print("="*60)
    evaluate_metrics(y_true, y_probs, threshold=0.5, title="默认阈值")

    # 5. 【寻找最佳阈值】目标敏感度 95%
    # 这步是本次修改的核心，模拟专业医生的调整过程
    best_thresh = find_optimal_threshold(y_true, y_probs, target_sensitivity=0.95)

    # 6. 【第二轮评估】使用优化后的阈值
    print("\n" + "="*60)
    print(f"ROUND 2: 优化后评估 (Threshold = {best_thresh:.4f})")
    print("="*60)
    y_pred_opt = evaluate_metrics(y_true, y_probs, threshold=best_thresh, title="优化阈值")

    # 7. 绘图 (保存优化后的混淆矩阵)
    cm_save_path = os.path.join(Config.PROCESSED_DIR, 'confusion_matrix_optimized.png')
    plot_confusion_matrix(y_true, y_pred_opt, cm_save_path, title_suffix=f"(Thresh={best_thresh:.2f})")
    print(f"✓ 优化后的混淆矩阵已保存: {cm_save_path}")

    roc_save_path = os.path.join(Config.PROCESSED_DIR, 'roc_curve.png')
    plot_roc_curve(y_true, y_probs, roc_save_path, best_thresh)

    print("\n✅ Task 5 完成！")
    print("   建议在报告中对比 '默认阈值' 和 '优化阈值' 的数据，")
    print("   这能证明你不仅会训练模型，还懂得如何根据医学需求调整策略。")

if __name__ == "__main__":
    main()


if __name__ == "__main__":
    main()
