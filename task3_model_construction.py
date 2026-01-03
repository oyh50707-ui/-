"""
ISIC 2019 Task 3: 构建 SOTA 迁移学习模型
模型架构: EfficientNet-B0 (比 ResNet50 更强、更高效)
修改: 适配 EfficientNet 的 classifier 层结构
"""

import torch
import torch.nn as nn
from torchvision import models

# ============================================================================
# 模型定义函数 (EfficientNet版)
# ============================================================================

def get_melanoma_model(device, num_classes=2, freeze_backbone=True):
    """
    构建基于 EfficientNet-B0 的迁移学习模型
    """
    print(f"\n正在加载 SOTA 模型: EfficientNet-B0 ...")

    # 1. 加载预训练模型 (SOTA)
    try:
        # 新版 torchvision 写法
        weights = models.EfficientNet_B0_Weights.DEFAULT
        model = models.efficientnet_b0(weights=weights)
    except:
        # 旧版兼容写法
        print("提示: 使用旧版加载方式")
        model = models.efficientnet_b0(pretrained=True)

    # 2. 冻结特征提取层 (Backbone)
    # EfficientNet 的特征层叫 'features'
    if freeze_backbone:
        for param in model.features.parameters():
            param.requires_grad = False
        print("✓ 已冻结 Backbone 参数 (不参与训练)")

    # 3. 修改分类头 (Classifier Head)
    # EfficientNet-B0 的 classifier 部分通常是一个结构：Dropout -> Linear
    # 我们需要获取输入特征数 (1280)
    in_features = model.classifier[1].in_features

    # 替换整个 classifier 模块
    # 包含一个 Dropout (防止过拟合) 和 一个 Linear (分类)
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2, inplace=True),
        nn.Linear(in_features, num_classes)
    )

    print(f"✓ 已替换分类头: EfficientNet Head (In: {in_features} -> Out: {num_classes})")

    # 4. 移动到设备
    model = model.to(device)

    return model

# ============================================================================
# 辅助函数：统计模型参数
# ============================================================================

def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\n[SOTA 模型参数统计]")
    print(f"  总参数量:     {total_params:,} (EfficientNet比ResNet轻量)")
    print(f"  可训练参数:   {trainable_params:,}")

    return total_params, trainable_params

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_melanoma_model(device, num_classes=2)
    count_parameters(model)

    # 测试前向传播
    dummy_input = torch.randn(4, 3, 224, 224).to(device)
    output = model(dummy_input)
    print(f"测试输出形状: {output.shape} (预期 [4, 2])")
