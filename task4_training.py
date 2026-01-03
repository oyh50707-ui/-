"""
ISIC 2019 Task 4: SOTA 模型训练循环 (通用适配版)
功能：智能识别可训练参数，适配 EfficientNet/ResNet 等各种模型
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from tqdm import tqdm

# 导入
from task2_preprocessing import ISICDataset, get_transforms, Config
from task3_model_construction import get_melanoma_model

# ... (辅助函数 calculate_class_weights 保持不变，为了节省篇幅省略，完整代码会自动包含) ...
def calculate_class_weights(csv_file, device):
    df = pd.read_csv(csv_file)
    counts = df['binary_label'].value_counts().sort_index()
    total = counts.sum()
    weight_0 = total / (2 * counts[0])
    weight_1 = total / (2 * counts[1])
    return torch.tensor([weight_0, weight_1], dtype=torch.float32).to(device)

def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    pbar = tqdm(dataloader, desc="Training", leave=False)

    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        pbar.set_postfix({'loss': loss.item()})

    return running_loss / total, correct / total

def validate_one_epoch(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Validation", leave=False):
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return running_loss / total, correct / total

def main():
    print(f"🚀 启动 SOTA 训练流程")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. 数据
    train_transforms, val_transforms = get_transforms(Config.IMG_SIZE, Config.MEAN, Config.STD)
    train_dataset = ISICDataset(Config.TRAIN_CSV, Config.DATASET_ROOT, train_transforms)
    val_dataset = ISICDataset(Config.VAL_CSV, Config.DATASET_ROOT, val_transforms)
    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=0)

    # 2. 模型 (EfficientNet)
    model = get_melanoma_model(device, num_classes=2, freeze_backbone=True)

    # 3. 损失函数
    class_weights = calculate_class_weights(Config.TRAIN_CSV, device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # 4. 优化器 【关键修改】
    # 不再指定 model.fc.parameters()，而是让它自己找所有 requires_grad=True 的参数
    # 这样无论是 ResNet 还是 EfficientNet 都能通用
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)

    # 5. 训练
    num_epochs = 10
    best_val_acc = 0.0
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}

    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate_one_epoch(model, val_loader, criterion, device)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)

        print(f"  Train Loss: {train_loss:.4f} | Acc: {train_acc:.4f}")
        print(f"  Val   Loss: {val_loss:.4f} | Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            # 既然换了 SOTA 模型，我们给它个新名字
            save_path = os.path.join(Config.PROCESSED_DIR, "efficientnet_model.pth")
            torch.save(model.state_dict(), save_path)
            print(f"  🔥 SOTA 模型已保存: {save_path}")

    # 绘图代码保持不变...
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1); plt.plot(history['train_loss'], label='Train'); plt.plot(history['val_loss'], label='Val'); plt.legend(); plt.title('Loss')
    plt.subplot(1, 2, 2); plt.plot(history['train_acc'], label='Train'); plt.plot(history['val_acc'], label='Val'); plt.legend(); plt.title('Accuracy')
    plt.savefig(os.path.join(Config.PROCESSED_DIR, 'training_history_sota.png'))
    plt.show()

if __name__ == "__main__":
    main()
