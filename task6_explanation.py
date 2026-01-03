"""
ISIC 2019 Task 6: 可解释性分析 (SOTA版 - 适配 EfficientNet)
功能：解决模型结构差异，生成 EfficientNet 的热力图
"""

import torch
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib.pyplot as plt
import os
from PIL import Image

plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

from task2_preprocessing import ISICDataset, get_transforms, Config
from task3_model_construction import get_melanoma_model

# ============================================================================
# Grad-CAM 工具类
# ============================================================================

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        # 注册钩子
        target_layer.register_forward_hook(self.save_activation)
        if hasattr(target_layer, 'register_full_backward_hook'):
            target_layer.register_full_backward_hook(self.save_gradient)
        else:
            target_layer.register_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def __call__(self, x, class_idx=None):
        # 强制计算梯度
        x.requires_grad_(True)
        self.model.zero_grad()
        output = self.model(x)

        if class_idx is None:
            class_idx = torch.argmax(output, dim=1)

        target = output[0, class_idx]
        target.backward()

        if self.gradients is None:
            print("⚠️ 无法获取梯度")
            return np.zeros((x.shape[2], x.shape[3])), output

        pooled_gradients = torch.mean(self.gradients, dim=[0, 2, 3])
        activation = self.activations[0]
        for i in range(activation.shape[0]):
            activation[i, :, :] *= pooled_gradients[i]

        heatmap = torch.sum(activation, dim=0).cpu().detach().numpy()
        heatmap = np.maximum(heatmap, 0)

        if np.max(heatmap) != 0:
            heatmap /= np.max(heatmap)

        return heatmap, output

# ============================================================================
# 辅助绘图功能
# ============================================================================

def show_cam_on_image(img_tensor, heatmap, alpha=0.5):
    mean = np.array(Config.MEAN).reshape(1, 1, 3)
    std = np.array(Config.STD).reshape(1, 1, 3)
    img = img_tensor.permute(1, 2, 0).detach().cpu().numpy()
    img = img * std + mean
    img = np.clip(img, 0, 1)

    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap = np.float32(heatmap) / 255
    heatmap = heatmap[..., ::-1]

    cam = heatmap * alpha + img * (1 - alpha)
    cam = cam / np.max(cam) if np.max(cam) > 0 else cam

    return img, cam

def visualize_cases(cases, grad_cam, title, save_path):
    if not cases:
        print(f"提示: {title} 没有找到案例。")
        return
    plt.figure(figsize=(15, 4 * len(cases)))
    for i, (image, label, pred, prob) in enumerate(cases):
        heatmap, _ = grad_cam(image, class_idx=pred)
        orig_img, cam_img = show_cam_on_image(image[0], heatmap)

        plt.subplot(len(cases), 3, i*3 + 1)
        plt.imshow(orig_img)
        plt.title(f"True: {'MEL' if label else 'NV'}")
        plt.axis('off')

        plt.subplot(len(cases), 3, i*3 + 2)
        plt.imshow(heatmap, cmap='jet')
        plt.title(f"Pred: {'MEL' if pred else 'NV'} ({prob:.2%})")
        plt.axis('off')

        plt.subplot(len(cases), 3, i*3 + 3)
        plt.imshow(cam_img)
        plt.title("SOTA模型关注点")
        plt.axis('off')

    plt.tight_layout()
    plt.savefig(save_path)
    print(f"✓ {title} 分析图已保存: {save_path}")
    plt.close()

# ============================================================================
# 主逻辑 (适配 EfficientNet 结构)
# ============================================================================

def analyze_failures(model, dataloader, device, num_samples=3):
    # 【关键修改】EfficientNet 的最后一层特征层是 features[-1]
    # ResNet 是 layer4，这里必须改，否则报错
    target_layer = model.features[-1]

    grad_cam = GradCAM(model, target_layer)
    model.eval()
    fn_cases = []
    fp_cases = []

    print("正在筛选典型错误案例...")
    with torch.no_grad():
        for i, (image, label) in enumerate(dataloader):
            image = image.to(device)
            label_val = label.item()
            output = model(image)
            prob = F.softmax(output, dim=1)
            pred = torch.argmax(prob, dim=1).item()
            mel_prob = prob[0, 1].item()

            if label_val == 1 and pred == 0:
                if mel_prob < 0.5:
                    fn_cases.append((image.clone(), label_val, pred, mel_prob))
            elif label_val == 0 and pred == 1:
                if mel_prob > 0.5:
                    fp_cases.append((image.clone(), label_val, pred, mel_prob))

            if len(fn_cases) >= num_samples and len(fp_cases) >= num_samples:
                break
    return fn_cases, fp_cases, grad_cam

def main():
    print(f"当前数据根目录: {Config.DATASET_ROOT}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, test_transforms = get_transforms(Config.IMG_SIZE, Config.MEAN, Config.STD)
    test_csv = os.path.join(Config.PROCESSED_DIR, "test.csv")
    test_dataset = ISICDataset(test_csv, Config.DATASET_ROOT, test_transforms)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1, shuffle=True)

    # 加载 EfficientNet
    model = get_melanoma_model(device, num_classes=2, freeze_backbone=True)

    # 【关键修改】读取新生成的 SOTA 模型权重
    model_path = os.path.join(Config.PROCESSED_DIR, "efficientnet_model.pth")

    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"✓ 成功加载 SOTA 模型: {model_path}")
    else:
        print(f"❌ 错误: 找不到 {model_path}")
        print("请确保你已经运行了修改后的 Task 4 代码！")
        return

    try:
        fn_cases, fp_cases, grad_cam = analyze_failures(model, test_loader, device, num_samples=3)
        visualize_cases(fn_cases, grad_cam, "漏报分析(SOTA版)", os.path.join(Config.PROCESSED_DIR, "sota_analysis_FN.png"))
        visualize_cases(fp_cases, grad_cam, "误报分析(SOTA版)", os.path.join(Config.PROCESSED_DIR, "sota_analysis_FP.png"))
        print("\n✅ Task 6 (SOTA版) 完成！")

    except Exception as e:
        print(f"\n❌ 发生错误: {e}")

if __name__ == "__main__":
    main()
