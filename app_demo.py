"""
ISIC 2019 Web 可视化演示系统 (最终全功能版)
集成特性：
1. 智能中心裁剪 (防变形)
2. TTA 测试时增强 (提精度)
3. 数字剃毛 (抗干扰) [新增]
4. 详细概率与风险提示
"""

import torch
import torch.nn.functional as F
import numpy as np
import cv2
import gradio as gr
from PIL import Image
from torchvision import transforms
import torchvision.transforms.functional as TF
import os

from task2_preprocessing import Config
from task3_model_construction import get_melanoma_model

# ============================================================================
# 1. 初始化
# ============================================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"当前运行设备: {device}")

model = get_melanoma_model(device, num_classes=2, freeze_backbone=True)
model_path = os.path.join(Config.PROCESSED_DIR, "efficientnet_model.pth") # 确保文件名对

if os.path.exists(model_path):
    model.load_state_dict(torch.load(model_path, map_location=device))
    print(f"✅ 模型加载成功")
else:
    print(f"❌ 错误: 找不到模型 {model_path}")
    exit()

model.eval()

# ============================================================================
# 2. 核心算法：数字剃毛 (DullRazor)
# ============================================================================
def digital_hair_removal(img_pil):
    """
    接收 PIL 图片 -> 返回去毛发后的 PIL 图片
    """
    # 转 Numpy (RGB)
    img_np = np.array(img_pil)

    # 转灰度
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

    # 黑帽运算提取毛发
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)

    # 二值化
    _, mask = cv2.threshold(blackhat, 10, 255, cv2.THRESH_BINARY)

    # 修复
    img_clean = cv2.inpaint(img_np, mask, 1, cv2.INPAINT_TELEA)

    return Image.fromarray(img_clean)

# ============================================================================
# 3. Grad-CAM
# ============================================================================
class SimpleGradCAM:
    def __init__(self, model):
        self.model = model
        self.gradients = None
        self.activations = None
        target_layer = model.features[-1]
        target_layer.register_forward_hook(self.save_activation)
        if hasattr(target_layer, 'register_full_backward_hook'):
            target_layer.register_full_backward_hook(self.save_gradient)
        else:
            target_layer.register_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def __call__(self, x_tensor):
        x_tensor.requires_grad_(True)
        self.model.zero_grad()
        output = self.model(x_tensor)
        class_idx = torch.argmax(output, dim=1)
        score = output[0, class_idx]
        score.backward()
        pooled_gradients = torch.mean(self.gradients, dim=[0, 2, 3])
        activation = self.activations[0]
        for i in range(activation.shape[0]):
            activation[i, :, :] *= pooled_gradients[i]
        heatmap = torch.sum(activation, dim=0).cpu().detach().numpy()
        heatmap = np.maximum(heatmap, 0)
        if np.max(heatmap) != 0:
            heatmap /= np.max(heatmap)
        return heatmap, output

grad_cam = SimpleGradCAM(model)

# ============================================================================
# 4. 预测逻辑 (集成所有功能)
# ============================================================================
input_size = Config.IMG_SIZE

base_inference_transforms = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(input_size),
])

final_tensor_transforms = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=Config.MEAN, std=Config.STD)
])

tta_transforms = [
    lambda x: x,
    lambda x: TF.hflip(x),
    lambda x: TF.vflip(x),
    lambda x: TF.rotate(x, 90),
    lambda x: TF.rotate(x, 270),
]

def predict_fn(image, enable_hair_removal):
    if image is None: return "无图片", None, None

    # --- 步骤 1: 数字剃毛 (如果开启) ---
    processed_image = image
    msg_prefix = ""

    if enable_hair_removal:
        try:
            processed_image = digital_hair_removal(image)
            msg_prefix = "✅ 已执行数字剃毛预处理\n"
        except Exception as e:
            print(f"去毛发失败: {e}")

    # --- 步骤 2: 基础缩放裁剪 ---
    try:
        pil_image_ready = base_inference_transforms(processed_image)
    except Exception as e:
        return f"图片处理出错: {e}", None, None

    # --- 步骤 3: TTA 预测 ---
    probs_list = []
    for tta_t in tta_transforms:
        aug_img = tta_t(pil_image_ready)
        img_tensor = final_tensor_transforms(aug_img).unsqueeze(0).to(device)
        with torch.no_grad():
            output = model(img_tensor)
            probs_list.append(F.softmax(output, dim=1).cpu().numpy())

    avg_probs = np.mean(probs_list, axis=0)
    mel_prob = avg_probs[0, 1]
    nv_prob = avg_probs[0, 0]

    # --- 步骤 4: Grad-CAM (用处理过的图) ---
    cam_input = final_tensor_transforms(pil_image_ready).unsqueeze(0).to(device)
    heatmap, _ = grad_cam(cam_input)

    # --- 步骤 5: 结果文本 ---
    prob_info = (f"\n------------------\n"
                 f"📊 详细数据:\n"
                 f"🔴 恶性(MEL)概率: {mel_prob:.2%} \n"
                 f"🟢 良性(NV) 概率: {nv_prob:.2%}")

    # 使用 Task 5 优化后的阈值 (例如 0.35)
    # 这里我们暂且用 0.5，你可以手动改
    THRESHOLD = 0.1419

    if mel_prob > THRESHOLD:
        head_text = f"🚨 【诊断结果】: 黑色素瘤 (MEL)"
    else:
        head_text = f"✅ 【诊断结果】: 良性痣 (NV)"
        if mel_prob > 0.2:
             head_text += "\n⚠️ 警告: 存在一定恶性风险，建议复核！"

    result_text = msg_prefix + head_text + prob_info

    # --- 步骤 6: 绘图 ---
    img_np = np.array(pil_image_ready).astype(np.float32) / 255.0

    heatmap = cv2.resize(heatmap, (input_size, input_size))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap = np.float32(heatmap) / 255
    heatmap = heatmap[..., ::-1]

    cam = heatmap * 0.4 + img_np * 0.6
    cam = cam / np.max(cam)
    cam = np.uint8(255 * cam)

    # 返回三个结果：文本、热力图、(可选)处理后的中间图
    return result_text, cam, processed_image

# ============================================================================
# 5. Gradio 界面
# ============================================================================
with gr.Blocks(title="皮肤癌AI诊断系统") as demo:
    gr.Markdown("## 🏥 皮肤镜图像 AI 诊断系统 (旗舰版)")
    gr.Markdown("集成 **EfficientNet** + **TTA增强** + **数字剃毛**")

    with gr.Row():
        with gr.Column():
            img_in = gr.Image(type="pil", label="1. 上传图片")
            # 新增：去毛发开关
            check_hair = gr.Checkbox(label="开启数字剃毛 (Digital Hair Removal)",
                                     value=False,
                                     info="如果图片包含较多毛发遮挡，请勾选此项以减少干扰。")
            btn = gr.Button("开始全流程分析", variant="primary")

        with gr.Column():
            text_out = gr.Textbox(label="3. 诊断报告", lines=6)
            with gr.Tab("AI 关注区域"):
                img_cam = gr.Image(label="热力图")
            with gr.Tab("预处理效果"):
                img_process = gr.Image(label="进入模型的实际图片")

    btn.click(predict_fn, inputs=[img_in, check_hair], outputs=[text_out, img_cam, img_process])

demo.launch()
