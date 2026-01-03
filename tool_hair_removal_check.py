"""
工具脚本：数字剃毛 (Digital Hair Removal) 效果验证
功能：实现 DullRazor 算法，生成 Before/After 对比图用于报告
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import random
from PIL import Image

# 导入配置以获取路径
from task2_preprocessing import Config


# ============================================================================
# 核心算法：数字剃毛 (DullRazor)
# ============================================================================

def remove_hair(image_np):
    """
    输入: numpy array (RGB), 值范围 0-255
    输出: 去除毛发后的 numpy array
    """
    # 1. 转为灰度图
    gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)

    # 2. 黑帽运算 (BlackHat)
    # 这一步能提取出比周围背景暗的细小结构（即毛发）
    # kernel size (17,17) 可以根据毛发粗细调整，通常 9-17 之间
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)

    # 3. 二值化制作掩膜 (Mask)
    # 提取出明显的黑色部分
    _, mask = cv2.threshold(blackhat, 10, 255, cv2.THRESH_BINARY)

    # 4. 修复 (Inpainting)
    # 使用 Telea 算法，根据 mask 把毛发区域的像素用周围像素填补
    result = cv2.inpaint(image_np, mask, 1, cv2.INPAINT_TELEA)

    return result, mask


# ============================================================================
# 主流程：随机抽取图片并处理
# ============================================================================

def main():
    print(f"正在从 {Config.DATASET_ROOT} 读取图片...")

    # 搜集所有图片路径
    all_images = []
    for root, dirs, files in os.walk(Config.DATASET_ROOT):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                all_images.append(os.path.join(root, file))

    if not all_images:
        print("❌ 找不到图片，请检查路径配置！")
        return

    # 随机抽取 3 张图片进行测试
    # (你可以多运行几次，直到抽到毛发比较明显的图)
    sample_images = random.sample(all_images, 3)

    plt.figure(figsize=(12, 8))

    for i, img_path in enumerate(sample_images):
        # 读取图片 (PIL -> Numpy)
        pil_img = Image.open(img_path).resize((224, 224))
        img_np = np.array(pil_img)

        # 执行去毛发
        img_clean, mask = remove_hair(img_np)

        # --- 绘图 ---
        # 原始图
        plt.subplot(3, 3, i * 3 + 1)
        plt.imshow(img_np)
        plt.title(f"原始图片 (Original)\n{os.path.basename(img_path)}", fontsize=10)
        plt.axis('off')

        # 毛发掩膜 (中间过程)
        plt.subplot(3, 3, i * 3 + 2)
        plt.imshow(mask, cmap='gray')
        plt.title("提取的毛发 (Mask)", fontsize=10)
        plt.axis('off')

        # 处理后
        plt.subplot(3, 3, i * 3 + 3)
        plt.imshow(img_clean)
        plt.title("数字剃毛后 (Hair Removed)", fontsize=10, color='blue', fontweight='bold')
        plt.axis('off')

    plt.tight_layout()
    save_path = os.path.join(Config.PROCESSED_DIR, "hair_removal_comparison.png")
    plt.savefig(save_path)
    print(f"\n✅ 对比图已保存: {save_path}")
    print("   请打开这张图，如果抽到的图片毛发不明显，请重新运行此脚本！")
    plt.show()


if __name__ == "__main__":
    main()
