"""
人脸卡通化/风格迁移 — 推理引擎
支持多种风格：动漫风、水彩风、油画风、素描风
基于 OpenCV 图像处理算法实现
"""

import cv2
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Tuple, Optional


# ── 风格处理器注册 ──────────────────────────────────────────────
STYLE_HANDLERS = {}


def register_style(name: str):
    """装饰器：注册风格处理函数"""
    def decorator(func):
        STYLE_HANDLERS[name] = func
        return func
    return decorator


# ── 工具函数 ────────────────────────────────────────────────────

def resize_to_fit(img: np.ndarray, max_size: int = 1024) -> np.ndarray:
    """将图片等比缩放到 max_size 以内，加速处理"""
    h, w = img.shape[:2]
    if max(h, w) <= max_size:
        return img
    scale = max_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def pad_to_divisible(img: np.ndarray, divisor: int = 16) -> Tuple[np.ndarray, Tuple[int, int]]:
    """补齐到 divisor 的倍数，返回补齐后的图和原始尺寸"""
    h, w = img.shape[:2]
    pad_h = (divisor - h % divisor) % divisor
    pad_w = (divisor - w % divisor) % divisor
    if pad_h == 0 and pad_w == 0:
        return img, (h, w)
    return cv2.copyMakeBorder(img, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT), (h, w)


def unpad(img: np.ndarray, orig_size: Tuple[int, int]) -> np.ndarray:
    """去除补齐的边"""
    h, w = orig_size
    return img[:h, :w]


# ── 风格 1: 动漫风 ───────────────────────────────────────────────

@register_style("anime")
def anime_style(img: np.ndarray) -> np.ndarray:
    """
    动漫风格：双边滤波 + 自适应阈值边缘 + 颜色量化
    模拟动漫的扁平色块和清晰轮廓
    """
    # 1. 双边滤波去噪保边
    img = cv2.bilateralFilter(img, d=9, sigmaColor=75, sigmaSpace=75)

    # 2. 颜色量化（减少颜色数，模拟动漫色块）
    data = img.reshape((-1, 3)).astype(np.float32)
    k = 12
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(data, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    centers = centers.astype(np.uint8)
    quantized = centers[labels.flatten()].reshape(img.shape)

    # 3. 提取边缘
    gray = cv2.cvtColor(quantized, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 5)
    edges = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, blockSize=9, C=5
    )

    # 4. 边缘叠加
    edges_colored = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    result = cv2.bitwise_and(quantized, edges_colored)

    # 5. 轻微锐化
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    result = cv2.filter2D(result, -1, kernel)

    return result


# ── 风格 2: 水彩风 ───────────────────────────────────────────────

@register_style("watercolor")
def watercolor_style(img: np.ndarray) -> np.ndarray:
    """
    水彩风格：使用 OpenCV stylization 滤镜 + 颜色调整
    """
    # 1. Stylization 滤镜（模拟水彩质感）
    result = cv2.stylization(img, sigma_s=60, sigma_r=0.6)

    # 2. 轻微提亮
    result = cv2.convertScaleAbs(result, alpha=1.1, beta=5)

    # 3. 增加饱和度
    hsv = cv2.cvtColor(result, cv2.COLOR_BGR2HSV)
    hsv[:, :, 1] = cv2.add(hsv[:, :, 1], 15)
    result = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    return result


# ── 风格 3: 油画风 ───────────────────────────────────────────────

@register_style("oil_painting")
def oil_painting_style(img: np.ndarray) -> np.ndarray:
    """
    油画风格：双边滤波 + 细节增强 + 色彩增强
    """
    # 1. 细节增强
    detail = cv2.detailEnhance(img, sigma_s=10, sigma_r=0.15)

    # 2. 双边滤波增加油画笔触感
    result = cv2.bilateralFilter(detail, d=7, sigmaColor=50, sigmaSpace=50)

    # 3. 增强对比度与饱和度
    lab = cv2.cvtColor(result, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l = clahe.apply(l)
    lab = cv2.merge([l, a, b])
    result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    # 4. 饱和度增强
    hsv = cv2.cvtColor(result, cv2.COLOR_BGR2HSV)
    hsv[:, :, 1] = cv2.add(hsv[:, :, 1], 25)
    result = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    return result


# ── 风格 4: 素描风 ───────────────────────────────────────────────

@register_style("sketch")
def sketch_style(img: np.ndarray) -> np.ndarray:
    """
    素描风格：OpenCV pencilSketch 滤镜
    """
    _, result = cv2.pencilSketch(
        img, sigma_s=60, sigma_r=0.07, shade_factor=0.05
    )
    # 素描输出是单通道，转为 3 通道
    if len(result.shape) == 2:
        result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
    return result


# ── 风格 5: 彩铅风 ───────────────────────────────────────────────

@register_style("color_pencil")
def color_pencil_style(img: np.ndarray) -> np.ndarray:
    """
    彩铅风格：pencilSketch 彩色输出 + 细节增强
    """
    result, _ = cv2.pencilSketch(
        img, sigma_s=60, sigma_r=0.07, shade_factor=0.05
    )
    # pencilSketch 彩色输出是单通道，转为 3 通道
    if len(result.shape) == 2:
        result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
    return result


# ── 风格 6: 哥特/暗黑风 ────────────────────────────────────────────

@register_style("gothic")
def gothic_style(img: np.ndarray) -> np.ndarray:
    """
    哥特暗黑风格：降低亮度 + 增强对比度 + 冷色调
    """
    # 1. 降低亮度，增强对比度
    result = cv2.convertScaleAbs(img, alpha=1.3, beta=-30)

    # 2. 冷色调偏移
    result = result.astype(np.int16)
    result[:, :, 0] = np.clip(result[:, :, 0] - 20, 0, 255)  # 减蓝
    result[:, :, 2] = np.clip(result[:, :, 2] + 10, 0, 255)  # 加红
    result = result.astype(np.uint8)

    # 3. 边缘强化
    gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    result = cv2.addWeighted(result, 0.85, edges, 0.15, 0)

    return result


# ── 推理主函数 ───────────────────────────────────────────────────

def style_transfer(
    image: np.ndarray,
    style: str = "anime",
    max_size: int = 1024,
) -> np.ndarray:
    """
    对输入图片执行风格转换

    Args:
        image: 输入图片 (H, W, 3) BGR numpy array
        style: 风格名称，可选: anime, watercolor, oil_painting, sketch, color_pencil, gothic
        max_size: 处理时的最大尺寸

    Returns:
        风格化后的图片 (H, W, 3) BGR numpy array
    """
    if style not in STYLE_HANDLERS:
        available = ", ".join(STYLE_HANDLERS.keys())
        raise ValueError(f"未知风格 '{style}'，可用风格: {available}")

    # 保留原始尺寸
    orig_h, orig_w = image.shape[:2]

    # 缩放以加速处理
    img = resize_to_fit(image, max_size)

    # 执行风格转换
    handler = STYLE_HANDLERS[style]
    result = handler(img)

    # 恢复原始尺寸
    if result.shape[:2] != (orig_h, orig_w):
        result = cv2.resize(result, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

    return result


def create_comparison(
    original: np.ndarray,
    styled: np.ndarray,
    style_name: str,
) -> np.ndarray:
    """
    创建原图与风格化图的对比图

    Args:
        original: 原图 (BGR)
        styled: 风格化图 (BGR)
        style_name: 风格名称

    Returns:
        对比图 (BGR)
    """
    # 确保都是 3 通道
    if len(original.shape) == 2:
        original = cv2.cvtColor(original, cv2.COLOR_GRAY2BGR)
    if len(styled.shape) == 2:
        styled = cv2.cvtColor(styled, cv2.COLOR_GRAY2BGR)

    h1, w1 = original.shape[:2]
    h2, w2 = styled.shape[:2]

    # 统一高度
    target_h = max(h1, h2)
    if h1 != target_h:
        new_w = int(w1 * target_h / h1)
        original = cv2.resize(original, (new_w, target_h))
    if h2 != target_h:
        new_w = int(w2 * target_h / h2)
        styled = cv2.resize(styled, (new_w, target_h))

    # 添加标签
    def add_label(img: np.ndarray, text: str) -> np.ndarray:
        h, w = img.shape[:2]
        label_h = 40
        canvas = np.ones((h + label_h, w, 3), dtype=np.uint8) * 255
        canvas[label_h:, :] = img
        cv2.putText(
            canvas, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 0, 0), 2, cv2.LINE_AA
        )
        return canvas

    original_labeled = add_label(original, "Original")
    styled_labeled = add_label(styled, f"Style: {style_name}")

    # 水平拼接
    comparison = np.hstack([original_labeled, styled_labeled])

    return comparison


def save_result(
    original: np.ndarray,
    styled: np.ndarray,
    style_name: str,
    output_dir: str = "output",
) -> dict:
    """
    保存风格化结果和对比图

    Returns:
        dict with keys: styled_path, comparison_path
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    styled_path = output_path / f"{style_name}_{timestamp}.png"
    comparison = create_comparison(original, styled, style_name)
    comparison_path = output_path / f"comparison_{style_name}_{timestamp}.png"

    cv2.imwrite(str(styled_path), styled)
    cv2.imwrite(str(comparison_path), comparison)

    return {
        "styled_path": str(styled_path),
        "comparison_path": str(comparison_path),
    }


def get_available_styles() -> list:
    """返回所有可用风格名称"""
    return list(STYLE_HANDLERS.keys())


# ── CLI 入口 ─────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    import argparse

    parser = argparse.ArgumentParser(description="人脸卡通化/风格迁移工具")
    parser.add_argument("--input", "-i", required=True, help="输入图片路径")
    parser.add_argument("--style", "-s", default="anime",
                        choices=get_available_styles(),
                        help="风格名称")
    parser.add_argument("--output", "-o", default="output", help="输出目录")
    parser.add_argument("--max-size", type=int, default=1024, help="最大处理尺寸")
    args = parser.parse_args()

    img = cv2.imread(args.input)
    if img is None:
        print(f"Error: 无法读取图片 {args.input}")
        sys.exit(1)

    result = style_transfer(img, args.style, args.max_size)

    info = save_result(img, result, args.style, args.output)
    print(f"风格化完成!")
    print(f"  风格: {args.style}")
    print(f"  结果: {info['styled_path']}")
    print(f"  对比: {info['comparison_path']}")