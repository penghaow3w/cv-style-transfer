<div align="center">

# CV Style Transfer

**人脸卡通化 / 风格迁移工具 — 一键将照片转换为多种艺术风格**

**Face Cartoonization & Style Transfer — Convert photos to artistic styles with one click**

</div>

---

## 项目简介 / About

**中文：** 基于 OpenCV 图像处理算法实现的风格迁移工具，无需 GPU 即可运行，支持 6 种艺术风格。提供 Gradio Web 界面和 CLI 命令行两种使用方式。

**English:** A style transfer tool based on OpenCV image processing algorithms. No GPU required. Supports 6 artistic styles with both Gradio web UI and CLI interfaces.

---

## 风格预览 / Styles

| 风格 / Style | 说明 / Description |
|-------------|-------------------|
| 🎨 动漫风 / Anime | 扁平色块 + 清晰轮廓线，模拟日式动漫风格 / Flat colors + sharp outlines, Japanese anime style |
| 🖌️ 水彩风 / Watercolor | 柔和笔触 + 色彩融合，呈现水彩画质感 / Soft brush strokes + color blending |
| 🖼️ 油画风 / Oil Painting | 浓郁色彩 + 笔触纹理，油画厚重感 / Rich colors + brush texture |
| ✏️ 素描风 / Sketch | 黑白素描效果，铅笔线条质感 / Black & white pencil sketch |
| 🖍️ 彩铅风 / Color Pencil | 彩色铅笔绘画风格 / Colored pencil drawing style |
| 🌑 哥特暗黑风 / Gothic | 暗黑冷色调 + 高对比度，哥特电影风格 / Dark cold tones + high contrast |

---

## 快速开始 / Quick Start

### 安装 / Installation

```bash
pip install -r requirements.txt
```

### Web 界面 / Web UI

```bash
python app.py
```

浏览器打开 `http://localhost:7860`

### CLI 命令行

```bash
# 动漫风 / Anime
python inference.py --input photo.jpg --style anime

# 水彩风 / Watercolor
python inference.py --input photo.jpg --style watercolor

# 油画风 / Oil Painting
python inference.py --input photo.jpg --style oil_painting

# 素描风 / Sketch
python inference.py --input photo.jpg --style sketch

# 彩铅风 / Color Pencil
python inference.py --input photo.jpg --style color_pencil

# 哥特暗黑风 / Gothic
python inference.py --input photo.jpg --style gothic
```

结果自动保存到 `output/` 目录 / Results are saved to `output/` directory.

### 训练模型 / Training

```bash
python train.py \
  --content-dir ./data/content \
  --style-dir ./data/style \
  --epochs 10
```

---

## 项目结构 / Project Structure

```
cv-style-transfer/
├── inference.py    # 核心推理引擎 / Inference engine (6 style algorithms)
├── train.py        # PyTorch 训练框架 / Training framework (VGG19 perceptual loss)
├── app.py          # Gradio Web 界面 / Web UI
├── requirements.txt
└── output/         # 风格化结果输出 / Output directory
```

---

## 技术方案 / Technical Approach

所有风格基于 OpenCV 传统图像处理算法 / All styles are based on OpenCV traditional image processing:

| 风格 / Style | 技术方案 / Technique |
|-------------|-------------------|
| 动漫风 / Anime | 双边滤波 + K-means 颜色量化 + 自适应阈值边缘 / Bilateral filter + K-means quantization + adaptive threshold |
| 水彩风 / Watercolor | OpenCV stylization 滤镜 + 色彩增强 / Stylization filter + color enhancement |
| 油画风 / Oil Painting | 细节增强 + 双边滤波 + CLAHE + 饱和度增强 / Detail enhance + bilateral filter + CLAHE + saturation |
| 素描风 / Sketch | OpenCV pencilSketch 滤镜 |
| 彩铅风 / Color Pencil | OpenCV pencilSketch 彩色输出 / Color pencil sketch |
| 哥特风 / Gothic | 对比度增强 + 冷色调 + Canny 边缘叠加 / Contrast boost + cool tones + Canny edge overlay |