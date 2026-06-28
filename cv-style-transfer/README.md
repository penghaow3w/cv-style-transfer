# CV Style Transfer - 人脸卡通化/风格迁移

基于 OpenCV 图像处理算法实现的人脸卡通化与风格迁移工具，无需 GPU 即可运行，支持 6 种艺术风格。

## 风格预览

| 风格 | 说明 |
|------|------|
| 🎨 **动漫风** | 扁平色块 + 清晰轮廓线，模拟日式动漫风格 |
| 🖌️ **水彩风** | 柔和笔触 + 色彩融合，呈现水彩画质感 |
| 🖼️ **油画风** | 浓郁色彩 + 笔触纹理，油画般的厚重感 |
| ✏️ **素描风** | 黑白素描效果，铅笔线条质感 |
| 🖍️ **彩铅风** | 彩色铅笔绘画风格，保留色彩层次 |
| 🌑 **哥特暗黑风** | 暗黑冷色调 + 高对比度，哥特电影风格 |

## 快速开始

### 安装

```bash
pip install -r requirements.txt
```

### Web 界面（推荐）

```bash
python app.py
```

浏览器打开 `http://localhost:7860`，上传图片即可体验。

### CLI 命令行

```bash
python inference.py --input photo.jpg --style anime
python inference.py --input photo.jpg --style watercolor
python inference.py --input photo.jpg --style oil_painting
python inference.py --input photo.jpg --style sketch
python inference.py --input photo.jpg --style color_pencil
python inference.py --input photo.jpg --style gothic
```

结果和对比图自动保存到 `output/` 目录。

### 训练模型

```bash
python train.py \
  --content-dir ./data/content \
  --style-dir ./data/style \
  --epochs 10
```

## 项目结构

```
cv-style-transfer/
├── inference.py    # 核心推理引擎（6种风格算法实现）
├── train.py        # PyTorch 训练框架（VGG19感知损失）
├── app.py          # Gradio Web 界面
├── requirements.txt
└── output/         # 风格化结果输出目录
```

## 技术方案

所有风格均基于 OpenCV 传统图像处理算法实现：
- **动漫风** — 双边滤波 + K-means 颜色量化 + 自适应阈值边缘
- **水彩风** — OpenCV stylization 滤镜 + 色彩增强
- **油画风** — 细节增强 + 双边滤波 + CLAHE + 饱和度增强
- **素描风/彩铅风** — OpenCV pencilSketch 滤镜
- **哥特风** — 对比度增强 + 冷色调 + 边缘叠加