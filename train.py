"""
人脸卡通化/风格迁移 — 模型训练脚本

本文件提供基于 PyTorch 的轻量级风格迁移训练框架。
使用预训练 VGG19 作为感知损失网络，训练一个图像变换网络。

用法:
    python train.py --content-dir ./data/content --style-dir ./data/style --epochs 10
"""

import argparse
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import numpy as np


# ── 配置 ─────────────────────────────────────────────────────────

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── 数据集 ───────────────────────────────────────────────────────

class ImageDataset(Dataset):
    """简单图片数据集，支持 content 和 style 两类"""

    def __init__(self, root_dir: str, image_size: int = 256):
        self.root_dir = Path(root_dir)
        self.image_paths = list(self.root_dir.glob("*.*"))
        self.image_paths = [
            p for p in self.image_paths
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        ]
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img)


# ── 变换网络（轻量级 U-Net 风格） ─────────────────────────────────

class TransformerNet(nn.Module):
    """
    轻量级图像变换网络
    使用残差块 + 上采样实现风格迁移
    """

    def __init__(self):
        super().__init__()
        # Encoder
        self.enc1 = self._conv_block(3, 32, 9, 1)
        self.enc2 = self._conv_block(32, 64, 3, 2)
        self.enc3 = self._conv_block(64, 128, 3, 2)

        # Residual blocks
        self.res1 = self._residual_block(128)
        self.res2 = self._residual_block(128)
        self.res3 = self._residual_block(128)
        self.res4 = self._residual_block(128)
        self.res5 = self._residual_block(128)

        # Decoder
        self.dec1 = self._upsample_block(128, 64)
        self.dec2 = self._upsample_block(64, 32)
        self.dec3 = self._conv_block(32, 3, 9, 1, relu=False)

    def _conv_block(self, in_c, out_c, kernel, stride, relu=True):
        layers = [
            nn.Conv2d(in_c, out_c, kernel, stride, kernel // 2),
            nn.InstanceNorm2d(out_c),
        ]
        if relu:
            layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def _residual_block(self, channels):
        return nn.Sequential(
            self._conv_block(channels, channels, 3, 1),
            self._conv_block(channels, channels, 3, 1, relu=False),
        )

    def _upsample_block(self, in_c, out_c):
        return nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            self._conv_block(in_c, out_c, 3, 1),
        )

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)

        r = self.res1(e3)
        r = self.res2(r) + r
        r = self.res3(r) + r
        r = self.res4(r) + r
        r = self.res5(r) + r

        d1 = self.dec1(r)
        d2 = self.dec2(d1)
        out = self.dec3(d2)

        return out


# ── VGG 感知损失 ─────────────────────────────────────────────────

class VGGLoss(nn.Module):
    """基于预训练 VGG19 的感知损失"""

    def __init__(self):
        super().__init__()
        vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features[:36]
        for param in vgg.parameters():
            param.requires_grad = False
        self.vgg = vgg.to(DEVICE).eval()
        self.loss_fn = nn.MSELoss()

    def forward(self, x, y):
        x_feat = self.vgg(x)
        y_feat = self.vgg(y)
        return self.loss_fn(x_feat, y_feat)


# ── 训练循环 ─────────────────────────────────────────────────────

def train(
    content_dir: str,
    style_dir: str,
    output_model: str = "models/transformer.pth",
    epochs: int = 10,
    batch_size: int = 4,
    image_size: int = 256,
    lr: float = 1e-3,
    content_weight: float = 1.0,
    style_weight: float = 1e5,
):
    """
    训练风格迁移模型

    Args:
        content_dir: 内容图片目录
        style_dir: 风格图片目录
        output_model: 模型保存路径
        epochs: 训练轮数
        batch_size: 批次大小
        image_size: 输入图片尺寸
        lr: 学习率
        content_weight: 内容损失权重
        style_weight: 风格损失权重
    """
    print(f"Device: {DEVICE}")
    print(f"Content dir: {content_dir}")
    print(f"Style dir: {style_dir}")

    # 数据加载
    content_dataset = ImageDataset(content_dir, image_size)
    style_dataset = ImageDataset(style_dir, image_size)

    if len(content_dataset) == 0:
        raise FileNotFoundError(f"内容目录 {content_dir} 中未找到图片文件")
    if len(style_dataset) == 0:
        raise FileNotFoundError(f"风格目录 {style_dir} 中未找到图片文件")

    content_loader = DataLoader(content_dataset, batch_size=batch_size, shuffle=True)
    style_loader = DataLoader(style_dataset, batch_size=batch_size, shuffle=True)

    print(f"Content images: {len(content_dataset)}")
    print(f"Style images: {len(style_dataset)}")

    # 模型
    model = TransformerNet().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    vgg_loss = VGGLoss()

    # 训练
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        style_iter = iter(style_loader)

        for batch_idx, content_imgs in enumerate(content_loader):
            try:
                style_imgs = next(style_iter)
            except StopIteration:
                style_iter = iter(style_loader)
                style_imgs = next(style_iter)

            content_imgs = content_imgs.to(DEVICE)
            style_imgs = style_imgs.to(DEVICE)

            optimizer.zero_grad()

            # 前向传播
            transformed = model(content_imgs)

            # 内容损失
            content_loss = vgg_loss(transformed, content_imgs) * content_weight

            # 风格损失（简化：使用 Gram 矩阵）
            style_loss = 0.0
            for t, s in zip(
                [transformed, transformed],
                [style_imgs, style_imgs],
            ):
                # 使用 VGG 特征
                t_feat = vgg_loss.vgg(t)
                s_feat = vgg_loss.vgg(s)

                b, c, h, w = t_feat.shape
                t_gram = t_feat.view(b, c, -1) @ t_feat.view(b, c, -1).transpose(1, 2)
                s_gram = s_feat.view(b, c, -1) @ s_feat.view(b, c, -1).transpose(1, 2)
                t_gram = t_gram / (c * h * w)
                s_gram = s_gram / (c * h * w)
                style_loss += nn.functional.mse_loss(t_gram, s_gram)

            style_loss = style_loss * style_weight

            loss = content_loss + style_loss
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            if batch_idx % 10 == 0:
                print(
                    f"Epoch [{epoch + 1}/{epochs}] "
                    f"Batch [{batch_idx}/{len(content_loader)}] "
                    f"Loss: {loss.item():.4f}"
                )

        avg_loss = total_loss / len(content_loader)
        print(f"Epoch [{epoch + 1}/{epochs}] Average Loss: {avg_loss:.4f}")

    # 保存模型
    output_dir = Path(output_model).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_model)
    print(f"模型已保存到: {output_model}")


# ── CLI ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="风格迁移模型训练")
    parser.add_argument("--content-dir", type=str, required=True, help="内容图片目录")
    parser.add_argument("--style-dir", type=str, required=True, help="风格图片目录")
    parser.add_argument("--output", type=str, default="models/transformer.pth", help="模型保存路径")
    parser.add_argument("--epochs", type=int, default=10, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=4, help="批次大小")
    parser.add_argument("--image-size", type=int, default=256, help="图片尺寸")
    parser.add_argument("--lr", type=float, default=1e-3, help="学习率")
    parser.add_argument("--content-weight", type=float, default=1.0, help="内容损失权重")
    parser.add_argument("--style-weight", type=float, default=1e5, help="风格损失权重")

    args = parser.parse_args()
    train(
        content_dir=args.content_dir,
        style_dir=args.style_dir,
        output_model=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        image_size=args.image_size,
        lr=args.lr,
        content_weight=args.content_weight,
        style_weight=args.style_weight,
    )