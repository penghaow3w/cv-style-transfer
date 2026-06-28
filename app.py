"""
人脸卡通化/风格迁移 — Gradio Web 界面
"""

import os
import cv2
import numpy as np
import gradio as gr
from pathlib import Path
from inference import (
    style_transfer,
    create_comparison,
    get_available_styles,
    save_result,
)

# ── 风格中文映射 ─────────────────────────────────────────────────

STYLE_LABELS = {
    "anime": "动漫风",
    "watercolor": "水彩风",
    "oil_painting": "油画风",
    "sketch": "素描风",
    "color_pencil": "彩铅风",
    "gothic": "哥特暗黑风",
}

STYLE_DESCRIPTIONS = {
    "anime": "扁平色块 + 清晰轮廓线，模拟日式动漫风格",
    "watercolor": "柔和笔触 + 色彩融合，呈现水彩画质感",
    "oil_painting": "浓郁色彩 + 笔触纹理，油画般的厚重感",
    "sketch": "黑白素描效果，铅笔线条质感",
    "color_pencil": "彩色铅笔绘画风格，保留色彩层次",
    "gothic": "暗黑冷色调 + 高对比度，哥特电影风格",
}

# ── 处理函数 ─────────────────────────────────────────────────────

def process_image(image: np.ndarray, style_key: str) -> tuple:
    """
    处理上传的图片，返回风格化结果和对比图

    Args:
        image: 上传的图片 (numpy array, RGB)
        style_key: 风格键名

    Returns:
        (styled_rgb, comparison_rgb, message)
    """
    if image is None:
        return None, None, "请先上传图片"

    try:
        # Gradio 输入是 RGB，转为 BGR 供 OpenCV 处理
        img_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # 风格迁移
        styled_bgr = style_transfer(img_bgr, style=style_key)

        # 保存结果
        info = save_result(img_bgr, styled_bgr, style_key, output_dir="output")

        # 创建对比图
        comparison_bgr = create_comparison(img_bgr, styled_bgr, STYLE_LABELS[style_key])

        # 转回 RGB 供 Gradio 显示
        styled_rgb = cv2.cvtColor(styled_bgr, cv2.COLOR_BGR2RGB)
        comparison_rgb = cv2.cvtColor(comparison_bgr, cv2.COLOR_BGR2RGB)

        style_name = STYLE_LABELS.get(style_key, style_key)
        message = (
            f"风格转换完成！风格: {style_name}\n"
            f"结果已保存至: {info['styled_path']}\n"
            f"对比图已保存至: {info['comparison_path']}"
        )

        return styled_rgb, comparison_rgb, message

    except Exception as e:
        return None, None, f"处理失败: {str(e)}"


# ── 自定义 CSS ───────────────────────────────────────────────────

CUSTOM_CSS = """
    .gradio-container {
        max-width: 1200px !important;
        margin: 0 auto !important;
    }
    .style-card {
        border: 2px solid #e0e0e0;
        border-radius: 12px;
        padding: 16px;
        transition: all 0.3s ease;
    }
    .style-card:hover {
        border-color: #6366f1;
        box-shadow: 0 4px 12px rgba(99, 102, 241, 0.2);
    }
    .title-gradient {
        background: linear-gradient(135deg, #6366f1, #8b5cf6, #a855f7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    footer {
        display: none !important;
    }
    """

# ── 构建界面 ─────────────────────────────────────────────────────

def create_ui():
    """创建 Gradio 界面"""

    with gr.Blocks(
        title="CV Style Transfer - 人脸卡通化/风格迁移",
    ) as demo:
        # 标题区域
        gr.HTML(
            """
            <div style="text-align: center; padding: 20px 0;">
                <h1 class="title-gradient" style="font-size: 2.5em; font-weight: 800; margin: 0;">
                    CV Style Transfer
                </h1>
                <p style="font-size: 1.1em; color: #64748b; margin-top: 8px;">
                    人脸卡通化 / 风格迁移工具 — 一键将照片转换为多种艺术风格
                </p>
            </div>
            """
        )

        # 风格选择卡片
        gr.HTML(
            """
            <div style="display: flex; flex-wrap: wrap; gap: 12px; justify-content: center; margin-bottom: 20px;">
                <div class="style-card" style="flex: 1; min-width: 150px; text-align: center;">
                    <div style="font-size: 2em;">🎨</div>
                    <div style="font-weight: 600; margin-top: 4px;">动漫风</div>
                    <div style="font-size: 0.8em; color: #888;">扁平色块 + 清晰轮廓</div>
                </div>
                <div class="style-card" style="flex: 1; min-width: 150px; text-align: center;">
                    <div style="font-size: 2em;">🖌️</div>
                    <div style="font-weight: 600; margin-top: 4px;">水彩风</div>
                    <div style="font-size: 0.8em; color: #888;">柔和笔触 + 色彩融合</div>
                </div>
                <div class="style-card" style="flex: 1; min-width: 150px; text-align: center;">
                    <div style="font-size: 2em;">🖼️</div>
                    <div style="font-weight: 600; margin-top: 4px;">油画风</div>
                    <div style="font-size: 0.8em; color: #888;">浓郁色彩 + 笔触纹理</div>
                </div>
                <div class="style-card" style="flex: 1; min-width: 150px; text-align: center;">
                    <div style="font-size: 2em;">✏️</div>
                    <div style="font-weight: 600; margin-top: 4px;">素描风</div>
                    <div style="font-size: 0.8em; color: #888;">黑白铅笔线条</div>
                </div>
                <div class="style-card" style="flex: 1; min-width: 150px; text-align: center;">
                    <div style="font-size: 2em;">🖍️</div>
                    <div style="font-weight: 600; margin-top: 4px;">彩铅风</div>
                    <div style="font-size: 0.8em; color: #888;">彩色铅笔质感</div>
                </div>
                <div class="style-card" style="flex: 1; min-width: 150px; text-align: center;">
                    <div style="font-size: 2em;">🌑</div>
                    <div style="font-weight: 600; margin-top: 4px;">哥特风</div>
                    <div style="font-size: 0.8em; color: #888;">暗黑冷色调</div>
                </div>
            </div>
            """
        )

        with gr.Row(equal_height=False):
            # 左侧：输入区域
            with gr.Column(scale=1):
                gr.Markdown("### 上传图片")
                input_image = gr.Image(
                    label="",
                    type="numpy",
                    height=350,
                    sources=["upload", "clipboard"],
                )

                style_selector = gr.Radio(
                    choices=[(v, k) for k, v in STYLE_LABELS.items()],
                    value="anime",
                    label="选择风格",
                    interactive=True,
                )

                # 风格描述
                style_desc = gr.Markdown(
                    STYLE_DESCRIPTIONS.get("anime", "")
                )

                submit_btn = gr.Button(
                    "开始转换",
                    variant="primary",
                    size="lg",
                )

                status_text = gr.Textbox(
                    label="状态",
                    interactive=False,
                    lines=3,
                )

            # 右侧：输出区域
            with gr.Column(scale=2):
                gr.Markdown("### 风格化结果")
                with gr.Tabs():
                    with gr.TabItem("风格化图片"):
                        output_image = gr.Image(
                            label="",
                            type="numpy",
                            height=400,
                        )
                    with gr.TabItem("对比图"):
                        comparison_image = gr.Image(
                            label="",
                            type="numpy",
                            height=400,
                        )

        # 更新风格描述
        def update_style_desc(style_key):
            return STYLE_DESCRIPTIONS.get(style_key, "")

        style_selector.change(
            fn=update_style_desc,
            inputs=[style_selector],
            outputs=[style_desc],
        )

        # 提交处理
        submit_btn.click(
            fn=process_image,
            inputs=[input_image, style_selector],
            outputs=[output_image, comparison_image, status_text],
        )

        # 底部信息
        gr.HTML(
            """
            <div style="text-align: center; padding: 20px; color: #94a3b8; font-size: 0.85em; margin-top: 20px;">
                CV Style Transfer | 基于 OpenCV 图像处理 | 支持 6 种艺术风格
            </div>
            """
        )

    return demo


# ── 入口 ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    demo = create_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        css=CUSTOM_CSS,
        theme=gr.themes.Soft(
            primary_hue="indigo",
            secondary_hue="purple",
            neutral_hue="slate",
        ),
    )