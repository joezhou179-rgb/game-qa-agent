"""Image utilities: 0..1000 coordinate grid overlay, click reticles, and zero-cost pixel sentinels."""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont


@dataclass
class PixelHealth:
    width: int
    height: int
    mean_luma: float
    p98_luma: float
    magenta_ratio: float
    diff_mad: Optional[float]
    issues: List[dict]


def resize_for_vlm(img: Image.Image, max_dim: int = 1280) -> Image.Image:
    w, h = img.size
    longest = max(w, h)
    if longest <= max_dim:
        return img.copy()
    scale = max_dim / float(longest)
    return img.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.LANCZOS)


def image_to_jpeg_bytes(img: Image.Image, max_dim: int = 1280, quality: int = 85) -> bytes:
    scaled = resize_for_vlm(img, max_dim=max_dim).convert("RGB")
    buf = io.BytesIO()
    scaled.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def draw_coordinate_grid(img: Image.Image, max_dim: int = 1280, step: int = 100) -> Image.Image:
    """Overlay a crisp 0..1000 normalized coordinate grid so VLM clicks accurately."""
    base = resize_for_vlm(img, max_dim=max_dim).convert("RGBA")
    w, h = base.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    try:
        font = ImageFont.truetype("arial.ttf", max(11, int(min(w, h) * 0.018)))
    except Exception:
        font = ImageFont.load_default()

    line_color = (0, 255, 255, 95)
    major_color = (255, 230, 0, 140)
    bg_color = (0, 0, 0, 175)
    txt_color = (255, 255, 120, 255)

    for v in range(step, 1000, step):
        x = int(round(v / 1000.0 * w))
        y = int(round(v / 1000.0 * h))
        col = major_color if v == 500 else line_color
        draw.line([(x, 0), (x, h)], fill=col, width=2 if v == 500 else 1)
        draw.line([(0, y), (w, y)], fill=col, width=2 if v == 500 else 1)

        label = str(v)
        # Top & bottom X labels
        draw.rectangle([x - 16, 2, x + 16, 18], fill=bg_color)
        draw.text((x - 13, 3), label, fill=txt_color, font=font)
        draw.rectangle([x - 16, h - 20, x + 16, h - 2], fill=bg_color)
        draw.text((x - 13, h - 19), label, fill=txt_color, font=font)

        # Left & right Y labels
        draw.rectangle([2, y - 9, 34, y + 9], fill=bg_color)
        draw.text((4, y - 8), label, fill=txt_color, font=font)
        draw.rectangle([w - 36, y - 9, w - 2, y + 9], fill=bg_color)
        draw.text((w - 34, y - 8), label, fill=txt_color, font=font)

    return Image.alpha_composite(base, overlay).convert("RGB")


def draw_click_marker(
    img: Image.Image,
    norm_x: float,
    norm_y: float,
    norm_x2: Optional[float] = None,
    norm_y2: Optional[float] = None,
    label: str = "",
) -> Image.Image:
    """Draw a red reticle (and arrow for swipe) showing exactly where the agent acted."""
    out = img.convert("RGB").copy()
    w, h = out.size
    draw = ImageDraw.Draw(out)
    px = int(round(norm_x / 1000.0 * w))
    py = int(round(norm_y / 1000.0 * h))
    r = max(14, int(min(w, h) * 0.025))

    draw.ellipse([px - r, py - r, px + r, py + r], outline=(255, 50, 50), width=4)
    draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(255, 255, 0))
    draw.line([(px - r - 8, py), (px + r + 8, py)], fill=(255, 50, 50), width=2)
    draw.line([(px, py - r - 8), (px, py + r + 8)], fill=(255, 50, 50), width=2)

    if norm_x2 is not None and norm_y2 is not None:
        px2 = int(round(norm_x2 / 1000.0 * w))
        py2 = int(round(norm_y2 / 1000.0 * h))
        draw.line([(px, py), (px2, py2)], fill=(255, 200, 0), width=5)
        draw.ellipse([px2 - 9, py2 - 9, px2 + 9, py2 + 9], fill=(255, 200, 0))

    if label:
        tx = min(max(8, px + r + 6), max(8, w - 180))
        ty = min(max(8, py - 14), max(8, h - 28))
        draw.rectangle([tx - 4, ty - 2, tx + len(label) * 8 + 12, ty + 18], fill=(20, 20, 20))
        draw.text((tx, ty), label, fill=(255, 255, 120))
    return out


def _thumb_pixels(img: Image.Image, size: Tuple[int, int] = (160, 90)) -> List[Tuple[int, int, int]]:
    small = img.convert("RGB").resize(size, Image.Resampling.BILINEAR)
    # Pillow 12+ supports get_flattened_data; fallback to getdata for older versions
    if hasattr(small, "get_flattened_data"):
        return list(small.get_flattened_data())
    return list(small.getdata())


def analyze_pixel_health(
    img: Image.Image,
    prev_img: Optional[Image.Image] = None,
    magenta_threshold: float = 0.004,
) -> PixelHealth:
    """Zero-cost deterministic pixel sentinels: black screen, missing-shader magenta, frame diff."""
    pixels = _thumb_pixels(img)
    total = len(pixels)
    lumas: List[float] = []
    magenta_count = 0

    for r, g, b in pixels:
        lumas.append(0.299 * r + 0.587 * g + 0.114 * b)
        # Unity missing shader signature pink/magenta
        if r >= 205 and b >= 205 and g <= 55:
            magenta_count += 1

    lumas.sort()
    mean_luma = sum(lumas) / total if total else 0.0
    p98_luma = lumas[int(total * 0.98)] if total else 0.0
    magenta_ratio = magenta_count / total if total else 0.0

    diff_mad: Optional[float] = None
    if prev_img is not None:
        prev_px = _thumb_pixels(prev_img)
        if len(prev_px) == total and total > 0:
            diff_sum = 0
            for (r1, g1, b1), (r2, g2, b2) in zip(pixels, prev_px):
                diff_sum += abs(r1 - r2) + abs(g1 - g2) + abs(b1 - b2)
            diff_mad = round(diff_sum / (total * 3.0), 2)

    issues: List[dict] = []
    if mean_luma < 6.0 and p98_luma < 20.0:
        issues.append(
            {
                "severity": "P0",
                "source": "pixel",
                "category": "BlackScreen",
                "title": "疑似黑屏",
                "description": f"整帧平均亮度仅 {mean_luma:.1f}（98% 分位 {p98_luma:.1f}），画面全黑或未正常渲染。",
                "confidence": "high",
            }
        )

    if magenta_ratio >= magenta_threshold:
        issues.append(
            {
                "severity": "P1",
                "source": "pixel",
                "category": "MissingShader",
                "title": "疑似洋红材质/Shader 丢失",
                "description": f"检测到洋红像素占比 {magenta_ratio * 100:.2f}%（阈值 {magenta_threshold * 100:.2f}%），可能存在 Missing Shader 或材质丢失。",
                "confidence": "high",
            }
        )

    return PixelHealth(
        width=img.width,
        height=img.height,
        mean_luma=round(mean_luma, 1),
        p98_luma=round(p98_luma, 1),
        magenta_ratio=round(magenta_ratio, 4),
        diff_mad=diff_mad,
        issues=issues,
    )
