"""Lightweight Set-of-Mark (SoM) visual grounding overlay for VisionNavigator.

Inspired by modl.ai's spatial grounding findings, tailored for zero extra VLM/GPU cost:
  - Reuses local WinRT OCR (splitting wide horizontal gaps into separate clickable chips)
  - Reuses local icon template matcher (`assets/icons/*.png` + optional `labels.json`)
  - Deduplicates overlapping text/icon boxes (NMS) and caps element count to avoid visual clutter
  - Draws crisp numbered badges `[1]`, `[2]` + subtle fallback 0..1000 coordinate grid

Never use this overlay for VisualAuditor (auditor must always inspect clean raw screenshots).
"""

from __future__ import annotations

import concurrent.futures
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from PIL import Image, ImageDraw, ImageFont

from brain.grid_overlay import draw_coordinate_grid, resize_for_vlm
from brain.icon_matcher import IconMatch, find_icon, get_icon_dir
from brain.local_ocr import TextMatch, _unrotate_box, get_ocr_engine


DEFAULT_ICON_LABELS: Dict[str, str] = {
    "close_x": "关闭按钮(×)",
    "popup_close_x": "弹窗关闭(×)",
    "close_bar": "底部关闭栏",
    "help_q": "帮助说明(?)",
    "menu_hamburger": "菜单入口(≡)",
}

# Useful single-char UI glyphs that should NOT be dropped as punctuation noise
_KEEP_SINGLE_GLYPHS = {"×", "x", "X", "?", "？", "<", ">", "+", "-", "i", "I", "!", "！", "✓", "√"}


@dataclass
class SomElement:
    """A single grounded UI candidate with normalized 0..1000 coordinates."""

    id: int
    kind: str  # "text" | "icon"
    label: str
    x1: int
    y1: int
    x2: int
    y2: int
    cx: int
    cy: int
    score: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "label": self.label,
            "cx": self.cx,
            "cy": self.cy,
            "box_norm": [self.x1, self.y1, self.x2, self.y2],
            "score": round(self.score, 4),
        }


@dataclass
class SomResult:
    """Output of lightweight SoM detection + overlay rendering."""

    elements: List[SomElement]
    overlay_image: Image.Image
    prompt_text: str
    elapsed_ms: float
    ocr_count: int
    icon_count: int

    def lookup(self, target_id: Optional[int]) -> Optional[SomElement]:
        if target_id is None:
            return None
        for el in self.elements:
            if el.id == target_id:
                return el
        return None


def load_icon_labels(icon_dir: Optional[Path] = None) -> Dict[str, str]:
    icon_dir = icon_dir or get_icon_dir()
    labels = dict(DEFAULT_ICON_LABELS)
    meta_path = icon_dir / "labels.json"
    if meta_path.exists():
        try:
            custom = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(custom, dict):
                for k, v in custom.items():
                    if isinstance(k, str) and isinstance(v, str) and v.strip():
                        labels[k.strip()] = v.strip()
        except Exception:
            pass
    return labels


def _clamp_norm(v: float) -> int:
    return max(0, min(1000, int(round(v))))


def _box_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)


def _is_meaningful_text(text: str) -> bool:
    t = text.strip()
    if not t:
        return False
    if len(t) == 1:
        if t in _KEEP_SINGLE_GLYPHS:
            return True
        # Keep single CJK or alphanumeric glyph (e.g. tab names or digits)
        return bool(re.match(r"[\u4e00-\u9fffA-Za-z0-9]", t))
    # Drop pure repeated punctuation noise like "..." or "---"
    if re.fullmatch(r"[\W_]+", t) and not any(ch in _KEEP_SINGLE_GLYPHS for ch in t):
        return False
    return True


def split_ocr_raw_into_chips(
    raw_data: dict,
    *,
    gap_height_ratio: float = 1.6,
    min_gap_norm: int = 32,
) -> List[SomElement]:
    """Convert WinRT OCR raw output into clickable UI text chips.

    WinRT often merges horizontally aligned buttons (e.g. bottom nav bar '图鉴   活动   商城')
    into a single OCR line. Splitting words whose horizontal gap exceeds `gap_height_ratio * h`
    (and `min_gap_norm` in 0..1000 coords) yields separate tight clickable boxes per button.
    """
    w = max(1, int(raw_data.get("width") or 1))
    h = max(1, int(raw_data.get("height") or 1))
    angle_deg = float(raw_data.get("angle") or 0.0)
    chips: List[SomElement] = []

    for ln in raw_data.get("lines") or []:
        words = [wd for wd in (ln.get("words") or []) if str(wd.get("t") or "").strip()]
        if not words:
            continue
        words.sort(key=lambda wd: float(wd.get("x", 0.0)))

        groups: List[List[dict]] = [[words[0]]]
        for wd in words[1:]:
            prev = groups[-1][-1]
            prev_x2 = float(prev["x"]) + float(prev["w"])
            cur_x1 = float(wd["x"])
            gap_px = cur_x1 - prev_x2
            avg_h = max(6.0, (float(prev["h"]) + float(wd["h"])) / 2.0)
            gap_norm = (gap_px / float(w)) * 1000.0
            if gap_px > avg_h * gap_height_ratio and gap_norm >= min_gap_norm:
                groups.append([wd])
            else:
                groups[-1].append(wd)

        for grp in groups:
            raw_txt = "".join(str(wd.get("t") or "").strip() for wd in grp)
            raw_txt = re.sub(r"\s+", "", raw_txt)
            if not _is_meaningful_text(raw_txt):
                continue

            bx1 = min(float(wd["x"]) for wd in grp)
            by1 = min(float(wd["y"]) for wd in grp)
            bx2 = max(float(wd["x"]) + float(wd["w"]) for wd in grp)
            by2 = max(float(wd["y"]) + float(wd["h"]) for wd in grp)
            bx1, by1, bx2, by2 = _unrotate_box(bx1, by1, bx2, by2, w, h, angle_deg)

            nx1 = _clamp_norm(bx1 * 1000.0 / w)
            ny1 = _clamp_norm(by1 * 1000.0 / h)
            nx2 = _clamp_norm(bx2 * 1000.0 / w)
            ny2 = _clamp_norm(by2 * 1000.0 / h)

            bw = nx2 - nx1
            bh = ny2 - ny1
            # Ignore degenerate or full-screen bogus boxes
            if bw < 6 or bh < 6 or (bw > 880 and bh > 450):
                continue

            chips.append(
                SomElement(
                    id=0,
                    kind="text",
                    label=raw_txt[:24],
                    x1=nx1,
                    y1=ny1,
                    x2=nx2,
                    y2=ny2,
                    cx=_clamp_norm((nx1 + nx2) / 2.0),
                    cy=_clamp_norm((ny1 + ny2) / 2.0),
                    score=1.0,
                )
            )
    return chips


def detect_icon_elements(
    raw_img: Image.Image,
    *,
    icon_dir: Optional[Path] = None,
    threshold: float = 0.90,
    scales: Sequence[float] = (1.0,),
    time_budget_sec: float = 1.2,
) -> List[SomElement]:
    """Run local template matcher over the active project's icon templates within a tight time budget."""
    icon_dir = icon_dir or get_icon_dir()
    if not icon_dir.exists():
        return []
    labels = load_icon_labels(icon_dir)
    icon_files = sorted(p for p in icon_dir.iterdir() if p.suffix.lower() == ".png")
    if not icon_files:
        return []

    t0 = time.perf_counter()
    found: List[SomElement] = []
    for p in icon_files:
        if time_budget_sec > 0 and (time.perf_counter() - t0) > time_budget_sec:
            break
        try:
            m: Optional[IconMatch] = find_icon(
                raw_img,
                p,
                threshold=threshold,
                scales=scales,
                icon_dir=icon_dir,
            )
        except Exception:
            continue
        if m is not None:
            found.append(
                SomElement(
                    id=0,
                    kind="icon",
                    label=labels.get(m.icon_name, m.icon_name),
                    x1=m.x1,
                    y1=m.y1,
                    x2=m.x2,
                    y2=m.y2,
                    cx=m.cx,
                    cy=m.cy,
                    score=m.score,
                )
            )
    return found


def deduplicate_and_number(
    text_elements: Sequence[SomElement],
    icon_elements: Sequence[SomElement],
    *,
    iou_threshold: float = 0.45,
    center_dist_threshold: int = 24,
    max_elements: int = 45,
) -> List[SomElement]:
    """Merge icons + OCR chips, suppress duplicates (preferring icons over single-char glyphs),
    sort in reading order (top-to-bottom bands, left-to-right), and assign 1..N IDs.
    """
    # Prioritize icons first (higher semantic value for glyph buttons like × / ? / ≡), then text
    ordered_candidates: List[SomElement] = sorted(icon_elements, key=lambda e: -e.score) + list(text_elements)
    kept: List[SomElement] = []

    for cand in ordered_candidates:
        cbox = (cand.x1, cand.y1, cand.x2, cand.y2)
        duplicate = False
        for prev in kept:
            pbox = (prev.x1, prev.y1, prev.x2, prev.y2)
            iou = _box_iou(cbox, pbox)
            dist = ((cand.cx - prev.cx) ** 2 + (cand.cy - prev.cy) ** 2) ** 0.5
            if iou >= iou_threshold or (dist <= center_dist_threshold and prev.kind == cand.kind):
                duplicate = True
                break
            # If an icon overlaps a 1-char OCR glyph like "×" or "?", keep the icon
            if prev.kind == "icon" and cand.kind == "text" and len(cand.label) <= 2 and dist <= 32:
                duplicate = True
                break
        if not duplicate:
            kept.append(cand)

    # Reading order: group by 45-unit vertical bands, then left-to-right
    kept.sort(key=lambda e: (e.cy // 45, e.cx))

    # Enforce element cap to prevent visual clutter (modl.ai paper insight)
    if max_elements > 0 and len(kept) > max_elements:
        # Preserve all icons first, then evenly retain top text chips in reading order
        icons = [e for e in kept if e.kind == "icon"]
        texts = [e for e in kept if e.kind != "icon"]
        budget = max(0, max_elements - len(icons))
        kept = icons + texts[:budget]
        kept.sort(key=lambda e: (e.cy // 45, e.cx))

    numbered: List[SomElement] = []
    for idx, el in enumerate(kept, start=1):
        numbered.append(
            SomElement(
                id=idx,
                kind=el.kind,
                label=el.label,
                x1=el.x1,
                y1=el.y1,
                x2=el.x2,
                y2=el.y2,
                cx=el.cx,
                cy=el.cy,
                score=el.score,
            )
        )
    return numbered


def draw_som_overlay(
    raw_img: Image.Image,
    elements: Sequence[SomElement],
    *,
    max_dim: int = 1280,
    include_grid: bool = True,
) -> Image.Image:
    """Render clean numbered Set-of-Mark boxes onto the screenshot for VLM navigation."""
    if include_grid:
        base = draw_coordinate_grid(raw_img, max_dim=max_dim).convert("RGBA")
    else:
        base = resize_for_vlm(raw_img, max_dim=max_dim).convert("RGBA")

    w, h = base.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    font_sz = max(12, int(min(w, h) * 0.02))
    try:
        font = ImageFont.truetype("arialbd.ttf", font_sz)
    except Exception:
        try:
            font = ImageFont.truetype("arial.ttf", font_sz)
        except Exception:
            font = ImageFont.load_default()

    # Keep track of badge rectangles so labels rarely collide with each other
    placed_badges: List[Tuple[int, int, int, int]] = []

    for el in elements:
        px1 = int(round(el.x1 * w / 1000.0))
        py1 = int(round(el.y1 * h / 1000.0))
        px2 = int(round(el.x2 * w / 1000.0))
        py2 = int(round(el.y2 * h / 1000.0))

        # Slight padding around tight OCR boxes so border never cuts across glyphs
        pad = 3
        bx1 = max(0, px1 - pad)
        by1 = max(0, py1 - pad)
        bx2 = min(w - 1, px2 + pad)
        by2 = min(h - 1, py2 + pad)

        if el.kind == "icon":
            box_color = (255, 80, 180, 225)
            badge_bg = (210, 25, 120, 235)
        else:
            box_color = (0, 230, 255, 210)
            badge_bg = (10, 120, 180, 235)

        draw.rectangle([bx1, by1, bx2, by2], outline=box_color, width=2)

        tag = str(el.id)
        try:
            tb = draw.textbbox((0, 0), tag, font=font)
            tw = tb[2] - tb[0]
            th = tb[3] - tb[1]
        except Exception:
            tw = len(tag) * max(7, font_sz // 2)
            th = font_sz

        bw = tw + 8
        bh = th + 4
        # Prefer top-left outside box; fallback inside or top-right if colliding
        candidates = [
            (bx1, max(0, by1 - bh)),
            (max(0, bx2 - bw), max(0, by1 - bh)),
            (bx1, min(h - bh, by2)),
            (bx1, by1),
        ]
        chosen = candidates[0]
        for cx0, cy0 in candidates:
            cx0 = max(0, min(w - bw, cx0))
            cy0 = max(0, min(h - bh, cy0))
            rect = (cx0, cy0, cx0 + bw, cy0 + bh)
            if all(_box_iou(rect, pb) < 0.15 for pb in placed_badges):
                chosen = (cx0, cy0)
                break
        lx, ly = max(0, min(w - bw, chosen[0])), max(0, min(h - bh, chosen[1]))
        badge_rect = (lx, ly, lx + bw, ly + bh)
        placed_badges.append(badge_rect)

        draw.rectangle(badge_rect, fill=badge_bg, outline=(255, 255, 255, 220), width=1)
        draw.text((lx + 4, ly + 1), tag, fill=(255, 255, 255, 255), font=font)

    return Image.alpha_composite(base, overlay).convert("RGB")


def format_som_prompt(elements: Sequence[SomElement]) -> str:
    """Build a compact element index table for VLM prompts (minimal token overhead)."""
    if not elements:
        return "（本地检测未发现候选元素，请直接结合 0~1000 网格刻度返回 x, y 坐标）"
    lines = ["当前画面已自动标框的候选元素（优先通过 target_id 精确点击）："]
    for el in elements:
        kind_tag = "图标" if el.kind == "icon" else "文字"
        lines.append(f"[{el.id}] ({kind_tag}) {el.label} @ ({el.cx},{el.cy})")
    return "\n".join(lines)


def build_som_overlay(
    raw_img: Image.Image,
    *,
    enable_ocr: bool = True,
    enable_icons: bool = True,
    include_grid: bool = True,
    max_elements: int = 45,
    icon_threshold: float = 0.90,
    icon_scales: Sequence[float] = (1.0,),
    icon_dir: Optional[Path] = None,
    max_dim: int = 1280,
    _ocr_raw_provider: Optional[Callable[[Image.Image], dict]] = None,
    _icon_provider: Optional[Callable[[Image.Image], List[SomElement]]] = None,
) -> SomResult:
    """End-to-end lightweight Set-of-Mark pipeline (OCR + Icon in parallel + NMS + Overlay)."""
    t0 = time.perf_counter()

    def _run_ocr() -> List[SomElement]:
        if not enable_ocr:
            return []
        try:
            raw_ocr = _ocr_raw_provider(raw_img) if _ocr_raw_provider else get_ocr_engine().recognize_raw(raw_img)
            return split_ocr_raw_into_chips(raw_ocr)
        except Exception:
            return []

    def _run_icons() -> List[SomElement]:
        if not enable_icons:
            return []
        try:
            if _icon_provider is not None:
                return _icon_provider(raw_img)
            return detect_icon_elements(
                raw_img,
                icon_dir=icon_dir,
                threshold=icon_threshold,
                scales=icon_scales,
            )
        except Exception:
            return []

    if enable_ocr and enable_icons:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f_ocr = pool.submit(_run_ocr)
            f_icons = pool.submit(_run_icons)
            text_els = f_ocr.result()
            icon_els = f_icons.result()
    else:
        text_els = _run_ocr()
        icon_els = _run_icons()

    elements = deduplicate_and_number(
        text_els,
        icon_els,
        max_elements=max_elements,
    )
    overlay_img = draw_som_overlay(
        raw_img,
        elements,
        max_dim=max_dim,
        include_grid=include_grid,
    )
    prompt_text = format_som_prompt(elements)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return SomResult(
        elements=elements,
        overlay_image=overlay_img,
        prompt_text=prompt_text,
        elapsed_ms=elapsed_ms,
        ocr_count=sum(1 for e in elements if e.kind == "text"),
        icon_count=sum(1 for e in elements if e.kind == "icon"),
    )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Lightweight Set-of-Mark (OCR + Icon) overlay preview CLI")
    ap.add_argument("--image", required=True, help="Input screenshot path")
    ap.add_argument("--out", default="", help="Optional output PNG path for annotated SoM overlay")
    ap.add_argument("--no-grid", action="store_true", help="Disable fallback 0..1000 coordinate grid")
    ap.add_argument("--no-icons", action="store_true", help="Disable local icon template detection")
    ap.add_argument("--no-ocr", action="store_true", help="Disable local OCR detection")
    ap.add_argument("--max-elements", type=int, default=45, help="Max numbered boxes to draw")
    args = ap.parse_args()

    src = Path(args.image)
    img = Image.open(src).convert("RGB")
    res = build_som_overlay(
        img,
        enable_ocr=not args.no_ocr,
        enable_icons=not args.no_icons,
        include_grid=not args.no_grid,
        max_elements=args.max_elements,
    )
    print(
        f"[SoM] {src.name} | {len(res.elements)} elements "
        f"(text={res.ocr_count}, icon={res.icon_count}) | {res.elapsed_ms:.0f}ms"
    )
    print(res.prompt_text)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        res.overlay_image.save(out_path, format="PNG")
        print(f"[SoM] Saved preview overlay -> {out_path}")
