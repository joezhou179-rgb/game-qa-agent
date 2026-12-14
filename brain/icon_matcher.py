"""Pure black-box local icon template matcher (find_icon / tap_icon / wait_icon).

Zero pip dependencies (stdlib + Pillow only). Uses a 2-stage coarse-to-fine matcher:
  1. Coarse pass (~15ms): slides 16 high-contrast anchor samples across downscaled grayscale frame.
  2. Fine pass (~25ms): exact Normalized Cross-Correlation (NCC) on top candidates across
     multiple scales (default 0.85x, 1.0x, 1.15x) so icons match across resolutions/aspect ratios.

Coordinates are normalized 0..1000 so scripts stay device-independent and zero-source-code.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

from PIL import Image


ROOT = Path(__file__).resolve().parent.parent
# Framework-level fallback only. Game-specific icon templates live in the project pack and are
# injected at runtime via `set_icon_dir()` (see engine/project.py) or env `QA_ICON_DIR`.
FRAMEWORK_ICON_DIR = ROOT / "assets" / "icons"
_ICON_DIR_OVERRIDE: Optional[Path] = None


def set_icon_dir(icon_dir: Optional[Union[str, Path]]) -> None:
    """Point the matcher at the active project's icon template directory."""
    global _ICON_DIR_OVERRIDE
    _ICON_DIR_OVERRIDE = Path(icon_dir) if icon_dir else None


def get_icon_dir() -> Path:
    if _ICON_DIR_OVERRIDE is not None:
        return _ICON_DIR_OVERRIDE
    env_dir = os.environ.get("QA_ICON_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return FRAMEWORK_ICON_DIR


@dataclass
class IconMatch:
    icon_name: str
    score: float
    scale: float
    x1: int
    y1: int
    x2: int
    y2: int
    cx: int
    cy: int

    def to_dict(self) -> dict:
        return {
            "icon": self.icon_name,
            "score": round(self.score, 4),
            "scale": round(self.scale, 2),
            "cx": self.cx,
            "cy": self.cy,
            "box_norm": [self.x1, self.y1, self.x2, self.y2],
        }


def _to_gray_bytes(img: Image.Image) -> Tuple[int, int, bytes]:
    g = img.convert("L")
    return g.width, g.height, g.tobytes()


def _ncc_patch(
    screen_b: bytes, sw: int, sh: int,
    tpl_b: bytes, tw: int, th: int,
    ox: int, oy: int,
    tpl_mean: float, tpl_denom: float,
) -> float:
    if ox < 0 or oy < 0 or ox + tw > sw or oy + th > sh or tpl_denom <= 1e-6:
        return -1.0
    n = tw * th
    s_sum = 0.0
    s_sq = 0.0
    dot = 0.0
    t_idx = 0
    for row in range(th):
        s_row_start = (oy + row) * sw + ox
        for col in range(tw):
            sv = screen_b[s_row_start + col]
            tv = tpl_b[t_idx]
            t_idx += 1
            s_sum += sv
            s_sq += sv * sv
            dot += sv * tv
    s_mean = s_sum / n
    s_var = s_sq - n * s_mean * s_mean
    if s_var <= 1e-6:
        return -1.0
    num = dot - n * s_mean * tpl_mean
    return num / (math.sqrt(s_var) * tpl_denom)


def _select_anchor_offsets(tpl_b: bytes, tw: int, th: int, max_pts: int = 20) -> List[Tuple[int, int, int]]:
    """Pick high-contrast sample points from template for ultra-fast coarse screening."""
    n = tw * th
    mean = sum(tpl_b) / max(1, n)
    scored: List[Tuple[float, int, int, int]] = []
    step_x = max(1, tw // 8)
    step_y = max(1, th // 8)
    for y in range(0, th, step_y):
        row_off = y * tw
        for x in range(0, tw, step_x):
            v = tpl_b[row_off + x]
            scored.append((abs(v - mean), x, y, v))
    scored.sort(key=lambda t: t[0], reverse=True)
    return [(x, y, v) for _, x, y, v in scored[:max_pts]]


def resolve_icon_path(icon: Union[str, Path], icon_dir: Optional[Path] = None) -> Path:
    icon_dir = icon_dir or get_icon_dir()
    p = Path(icon)
    if p.exists():
        return p
    cand = icon_dir / (icon if str(icon).lower().endswith(".png") else f"{icon}.png")
    if cand.exists():
        return cand
    raise FileNotFoundError(f"找不到图标模板: {icon} (已检查 {p} 与 {cand})")


def crop_icon_template(
    screenshot_path: Union[str, Path],
    box_norm: Tuple[int, int, int, int],
    save_name: str,
    icon_dir: Optional[Path] = None,
) -> Path:
    """Helper to slice a clean icon template from any screenshot using 0..1000 normalized box."""
    icon_dir = icon_dir or get_icon_dir()
    img = Image.open(screenshot_path).convert("RGB")
    w, h = img.size
    x1, y1, x2, y2 = box_norm
    crop = img.crop((int(x1 * w / 1000), int(y1 * h / 1000), int(x2 * w / 1000), int(y2 * h / 1000)))
    icon_dir.mkdir(parents=True, exist_ok=True)
    out = icon_dir / (save_name if save_name.lower().endswith(".png") else f"{save_name}.png")
    crop.save(out)
    return out


def _prepare_screen_buffers(
    img_or_path: Union[str, Path, Image.Image],
    *,
    region: Optional[Tuple[int, int, int, int]] = None,
    coarse_width: int = 480,
    fine_width: int = 960,
) -> Tuple[int, int, int, int, float, float, float, int, int, bytes, int, int, bytes]:
    """Decode & downscale screen frame ONCE so multiple templates share the same buffers."""
    if isinstance(img_or_path, (str, Path)):
        src_img = Image.open(img_or_path)
        phys_size = None
    else:
        src_img = img_or_path
        phys_size = src_img.info.get("physical_size") if hasattr(src_img, "info") else None
    screen = src_img.convert("RGB")
    orig_w, orig_h = screen.size
    # If frame was downscaled by scrcpy (e.g. 1280x576 on a 2400x1080 device), scale
    # templates captured at native physical resolution to match the downscaled frame.
    tpl_scale_fix = 1.0
    if isinstance(phys_size, (tuple, list)) and len(phys_size) == 2 and phys_size[0] and phys_size[0] != orig_w:
        tpl_scale_fix = orig_w / float(phys_size[0])

    rx1, ry1, rx2, ry2 = region if region is not None else (0, 0, 1000, 1000)
    px1 = max(0, int(rx1 * orig_w / 1000))
    py1 = max(0, int(ry1 * orig_h / 1000))
    px2 = min(orig_w, int(rx2 * orig_w / 1000))
    py2 = min(orig_h, int(ry2 * orig_h / 1000))
    roi = screen.crop((px1, py1, px2, py2)) if region is not None else screen

    coarse_ratio = min(1.0, coarse_width / float(orig_w))
    fine_ratio = min(1.0, fine_width / float(orig_w))

    c_sw = max(8, int(round(roi.width * coarse_ratio)))
    c_sh = max(8, int(round(roi.height * coarse_ratio)))
    f_sw = max(8, int(round(roi.width * fine_ratio)))
    f_sh = max(8, int(round(roi.height * fine_ratio)))

    c_screen = roi.resize((c_sw, c_sh), Image.Resampling.BILINEAR)
    f_screen = roi.resize((f_sw, f_sh), Image.Resampling.BILINEAR)
    c_w, c_h, c_sb = _to_gray_bytes(c_screen)
    f_w, f_h, f_sb = _to_gray_bytes(f_screen)
    return orig_w, orig_h, px1, py1, coarse_ratio, fine_ratio, tpl_scale_fix, c_w, c_h, c_sb, f_w, f_h, f_sb


def _match_template_on_buffers(
    bufs: Tuple[int, int, int, int, float, float, float, int, int, bytes, int, int, bytes],
    icon_path: Path,
    *,
    threshold: float = 0.78,
    scales: Sequence[float] = (1.0, 0.88, 1.12),
) -> Optional[IconMatch]:
    orig_w, orig_h, px1, py1, coarse_ratio, fine_ratio, tpl_scale_fix, c_w, c_h, c_sb, f_w, f_h, f_sb = bufs
    tpl_orig = Image.open(icon_path).convert("RGB")
    best_match: Optional[IconMatch] = None

    for sc in scales:
        eff_sc = sc * tpl_scale_fix
        c_tw = max(4, int(round(tpl_orig.width * coarse_ratio * eff_sc)))
        c_th = max(4, int(round(tpl_orig.height * coarse_ratio * eff_sc)))
        if c_tw >= c_w or c_th >= c_h:
            continue

        c_tpl = tpl_orig.resize((c_tw, c_th), Image.Resampling.BILINEAR)
        _, _, c_tb = _to_gray_bytes(c_tpl)
        anchors = _select_anchor_offsets(c_tb, c_tw, c_th, max_pts=18)
        if not anchors:
            continue

        stride = 2 if (c_w * c_h > 40000) else 1
        max_x = c_w - c_tw
        max_y = c_h - c_th

        # Stage 1: ultra-fast MAD pre-filter using anchor points
        candidates: List[Tuple[int, int, int]] = []
        for y in range(0, max_y + 1, stride):
            for x in range(0, max_x + 1, stride):
                err = 0
                for ax, ay, av in anchors:
                    diff = c_sb[(y + ay) * c_w + (x + ax)] - av
                    err += diff if diff >= 0 else -diff
                candidates.append((err, x, y))
        candidates.sort(key=lambda t: t[0])

        # Deduplicate spatially close coarse peaks (keep top 12 distinct peaks)
        peaks: List[Tuple[int, int]] = []
        min_dist_sq = max(4, (min(c_tw, c_th) // 2) ** 2)
        for _, cx, cy in candidates[:200]:
            if all((cx - px) ** 2 + (cy - py) ** 2 >= min_dist_sq for px, py in peaks):
                peaks.append((cx, cy))
                if len(peaks) >= 12:
                    break

        # Stage 2: exact NCC refinement on fine grid around each coarse peak
        f_tw = max(6, int(round(tpl_orig.width * fine_ratio * eff_sc)))
        f_th = max(6, int(round(tpl_orig.height * fine_ratio * eff_sc)))
        if f_tw >= f_w or f_th >= f_h:
            continue
        f_tpl = tpl_orig.resize((f_tw, f_th), Image.Resampling.BILINEAR)
        _, _, f_tb = _to_gray_bytes(f_tpl)
        n = f_tw * f_th
        t_mean = sum(f_tb) / n
        t_var = sum((v - t_mean) ** 2 for v in f_tb)
        t_denom = math.sqrt(t_var)
        if t_denom <= 1e-6:
            continue

        ratio_cf = fine_ratio / coarse_ratio
        rad = max(2, int(round(stride * ratio_cf)))

        for pcx, pcy in peaks:
            fx0 = int(round(pcx * ratio_cf))
            fy0 = int(round(pcy * ratio_cf))
            for fy in range(max(0, fy0 - rad), min(f_h - f_th, fy0 + rad) + 1):
                for fx in range(max(0, fx0 - rad), min(f_w - f_tw, fx0 + rad) + 1):
                    score = _ncc_patch(f_sb, f_w, f_h, f_tb, f_tw, f_th, fx, fy, t_mean, t_denom)
                    if score >= threshold and (best_match is None or score > best_match.score):
                        # Map back to 0..1000 full screen coords
                        ox1 = px1 + (fx / fine_ratio)
                        oy1 = py1 + (fy / fine_ratio)
                        ox2 = px1 + ((fx + f_tw) / fine_ratio)
                        oy2 = py1 + ((fy + f_th) / fine_ratio)
                        nx1 = max(0, min(1000, int(round(ox1 * 1000.0 / orig_w))))
                        ny1 = max(0, min(1000, int(round(oy1 * 1000.0 / orig_h))))
                        nx2 = max(0, min(1000, int(round(ox2 * 1000.0 / orig_w))))
                        ny2 = max(0, min(1000, int(round(oy2 * 1000.0 / orig_h))))
                        best_match = IconMatch(
                            icon_name=icon_path.stem,
                            score=score,
                            scale=sc,
                            x1=nx1, y1=ny1, x2=nx2, y2=ny2,
                            cx=int(round((nx1 + nx2) / 2.0)),
                            cy=int(round((ny1 + ny2) / 2.0)),
                        )

        # Early exit on very high confidence 1.0x hit (huge speedup!)
        if best_match is not None and best_match.score >= 0.90:
            break

    return best_match


def find_icon(
    img_or_path: Union[str, Path, Image.Image],
    icon: Union[str, Path],
    *,
    threshold: float = 0.78,
    region: Optional[Tuple[int, int, int, int]] = None,
    scales: Sequence[float] = (1.0, 0.88, 1.12),
    coarse_width: int = 480,
    fine_width: int = 960,
    icon_dir: Optional[Path] = None,
) -> Optional[IconMatch]:
    """Locate an icon template on screen and return its best match in 0..1000 normalized coords."""
    icon_path = resolve_icon_path(icon, icon_dir=icon_dir)
    bufs = _prepare_screen_buffers(
        img_or_path, region=region, coarse_width=coarse_width, fine_width=fine_width
    )
    return _match_template_on_buffers(bufs, icon_path, threshold=threshold, scales=scales)


def find_any_icon(
    img_or_path: Union[str, Path, Image.Image],
    icons: Sequence[Union[str, Path]],
    *,
    threshold: float = 0.78,
    region: Optional[Tuple[int, int, int, int]] = None,
    scales: Sequence[float] = (1.0, 0.88, 1.12),
    coarse_width: int = 480,
    fine_width: int = 960,
    icon_dir: Optional[Path] = None,
    ignore_missing: bool = True,
) -> Optional[IconMatch]:
    """Scan multiple icon templates on a SINGLE frame without redundant screencap/resize."""
    resolved: List[Path] = []
    for ic in icons or ():
        if not ic:
            continue
        try:
            resolved.append(resolve_icon_path(ic, icon_dir=icon_dir))
        except FileNotFoundError:
            if not ignore_missing:
                raise
    if not resolved:
        return None
    bufs = _prepare_screen_buffers(
        img_or_path, region=region, coarse_width=coarse_width, fine_width=fine_width
    )
    for icon_path in resolved:
        hit = _match_template_on_buffers(bufs, icon_path, threshold=threshold, scales=scales)
        if hit is not None:
            return hit
    return None


def wait_icon(
    driver,
    icon: Union[str, Path],
    *,
    timeout: float = 8.0,
    poll: float = 0.5,
    threshold: float = 0.78,
    region: Optional[Tuple[int, int, int, int]] = None,
    scales: Sequence[float] = (1.0, 0.88, 1.12),
) -> Optional[IconMatch]:
    deadline = time.time() + max(0.0, timeout)
    first = True
    while True:
        img = driver.screencap(max_age_sec=0.45 if first else 0.0)
        first = False
        m = find_icon(img, icon, threshold=threshold, region=region, scales=scales)
        if m is not None:
            return m
        if time.time() >= deadline:
            return None
        time.sleep(poll)


def tap_icon(
    driver,
    icon: Union[str, Path],
    *,
    timeout: float = 5.0,
    poll: float = 0.5,
    wait_after: float = 0.8,
    threshold: float = 0.78,
    region: Optional[Tuple[int, int, int, int]] = None,
    scales: Sequence[float] = (1.0, 0.88, 1.12),
    offset: Tuple[int, int] = (0, 0),
) -> IconMatch:
    m = wait_icon(driver, icon, timeout=timeout, poll=poll, threshold=threshold, region=region, scales=scales)
    if m is None:
        raise LookupError(f"tap_icon 未在屏幕上找到图标模板: '{icon}' (threshold={threshold}, region={region})")
    tx = max(0, min(1000, m.cx + int(offset[0])))
    ty = max(0, min(1000, m.cy + int(offset[1])))
    driver.tap_norm(tx, ty)
    if wait_after > 0:
        time.sleep(wait_after)
    return m
