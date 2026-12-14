"""Two-pass video motion & visual QA auditor (1 overview contact sheet -> targeted HD frame audit).

Why this beats naive frame-by-frame VLM auditing AND pure UI-tree bots:
  1. Catches transient defects invisible to static screenshots: black/white flicker frames,
     0.3s error toasts, animation model clipping, shader corruption, layout explosion during transitions.
  2. Ultra-low token cost: extracts up to 24 evenly spaced frames via local ffmpeg, runs FREE local
     pixel-health sentinels across every frame, stitches ONE labeled contact sheet for Pass-1 VLM scan,
     and only sends flagged timestamps (<= max_zoom_frames) for Pass-2 high-res VLM confirmation.
  3. Zero extra pip dependencies: uses standard library + Pillow + local ffmpeg.
"""

from __future__ import annotations

import math
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont

from brain.grid_overlay import analyze_pixel_health, image_to_jpeg_bytes
from brain.visual_auditor import VisualAuditor
from device.fast_capture import _find_bin


VIDEO_OVERVIEW_SYSTEM_PROMPT = """你是一名极其严谨、反误报的资深手游动效与视觉质检专家。
你将收到一张按时间顺序拼接的游戏录屏**多宫格总览图**（每格左上角标注了 `#序号 秒数`，如 `#05 2.0s`）。

你的任务是执行【第一阶段快速巡检】：
1. 用一句话概括整段录屏里发生的界面流转或动画过程（`timeline_summary`）。
2. 找出**明确疑似存在视觉/动效缺陷**的帧序号（`suspect_frames`，最多挑出最可疑的 4 帧，供第二阶段高清原图复核）：
   - 画面突然黑屏/白屏/闪屏/花屏/洋红缺失材质；
   - 3D 模型在动作或镜头切换瞬间出现明显穿模、裁切出框、消失或闪烁；
   - UI 弹窗/文字在过渡动画中明显重叠、错位、空白占位图、异常报错弹窗一闪而过；
   - 明显长时间画面卡死不动（非正常等待加载场景）。

严格反误报原则：
- 正常的转场淡入淡出、场景切换加载图、测试包角落版本号/FPS 水印、正常按钮高亮动效，**不要误报**。
- 如果所有帧都正常流畅无明显视觉异常，请返回 `"passed": true, "suspect_frames": [], "motion_issues": []`。

必须严格输出 JSON：
{
  "passed": true,
  "timeline_summary": "一句话概括整段视频流转",
  "suspect_frames": [
    {
      "frame_index": 5,
      "category": "BlackFlash | ModelRender | UILayout | PopupFlash | Freeze | Other",
      "reason": "简述为何需要高清复核（20字以内）"
    }
  ],
  "motion_issues": [
    {
      "severity": "P1 或 P2",
      "category": "BlackFlash | Freeze | AnimationGlitch | Other",
      "frame_index": 5,
      "title": "简短动效异常标题（15字以内）",
      "description": "跨帧对比看到的明确动效缺陷",
      "confidence": "high 或 medium"
    }
  ]
}
"""


@dataclass
class ExtractedFrame:
    index: int  # 1-based
    timestamp_sec: float
    path: Path
    image: Image.Image


@dataclass
class VideoAuditResult:
    video_path: str
    duration_sec: float
    frame_count: int
    overview_path: str
    timeline_summary: str
    passed: bool
    pixel_flagged_indices: List[int] = field(default_factory=list)
    vlm_suspect_indices: List[int] = field(default_factory=list)
    zoomed_frames: List[Dict[str, Any]] = field(default_factory=list)
    issues: List[Dict[str, Any]] = field(default_factory=list)
    elapsed_sec: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "video_path": self.video_path,
            "duration_sec": round(self.duration_sec, 2),
            "frame_count": self.frame_count,
            "overview_path": self.overview_path,
            "timeline_summary": self.timeline_summary,
            "passed": self.passed,
            "pixel_flagged_indices": list(self.pixel_flagged_indices),
            "vlm_suspect_indices": list(self.vlm_suspect_indices),
            "zoomed_frames": list(self.zoomed_frames),
            "issues": list(self.issues),
            "elapsed_sec": round(self.elapsed_sec, 2),
        }


def probe_video_duration(video_path: Path) -> float:
    """Return video duration in seconds via ffprobe (falls back to 0.0 if unavailable)."""
    ffprobe = _find_bin("ffprobe")
    if not ffprobe:
        return 0.0
    try:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=10,
            errors="replace",
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return max(0.0, float(proc.stdout.strip().splitlines()[0]))
    except Exception:
        pass
    return 0.0


def extract_video_frames(
    video_path: Path,
    out_dir: Path,
    *,
    max_frames: int = 24,
    fps: Optional[float] = None,
) -> Tuple[List[ExtractedFrame], float]:
    """Extract evenly spaced PNG frames from `video_path` using local ffmpeg."""
    ffmpeg = _find_bin("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("未找到 ffmpeg，无法执行视频抽帧审片。请安装 ffmpeg 并确保在 PATH 或 WinGet 目录中。")
    if not video_path.exists():
        raise FileNotFoundError(f"视频文件不存在: {video_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    duration = probe_video_duration(video_path)
    cap_frames = max(2, min(48, int(max_frames)))

    if fps is not None and fps > 0:
        eff_fps = float(fps)
    elif duration > 0.2:
        # Evenly sample up to `cap_frames` across the entire clip (capped at 4 fps for short clips)
        eff_fps = min(4.0, max(0.25, cap_frames / duration))
    else:
        eff_fps = 2.0

    pattern = str(out_dir / "frame_%03d.png")
    cmd = [
        ffmpeg,
        "-nostdin",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"fps={eff_fps:.4f}",
        "-frames:v",
        str(cap_frames),
        pattern,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg 抽帧失败: {(proc.stderr or proc.stdout).strip()[:300]}")

    files = sorted(out_dir.glob("frame_*.png"))
    if not files:
        raise RuntimeError(f"ffmpeg 未抽出任何帧: {video_path}")

    frames: List[ExtractedFrame] = []
    for idx, fp in enumerate(files, start=1):
        ts = (idx - 1) / eff_fps if eff_fps > 0 else 0.0
        img = Image.open(fp).convert("RGB")
        frames.append(ExtractedFrame(index=idx, timestamp_sec=round(ts, 2), path=fp, image=img))

    if duration <= 0.0 and len(frames) > 1:
        duration = frames[-1].timestamp_sec
    return frames, duration


def build_contact_sheet(
    frames: Sequence[ExtractedFrame],
    *,
    cols: Optional[int] = None,
    cell_max_w: int = 420,
    pad: int = 8,
) -> Image.Image:
    """Stitch extracted frames into ONE labeled overview grid image for low-token Pass-1 VLM scan."""
    if not frames:
        raise ValueError("build_contact_sheet 需要至少 1 帧")

    sample_w, sample_h = frames[0].image.size
    is_landscape = sample_w >= sample_h
    if cols is None:
        if len(frames) <= 4:
            cols = len(frames)
        elif is_landscape:
            cols = 4
        else:
            cols = 6
    cols = max(1, min(cols, len(frames)))
    rows = int(math.ceil(len(frames) / float(cols)))

    scale = min(1.0, cell_max_w / float(max(1, sample_w)))
    cw = max(120, int(round(sample_w * scale)))
    ch = max(80, int(round(sample_h * scale)))

    sheet_w = cols * cw + (cols + 1) * pad
    sheet_h = rows * ch + (rows + 1) * pad
    sheet = Image.new("RGB", (sheet_w, sheet_h), color=(18, 20, 24))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()

    for idx, fr in enumerate(frames):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (cw + pad)
        y0 = pad + r * (ch + pad)
        thumb = fr.image.resize((cw, ch), Image.Resampling.BILINEAR)
        sheet.paste(thumb, (x0, y0))

        # High-contrast timestamp badge in top-left corner of each tile
        label = f"#{fr.index:02d} {fr.timestamp_sec:.1f}s"
        badge_w = min(cw, 10 + len(label) * 7)
        badge_h = 18
        draw.rectangle([x0, y0, x0 + badge_w, y0 + badge_h], fill=(0, 0, 0))
        draw.text((x0 + 5, y0 + 4), label, fill=(255, 235, 90), font=font)

    return sheet


def audit_video_two_pass(
    video_path: Path,
    auditor: VisualAuditor,
    work_dir: Path,
    *,
    max_frames: int = 24,
    fps: Optional[float] = None,
    max_zoom_frames: int = 4,
    focus: str = "",
) -> VideoAuditResult:
    """Run two-pass QA audit on a gameplay/UI video clip.

    Pass 0 (Free): Local pixel-health sentinel on every extracted frame (black screen / magenta).
    Pass 1 (1 VLM call): Overview contact sheet scan via `auditor.client` to find suspect frames.
    Pass 2 (<= max_zoom_frames VLM calls): Full-res single-frame confirmation on flagged frames.
    """
    t0 = time.time()
    work_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = work_dir / "frames"
    frames, duration = extract_video_frames(video_path, frames_dir, max_frames=max_frames, fps=fps)

    # Build and save Pass-1 overview contact sheet
    overview_img = build_contact_sheet(frames)
    overview_path = work_dir / "overview_grid.png"
    overview_img.save(overview_path, format="PNG", compress_level=1)

    issues: List[Dict[str, Any]] = []
    pixel_flagged: List[int] = []
    prev_img: Optional[Image.Image] = None
    for fr in frames:
        px = analyze_pixel_health(fr.image, prev_img=prev_img)
        prev_img = fr.image
        if px.issues:
            pixel_flagged.append(fr.index)
            for pi in px.issues:
                issues.append(
                    {
                        **pi,
                        "frame_index": fr.index,
                        "timestamp_sec": fr.timestamp_sec,
                        "frame_path": str(fr.path),
                    }
                )

    vlm_suspects: List[Tuple[int, str]] = []
    timeline_summary = ""

    # Pass 1: Single VLM call on stitched contact sheet
    if auditor.client is not None and auditor.client.is_configured():
        grid_jpeg = image_to_jpeg_bytes(overview_img, max_dim=1920, quality=85)
        focus_hint = (focus or auditor.custom_focus or "").strip()
        extra = f"\n本次专项关注点：{focus_hint}" if focus_hint else ""
        user_prompt = (
            f"视频文件：{video_path.name}，总时长约 {duration:.1f}s，共抽取 {len(frames)} 帧并按序拼成下方总览网格。"
            f"{extra}\n请先概括整段画面流转，并标出最需要高清单帧复核的疑似异常帧序号（最多 {max_zoom_frames} 帧），严格输出 JSON。"
        )
        p1 = auditor.client.generate_json(
            system_prompt=VIDEO_OVERVIEW_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            images_jpeg=[grid_jpeg],
            temperature=0.1,
        )
        timeline_summary = str(p1.get("timeline_summary") or "").strip()

        seen_idx: set[int] = set()
        for item in p1.get("suspect_frames") or []:
            if not isinstance(item, dict):
                continue
            try:
                fidx = int(item.get("frame_index"))
            except (TypeError, ValueError):
                continue
            if 1 <= fidx <= len(frames) and fidx not in seen_idx:
                seen_idx.add(fidx)
                vlm_suspects.append((fidx, str(item.get("reason") or "").strip()))

        for mi in p1.get("motion_issues") or []:
            if not isinstance(mi, dict):
                continue
            try:
                fidx = int(mi.get("frame_index") or 1)
            except (TypeError, ValueError):
                fidx = 1
            fidx = max(1, min(len(frames), fidx))
            fr = frames[fidx - 1]
            sev = str(mi.get("severity") or "P2").upper()
            if sev not in ("P0", "P1", "P2"):
                sev = "P2"
            issues.append(
                {
                    "severity": sev,
                    "source": "vlm_video_pass1",
                    "category": str(mi.get("category") or "AnimationGlitch"),
                    "title": str(mi.get("title") or "录屏跨帧动效异常").strip(),
                    "description": str(mi.get("description") or "").strip(),
                    "confidence": str(mi.get("confidence") or "medium").lower(),
                    "frame_index": fr.index,
                    "timestamp_sec": fr.timestamp_sec,
                    "frame_path": str(fr.path),
                }
            )

    # Pass 2: High-res confirmation ONLY on flagged timestamps (VLM suspects first, then pixel flags)
    zoom_queue: List[Tuple[int, str]] = []
    queued: set[int] = set()
    for fidx, reason in vlm_suspects:
        if fidx not in queued and len(zoom_queue) < max(0, int(max_zoom_frames)):
            queued.add(fidx)
            zoom_queue.append((fidx, reason or "Pass-1 总览图标记疑似异常"))
    for fidx in pixel_flagged:
        if fidx not in queued and len(zoom_queue) < max(0, int(max_zoom_frames)):
            queued.add(fidx)
            zoom_queue.append((fidx, "本地像素哨兵标记疑似黑屏/洋红异常"))

    zoomed_frames: List[Dict[str, Any]] = []
    if auditor.client is not None and auditor.client.is_configured():
        for fidx, reason in zoom_queue:
            fr = frames[fidx - 1]
            detail = auditor.run_vlm_audit_detail(
                raw_img=fr.image,
                screen_name=f"{video_path.name} #{fr.index:02d} ({fr.timestamp_sec:.1f}s)",
                extra_hint=f"视频第二阶段高清单帧复核，初筛疑点：{reason}" + (f"；整段流转：{timeline_summary}" if timeline_summary else ""),
            )
            zoomed_frames.append(
                {
                    "frame_index": fr.index,
                    "timestamp_sec": fr.timestamp_sec,
                    "reason": reason,
                    "frame_path": str(fr.path),
                    "passed": detail["passed"],
                    "screen_summary": detail["screen_summary"],
                    "issue_count": len(detail["issues"]),
                }
            )
            for it in detail["issues"]:
                issues.append(
                    {
                        **it,
                        "source": "vlm_video_pass2",
                        "frame_index": fr.index,
                        "timestamp_sec": fr.timestamp_sec,
                        "frame_path": str(fr.path),
                    }
                )

    return VideoAuditResult(
        video_path=str(video_path),
        duration_sec=duration,
        frame_count=len(frames),
        overview_path=str(overview_path),
        timeline_summary=timeline_summary or f"已抽取 {len(frames)} 帧并完成本地像素哨兵扫描",
        passed=(len(issues) == 0),
        pixel_flagged_indices=pixel_flagged,
        vlm_suspect_indices=[idx for idx, _ in vlm_suspects],
        zoomed_frames=zoomed_frames,
        issues=issues,
        elapsed_sec=time.time() - t0,
    )
