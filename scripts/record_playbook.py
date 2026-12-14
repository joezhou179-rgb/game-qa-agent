"""Human-Demonstrate-Once -> Pure Black-Box Playbook Recorder (tap_text / tap_icon).

How it works:
  1. Keeps a fresh pre-tap screenshot buffered in the background while you play/test normally on the phone.
  2. Listens to real finger taps/swipes via `adb shell getevent -lt` (auto-detects touchscreen + rotation).
  3. Translates EVERY tap into a device-independent, zero-source-code black-box step:
       - Text under finger  -> {"action": "tap_text", "text": "...", ("near": "..." if duplicated)}
       - Known icon nearby  -> {"action": "tap_icon", "icon": "close_x"}
       - Unseen icon/button -> auto-crops a clean icon template into assets/icons/ -> {"action": "tap_icon", ...}
  4. Press Ctrl+C when finished -> outputs a ready-to-run JSON rule in `rules/recorded_<name>.json`!

Usage:
  python scripts/record_playbook.py --name gem_fund_demo
  python run_agent.py --rule rules/recorded_gem_fund_demo.json --no-vlm
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from brain.icon_matcher import find_icon, get_icon_dir
from brain.local_ocr import LocalOcrEngine
from device.adb_driver import AdbDriver
from engine.project import ProjectError, add_project_arg, load_settings


def detect_touch_device(driver: AdbDriver) -> Tuple[str, int, int]:
    """Auto-detect Android touchscreen `/dev/input/eventX` and raw (max_x, max_y)."""
    proc = driver.run(["shell", "getevent", "-p"], timeout=10)
    cur_dev = ""
    has_direct = False
    max_x = 0
    max_y = 0
    best: Optional[Tuple[str, int, int]] = None

    def _flush():
        nonlocal best
        if cur_dev and max_x > 0 and max_y > 0:
            if has_direct or best is None:
                best = (cur_dev, max_x, max_y)

    for line in proc.stdout.splitlines():
        m_dev = re.match(r"add device \d+:\s+(\S+)", line.strip())
        if m_dev:
            _flush()
            cur_dev = m_dev.group(1)
            has_direct = False
            max_x = 0
            max_y = 0
            continue
        if "INPUT_PROP_DIRECT" in line:
            has_direct = True
        m_x = re.search(r"\b0035\b.*max\s+(\d+)", line)
        if m_x:
            max_x = int(m_x.group(1))
        m_y = re.search(r"\b0036\b.*max\s+(\d+)", line)
        if m_y:
            max_y = int(m_y.group(1))
    _flush()
    if best is None:
        raise RuntimeError("未检测到 Android 触控屏输入设备 (ABS_MT_POSITION_X/Y)")
    return best


def get_surface_orientation(driver: AdbDriver) -> int:
    """Return Android display SurfaceOrientation: 0=portrait, 1=landscape(90°), 2=180°, 3=270°."""
    proc = driver.run(["shell", "dumpsys", "input"], timeout=8, check=False)
    m = re.search(r"SurfaceOrientation:\s*(\d)", proc.stdout)
    if m:
        return int(m.group(1))
    proc2 = driver.run(["shell", "dumpsys", "display"], timeout=8, check=False)
    m2 = re.search(r"mCurrentOrientation=(\d)", proc2.stdout)
    return int(m2.group(1)) if m2 else 0


def raw_touch_to_norm(
    raw_x: int, raw_y: int, max_x: int, max_y: int, orientation: int
) -> Tuple[int, int]:
    """Map raw touchscreen coordinates to 0..1000 normalized screen coordinates for any orientation."""
    u = max(0.0, min(1.0, raw_x / float(max(1, max_x))))
    v = max(0.0, min(1.0, raw_y / float(max(1, max_y))))
    if orientation == 0:
        nx, ny = u, v
    elif orientation == 1:
        nx, ny = v, 1.0 - u
    elif orientation == 2:
        nx, ny = 1.0 - u, 1.0 - v
    else:  # 3 (270 deg)
        nx, ny = 1.0 - v, u
    return int(round(nx * 1000)), int(round(ny * 1000))


def translate_tap_to_blackbox_step(
    pre_img: Image.Image,
    nx: int,
    ny: int,
    step_idx: int,
    prefix: str,
    ocr: LocalOcrEngine,
    icon_dir: Optional[Path] = None,
) -> Dict:
    """Convert a human tap (nx, ny) on `pre_img` into a pure black-box tap_text / tap_icon step."""
    icon_dir = icon_dir or get_icon_dir()
    # 1. Check OCR text in a tight neighborhood around the finger tap
    raw_full = ocr.recognize_raw(pre_img)
    all_lines = ocr.find_all_lines(pre_img)
    rw_w = max(1, int(raw_full.get("width") or 1))
    rw_h = max(1, int(raw_full.get("height") or 1))
    angle_deg = float(raw_full.get("angle") or 0.0)
    from brain.local_ocr import _unrotate_box

    # Split each OCR line into tight word clusters (so '每日签到 超值礼包' splits into two buttons!)
    clusters = []
    for ln in raw_full.get("lines") or []:
        words = ln.get("words") or []
        if not words:
            continue
        cur = [words[0]]
        for wd in words[1:]:
            prev = cur[-1]
            gap = float(wd["x"]) - (float(prev["x"]) + float(prev["w"]))
            if gap > max(12.0, float(prev["h"]) * 1.15):
                clusters.append(cur)
                cur = [wd]
            else:
                cur.append(wd)
        clusters.append(cur)

    best_text = ""
    best_dist = 9999.0
    for grp in clusters:
        txt = "".join(str(w.get("t") or "") for w in grp).strip()
        clean = re.sub(r"[^\u4e00-\u9fffa-zA-Z0-9¥￥+]", "", txt)
        if not (2 <= len(clean) <= 12):
            continue
        bx1 = min(float(w["x"]) for w in grp)
        by1 = min(float(w["y"]) for w in grp)
        bx2 = max(float(w["x"]) + float(w["w"]) for w in grp)
        by2 = max(float(w["y"]) + float(w["h"]) for w in grp)
        bx1, by1, bx2, by2 = _unrotate_box(bx1, by1, bx2, by2, rw_w, rw_h, angle_deg)
        nx1, ny1 = bx1 * 1000.0 / rw_w, by1 * 1000.0 / rw_h
        nx2, ny2 = bx2 * 1000.0 / rw_w, by2 * 1000.0 / rw_h
        dx = max(nx1 - nx, 0.0, nx - nx2)
        dy = max(ny1 - ny, 0.0, ny - ny2)
        dist = (dx * dx + dy * dy) ** 0.5
        if dist <= 32 and dist < best_dist:
            best_dist = dist
            best_text = clean

    # Also try cropped 2x OCR right around tap if full-screen missed white-on-color text (e.g. '宝石基金', '月卡')
    roi = (max(0, nx - 90), max(0, ny - 55), min(1000, nx + 90), min(1000, ny + 55))
    if not best_text:
        bw, bh = pre_img.size
        rx1, ry1, rx2, ry2 = roi
        crop = pre_img.crop((int(rx1 * bw / 1000), int(ry1 * bh / 1000), int(rx2 * bw / 1000), int(ry2 * bh / 1000)))
        if crop.width > 16 and crop.height > 16:
            from brain.local_ocr import _extract_white_text_image
            up = crop.resize((crop.width * 2, crop.height * 2), Image.Resampling.BICUBIC)
            for cand_img in (_extract_white_text_image(up, threshold=215), up):
                c_lines = ocr.find_all_lines(cand_img)
                for cl in c_lines:
                    txt = re.sub(r"[^\u4e00-\u9fffa-zA-Z0-9¥￥+]", "", cl.text)
                    if 2 <= len(txt) <= 10:
                        best_text = txt
                        break
                if best_text:
                    break

    if best_text:
        txt = best_text
        if len(txt) >= 2:
            # Check if this text appears multiple times on screen (e.g. 6x '领取')
            dups = ocr.find_all_matches(pre_img, txt, _precomputed_raw=raw_full)
            step: Dict = {
                "action": "tap_text",
                "text": txt,
                "wait": 1.0,
                "capture": True,
                "perf": False,
                "screen": f"录制步{step_idx:02d}-{txt}",
                "reason": f"纯黑盒动态点击「{txt}」",
            }
            if len(dups) > 1:
                # Find a distinct anchor text on the same horizontal row (e.g. '200次' / 'x1200')
                row_anchors = [
                    ln for ln in all_lines
                    if abs(ln.cy - ny) <= 35 and abs(ln.cx - nx) >= 60 and txt not in ln.text and 2 <= len(ln.text) <= 12
                ]
                if row_anchors:
                    row_anchors.sort(key=lambda ln: abs(ln.cy - ny))
                    step["near"] = row_anchors[0].text
                    step["reason"] += f"（同行锚点：{row_anchors[0].text}）"
                else:
                    step["region"] = [max(0, nx - 120), max(0, ny - 80), min(1000, nx + 120), min(1000, ny + 80)]
            return step

    # 2. Check existing known icons in assets/icons/ near (nx, ny)
    icon_roi = (max(0, nx - 80), max(0, ny - 80), min(1000, nx + 80), min(1000, ny + 80))
    if icon_dir.exists():
        for icon_file in sorted(icon_dir.glob("*.png")):
            m = find_icon(pre_img, icon_file, threshold=0.78, region=icon_roi, scales=(1.0,))
            if m is not None and abs(m.cx - nx) <= 45 and abs(m.cy - ny) <= 45:
                return {
                    "action": "tap_icon",
                    "icon": icon_file.stem,
                    "wait": 1.0,
                    "capture": True,
                    "perf": False,
                    "screen": f"录制步{step_idx:02d}-图标({icon_file.stem})",
                    "reason": f"纯黑盒动态点击图标「{icon_file.stem}」",
                }

    # 3. Auto-crop a fresh icon template around the tap so it stays 100% black-box & coordinate-free!
    icon_dir.mkdir(parents=True, exist_ok=True)
    icon_name = f"rec_{prefix}_{step_idx:02d}"
    bw, bh = pre_img.size
    half_x, half_y = 22, 34  # ~52x73 px on 2400x1080
    x1 = max(0, int((nx - half_x) * bw / 1000))
    y1 = max(0, int((ny - half_y) * bh / 1000))
    x2 = min(bw, int((nx + half_x) * bw / 1000))
    y2 = min(bh, int((ny + half_y) * bh / 1000))
    pre_img.crop((x1, y1, x2, y2)).save(icon_dir / f"{icon_name}.png")
    return {
        "action": "tap_icon",
        "icon": icon_name,
        "threshold": 0.76,
        "wait": 1.0,
        "capture": True,
        "perf": False,
        "screen": f"录制步{step_idx:02d}-新图标({icon_name})",
        "reason": f"纯黑盒点击自动切片图标「{icon_name}」(原落点 {nx},{ny})",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="手点一遍自动录制 -> 纯黑盒 tap_text/tap_icon 规则生成器")
    ap.add_argument("--name", default="demo", help="规则名称后缀（生成到项目包 rules/recorded_<name>.json）")
    ap.add_argument("--config", default=str(ROOT / "config.json"), help="框架配置文件路径")
    add_project_arg(ap)
    ap.add_argument("--adb", default=None, help="adb.exe 路径")
    ap.add_argument("--serial", default=None, help="设备序列号")
    args = ap.parse_args()

    try:
        cfg, project = load_settings(Path(args.config), cli_project=args.project, required=True)
    except ProjectError as e:
        print(f"[错误] {e}", file=sys.stderr)
        return 1
    assert project is not None
    adb_cfg = cfg.get("adb", {})
    driver = AdbDriver(adb_path=args.adb or adb_cfg.get("adb_path"), serial=args.serial or adb_cfg.get("serial"))
    dev = driver.ensure_device()
    driver.keep_awake()
    pkg = driver.get_foreground_package() or adb_cfg.get("package", "")
    touch_dev, max_x, max_y = detect_touch_device(driver)
    ocr = LocalOcrEngine()

    # Background thread keeps a fresh pre-tap frame buffered so we capture UI BEFORE tap navigates away!
    frame_lock = threading.Lock()
    latest_frame: List[Optional[Image.Image]] = [driver.screencap()]
    stop_evt = threading.Event()

    def _frame_poller():
        while not stop_evt.is_set():
            try:
                img = driver.screencap()
                with frame_lock:
                    latest_frame[0] = img
            except Exception:
                pass
            stop_evt.wait(0.35)

    poller = threading.Thread(target=_frame_poller, daemon=True)
    poller.start()

    print(f"[Recorder] 设备: {dev.serial} ({dev.model}) | 触控节点: {touch_dev} ({max_x}x{max_y}) | 包名: {pkg}")
    print("[Recorder] 请直接在手机上按正常节奏点击测试流程，完成后按 Ctrl+C 保存纯黑盒脚本...\n")

    cmd = driver._base_cmd() + ["shell", "getevent", "-lt", touch_dev]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace")

    steps: List[Dict] = []
    cur_x: Optional[int] = None
    cur_y: Optional[int] = None
    down_x: Optional[int] = None
    down_y: Optional[int] = None
    last_step_ts = time.time()

    try:
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line = raw_line.strip()
            if "ABS_MT_POSITION_X" in line:
                cur_x = int(line.split()[-1], 16)
                if down_x is None:
                    down_x = cur_x
            elif "ABS_MT_POSITION_Y" in line:
                cur_y = int(line.split()[-1], 16)
                if down_y is None:
                    down_y = cur_y
            elif ("ABS_MT_TRACKING_ID" in line and "ffffffff" in line.lower()) or ("BTN_TOUCH" in line and "UP" in line):
                if down_x is not None and down_y is not None and cur_x is not None and cur_y is not None:
                    orient = get_surface_orientation(driver)
                    nx1, ny1 = raw_touch_to_norm(down_x, down_y, max_x, max_y, orient)
                    nx2, ny2 = raw_touch_to_norm(cur_x, cur_y, max_x, max_y, orient)
                    now = time.time()
                    if steps:
                        steps[-1]["wait"] = round(max(0.6, min(3.5, now - last_step_ts)), 1)
                    last_step_ts = now

                    dist = ((nx2 - nx1) ** 2 + (ny2 - ny1) ** 2) ** 0.5
                    step_idx = len(steps) + 1
                    if dist >= 80:
                        step = {
                            "action": "swipe",
                            "x": nx1, "y": ny1, "x2": nx2, "y2": ny2,
                            "wait": 1.0, "capture": True, "perf": False,
                            "screen": f"录制步{step_idx:02d}-滑动",
                            "reason": f"滑动 ({nx1},{ny1})→({nx2},{ny2})",
                        }
                    else:
                        with frame_lock:
                            pre_img = latest_frame[0].copy() if latest_frame[0] is not None else driver.screencap()
                        step = translate_tap_to_blackbox_step(pre_img, nx1, ny1, step_idx, args.name, ocr)

                    steps.append(step)
                    print(f"  + Step {step_idx:02d}: {step['action']} | {step.get('text') or step.get('icon') or ''} | {step['reason']}")

                down_x = down_y = cur_x = cur_y = None
    except KeyboardInterrupt:
        print("\n[Recorder] 收到停止信号，正在生成纯黑盒回放规则...")
    finally:
        stop_evt.set()
        try:
            proc.terminate()
        except Exception:
            pass
        ocr.close()

    if not steps:
        print("[Recorder] 未录到任何操作，未生成文件。")
        return 0

    project.rules_dir.mkdir(parents=True, exist_ok=True)
    out_path = project.rules_dir / f"recorded_{args.name}.json"
    rule = {
        "name": f"录制回放规则：{args.name}",
        "description": f"于 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} 通过真机手点自动录制生成的纯黑盒规则（tap_text / tap_icon）。",
        "package": pkg,
        "stages": [
            {
                "id": "recorded_flow",
                "name": f"纯黑盒回放({args.name})",
                "before_hooks": [],
                "steps": steps,
            }
        ],
    }
    out_path.write_text(json.dumps(rule, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Recorder] 已保存 {len(steps)} 步纯黑盒规则 -> {out_path}")
    print(f"[Recorder] 立即回放命令: python run_agent.py --rule \"{out_path}\" --no-vlm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
