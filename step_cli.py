"""Zero-API-Key step-by-step bridge so any multimodal chat agent can drive game-qa-agent directly."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image

from brain.grid_overlay import analyze_pixel_health, draw_click_marker, draw_coordinate_grid
from device.adb_driver import AdbDriver
from device.logcat_watcher import DEFAULT_P0_PATTERNS, DEFAULT_P1_PATTERNS
from engine.project import ProjectError, add_project_arg, get_runs_dir, load_settings
from report.html_reporter import render_html_report

ROOT = Path(__file__).resolve().parent


def _load_adb(cfg: Dict[str, Any]) -> AdbDriver:
    adb_cfg = cfg.get("adb", {})
    driver = AdbDriver(adb_path=adb_cfg.get("adb_path"), serial=adb_cfg.get("serial"))
    driver.ensure_device()
    return driver


def _grab_game_log_errors(driver: AdbDriver, package: str, clear_after: bool = True) -> List[Dict[str, str]]:
    """Dump recent PID-filtered game error/exception lines from logcat."""
    pid = ""
    if package:
        p = driver.run(["shell", "pidof", "-s", package], timeout=5, check=False)
        toks = (p.stdout or "").strip().split()
        if p.returncode == 0 and toks and toks[0].isdigit():
            pid = toks[0]
    cmd = ["logcat", "-d", "-v", "brief"]
    if pid:
        cmd.extend(["--pid", pid])
    else:
        cmd.extend(["-t", "200"])
    proc = driver.run(cmd, timeout=8, check=False)
    if clear_after:
        driver.run(["logcat", "-c"], timeout=5, check=False)
    if proc.returncode != 0:
        return []

    found: List[Dict[str, str]] = []
    for raw in (proc.stdout or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(("I/", "D/", "V/")) and not any(
            k in line for k in ("Exception", "FATAL", "ANR in", "NetWorkError")
        ):
            continue
        matched = None
        for cat, pat in DEFAULT_P0_PATTERNS:
            if pat.search(line):
                matched = ("P0", cat)
                break
        if not matched:
            for cat, pat in DEFAULT_P1_PATTERNS:
                if pat.search(line):
                    matched = ("P1", cat)
                    break
        if matched:
            found.append({"severity": matched[0], "category": matched[1], "line": line})
    return found


def _capture_state(driver: AdbDriver, run_dir: Path, step_no: int, prev_img_path: Path | None, package: str) -> Dict[str, Any]:
    img_dir = run_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    raw_rel = f"images/step_{step_no:02d}_raw.png"
    grid_rel = f"images/step_{step_no:02d}_grid.png"
    raw_path = run_dir / raw_rel
    grid_path = run_dir / grid_rel

    raw_img = driver.screencap(save_path=raw_path)
    grid_img = draw_coordinate_grid(raw_img, max_dim=1280)
    grid_img.save(grid_path, format="PNG")

    prev_img = Image.open(prev_img_path).convert("RGB") if (prev_img_path and prev_img_path.exists()) else None
    px = analyze_pixel_health(raw_img, prev_img=prev_img)
    mem_mb = driver.sample_memory_mb(package)
    log_errs = _grab_game_log_errors(driver, package, clear_after=True)

    return {
        "step": step_no,
        "raw_rel": raw_rel,
        "grid_rel": grid_rel,
        "raw_abs": str(raw_path),
        "grid_abs": str(grid_path),
        "width": raw_img.width,
        "height": raw_img.height,
        "mean_luma": px.mean_luma,
        "magenta_ratio": px.magenta_ratio,
        "diff_mad": px.diff_mad,
        "pixel_issues": px.issues,
        "memory_mb": mem_mb,
        "log_errors": log_errs,
    }


def _record_step(state: Dict[str, Any], cur: Dict[str, Any], screen: str, obs: str, action_summary: str, ann_rel: str, vlm_issues: List[dict]) -> None:
    step_no = cur["step"]
    history = state.setdefault("history", [])
    history.append(f"Step {step_no} [{screen}]: {action_summary}")
    repro = list(history[-10:])

    step_issues: List[dict] = []
    for pi in cur.get("pixel_issues") or []:
        step_issues.append(pi)
    log_errs = cur.get("log_errors") or []
    if log_errs:
        top_sev = "P0" if any(e["severity"] == "P0" for e in log_errs) else "P1"
        step_issues.append(
            {
                "severity": top_sev,
                "source": "logcat",
                "category": log_errs[0]["category"],
                "title": f"捕获 {len(log_errs)} 条进程运行错误 ({log_errs[0]['category']})",
                "description": log_errs[0]["line"][:240],
                "log_snippet": [f"[{e['severity']}][{e['category']}] {e['line']}" for e in log_errs[:15]],
            }
        )
    for vi in vlm_issues:
        step_issues.append(
            {
                "severity": vi.get("severity", "P2"),
                "source": "vlm",
                "category": vi.get("category", "ModelRender"),
                "title": vi.get("title", "视觉异常"),
                "description": vi.get("description", ""),
            }
        )

    for it in step_issues:
        state["issues"].append(
            {
                **it,
                "step": step_no,
                "screen_name": screen,
                "image_rel": ann_rel,
                "repro_steps": repro,
            }
        )

    if cur.get("memory_mb") is not None:
        state["memory_samples"].append({"step": step_no, "pss_mb": cur["memory_mb"]})

    state["steps"].append(
        {
            "step": step_no,
            "screen_name": screen,
            "action_summary": action_summary,
            "observation": obs,
            "raw_rel": cur["raw_rel"],
            "annotated_rel": ann_rel,
            "diff_mad": cur["diff_mad"],
            "memory_mb": cur["memory_mb"],
            "issue_count": len(step_issues),
        }
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init")
    p_init.add_argument("--goal", required=True)
    p_init.add_argument("--config", default=str(ROOT / "config.json"))
    add_project_arg(p_init)

    p_act = sub.add_parser("act")
    p_act.add_argument("--config", default=str(ROOT / "config.json"))
    add_project_arg(p_act)
    p_act.add_argument("--run", required=True)
    p_act.add_argument("--action", choices=["tap", "swipe", "back", "wait"], required=True)
    p_act.add_argument("--x", type=int, default=0)
    p_act.add_argument("--y", type=int, default=0)
    p_act.add_argument("--x2", type=int, default=0)
    p_act.add_argument("--y2", type=int, default=0)
    p_act.add_argument("--wait", type=float, default=1.8)
    p_act.add_argument("--screen", required=True)
    p_act.add_argument("--obs", default="")
    p_act.add_argument("--reason", default="")
    p_act.add_argument("--issues", default="[]")
    p_act.add_argument("--issue", action="append", default=[], help="Format: SEV|CAT|TITLE|DESC")

    p_fin = sub.add_parser("finish")
    p_fin.add_argument("--run", required=True)
    p_fin.add_argument("--screen", required=True)
    p_fin.add_argument("--obs", default="")
    p_fin.add_argument("--issues", default="[]")
    p_fin.add_argument("--issue", action="append", default=[], help="Format: SEV|CAT|TITLE|DESC")

    args = parser.parse_args()

    if args.cmd == "init":
        try:
            cfg, _project = load_settings(Path(args.config), cli_project=args.project, required=True)
        except ProjectError as e:
            print(f"[错误] {e}", file=sys.stderr)
            return 1
        driver = _load_adb(cfg)
        dev = driver.ensure_device()
        pkg = cfg.get("adb", {}).get("package") or driver.get_foreground_package()
        driver.run(["logcat", "-c"], timeout=5, check=False)

        run_id = datetime.now().strftime("live_%Y%m%d_%H%M%S")
        run_dir = get_runs_dir(cfg) / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        cur = _capture_state(driver, run_dir, step_no=1, prev_img_path=None, package=pkg)

        state = {
            "run_id": run_id,
            "run_dir": str(run_dir),
            "t_start": time.time(),
            "meta": {
                "goal": args.goal,
                "device_serial": dev.serial,
                "device_model": dev.model,
                "package": pkg,
                "model": "Antigravity 多模态视觉大脑（零 API Key 模式）",
                "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "duration_sec": 0,
            },
            "memory_samples": [],
            "steps": [],
            "issues": [],
            "history": [],
            "current": cur,
        }
        (run_dir / "state.json").write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"run_dir": str(run_dir), "package": pkg, "current": cur}, ensure_ascii=False, indent=2))
        return 0

    run_dir = Path(args.run)
    state_path = run_dir / "state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    cur = state["current"]
    vlm_issues = json.loads(args.issues) if args.issues else []
    for raw_i in getattr(args, "issue", []) or []:
        parts = raw_i.split("|", 3)
        if len(parts) == 4:
            vlm_issues.append({"severity": parts[0], "category": parts[1], "title": parts[2], "description": parts[3]})

    if args.cmd == "act":
        try:
            cfg, _project = load_settings(Path(args.config), cli_project=args.project, required=True)
        except ProjectError as e:
            print(f"[错误] {e}", file=sys.stderr)
            return 1
        driver = _load_adb(cfg)
        pkg = state["meta"]["package"]
        raw_img = Image.open(run_dir / cur["raw_rel"]).convert("RGB")
        ann_rel = f"images/step_{cur['step']:02d}_annotated.png"

        if args.action == "tap":
            draw_click_marker(raw_img, args.x, args.y, label=f"#{cur['step']} TAP").save(run_dir / ann_rel, format="PNG")
            action_summary = f"TAP ({args.x}, {args.y}) · {args.reason}"
            _record_step(state, cur, args.screen, args.obs, action_summary, ann_rel, vlm_issues)
            driver.tap_norm(args.x, args.y)
            time.sleep(args.wait)
        elif args.action == "swipe":
            draw_click_marker(raw_img, args.x, args.y, args.x2, args.y2, label=f"#{cur['step']} SWIPE").save(run_dir / ann_rel, format="PNG")
            action_summary = f"SWIPE ({args.x},{args.y})→({args.x2},{args.y2}) · {args.reason}"
            _record_step(state, cur, args.screen, args.obs, action_summary, ann_rel, vlm_issues)
            driver.swipe_norm(args.x, args.y, args.x2, args.y2)
            time.sleep(args.wait)
        elif args.action == "back":
            raw_img.save(run_dir / ann_rel, format="PNG")
            action_summary = f"BACK · {args.reason}"
            _record_step(state, cur, args.screen, args.obs, action_summary, ann_rel, vlm_issues)
            driver.press_back()
            time.sleep(args.wait)
        else:
            raw_img.save(run_dir / ann_rel, format="PNG")
            action_summary = f"WAIT · {args.reason}"
            _record_step(state, cur, args.screen, args.obs, action_summary, ann_rel, vlm_issues)
            time.sleep(args.wait)

        nxt = _capture_state(driver, run_dir, step_no=cur["step"] + 1, prev_img_path=run_dir / cur["raw_rel"], package=pkg)
        state["current"] = nxt
        state["meta"]["duration_sec"] = round(time.time() - state["t_start"], 1)
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"current": nxt, "total_issues_so_far": len(state["issues"])}, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "finish":
        ann_rel = cur["raw_rel"]
        _record_step(state, cur, args.screen, args.obs, "DONE · 完成巡检并汇总终审报告", ann_rel, vlm_issues)
        state["meta"]["duration_sec"] = round(time.time() - state["t_start"], 1)
        (run_dir / "summary.json").write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        report_path = render_html_report(state, run_dir / "report.html")
        share_path = render_html_report(state, run_dir / "report_share.html", embed_images=True)
        print(json.dumps({"report_html": str(report_path), "report_share_html": str(share_path), "steps": len(state["steps"]), "issues": len(state["issues"])}, ensure_ascii=False, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
