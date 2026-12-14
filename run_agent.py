"""Autonomous Mobile Game QA Agent (Human-on-the-Loop).

Usage:
  1. Probe ADB & generate sample final-review dashboard (no API key required):
     python run_agent.py --probe

  2. Autonomous zero-intervention exploration + visual/log auditing:
     set GEMINI_API_KEY=your_key
     python run_agent.py --goal "探索主城、图鉴和活动中心，检查模型与UI异常" --steps 15

  3. Offline batch visual audit on any screenshot folder (no phone required):
     python run_agent.py --audit-dir "D:/my_screenshots" --focus "重点检查3D模型裁切和穿模"
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

from brain.gemini_client import GeminiClient, VisionApiError
from brain.grid_overlay import draw_click_marker
from brain.video_auditor import audit_video_two_pass
from brain.vision_agent import VALID_VISION_MODES, VisionNavigator, normalize_vision_mode
from brain.visual_auditor import VisualAuditor
from device.adb_driver import AdbDriver, AdbError
from device.logcat_watcher import LogcatWatcher
from engine.hooks import HookError
from engine.issue_baseline import classify_issues_against_baseline, save_issues_to_baseline
from engine.playbook_runner import inspect_playbook_dry_run, run_playbook
from engine.project import ProjectError, add_project_arg, get_runs_dir, load_settings, resolve_rule_path
from engine.recovery import StuckOscillationDetector, build_blackbox_screen_signature
from engine.triage import generate_triage_report
from report.html_reporter import render_html_report


ROOT = Path(__file__).resolve().parent


def build_client(cfg: Dict[str, Any], args: argparse.Namespace) -> GeminiClient:
    vlm = cfg.get("vlm", {})
    return GeminiClient(
        api_key=args.api_key or vlm.get("api_key", ""),
        model=args.model or vlm.get("model", "gemini-2.5-flash"),
        provider=vlm.get("provider", "gemini"),
        base_url=vlm.get("base_url", ""),
        proxy=args.proxy or vlm.get("proxy", ""),
        timeout=float(vlm.get("timeout", 60)),
        task="vision",
    )


def _resolve_baseline_path(cfg: Dict[str, Any], args: argparse.Namespace) -> Optional[Path]:
    cli_b = str(getattr(args, "baseline", "") or "").strip()
    if cli_b:
        return Path(cli_b)
    proj = cfg.get("_project")
    return proj.baseline_file if proj is not None else None


def _resolve_adb_port(cfg: Dict[str, Any], args: argparse.Namespace) -> Optional[int]:
    cli_port = int(getattr(args, "adb_port", 0) or 0)
    if cli_port > 0:
        return cli_port
    cfg_port = cfg.get("adb", {}).get("adb_port")
    return int(cfg_port) if cfg_port else None


def run_probe_mode(cfg: Dict[str, Any], args: argparse.Namespace) -> Path:
    """Zero-API-key health check: verify ADB, capture 1 frame, run pixel & logcat sentinels, output HTML."""
    adb_cfg = cfg.get("adb", {})
    driver = AdbDriver(
        adb_path=args.adb or adb_cfg.get("adb_path"),
        serial=args.serial or adb_cfg.get("serial"),
        adb_port=_resolve_adb_port(cfg, args),
    )
    dev = driver.ensure_device()
    pkg = args.package or adb_cfg.get("package") or driver.get_foreground_package()
    driver.refresh_target_display_id(pkg)

    run_id = datetime.now().strftime("probe_%Y%m%d_%H%M%S")
    run_dir = get_runs_dir(cfg) / run_id
    img_dir = run_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    log_cfg = cfg.get("logcat", {})
    watcher = LogcatWatcher(
        driver,
        package=pkg,
        extra_error_keywords=log_cfg.get("extra_error_keywords"),
        ignore_keywords=log_cfg.get("ignore_keywords"),
        protocol_send_patterns=log_cfg.get("protocol_send_patterns"),
        protocol_error_patterns=log_cfg.get("protocol_error_patterns"),
        protocol_ignore_cmds=log_cfg.get("protocol_ignore_cmds"),
        identity_patterns=log_cfg.get("identity_patterns"),
    )
    watcher.scan_buffered_identity()
    watcher.start(clear_buffer=False)
    t0 = time.time()

    ident = watcher.snapshot_identity()
    ident_str = " | ".join(f"{k}={v}" for k, v in ident.items()) if ident else "未捕获"
    print(f"[Probe] 已连接设备: {dev.serial} ({dev.model}) | 前台包名: {pkg or '未知'} | 登录身份: {ident_str}")
    raw_path = img_dir / "step_01_raw.png"
    raw_img = driver.screencap(save_path=raw_path)
    mem_mb = watcher.sample_memory(step=1)
    time.sleep(1.5)
    t1 = time.time()

    auditor = VisualAuditor(client=None)
    pixel_health = auditor.run_pixel_checks(raw_img)
    log_events = watcher.slice_events(t0, t1)
    watcher.stop()

    issues: List[Dict[str, Any]] = []
    for pi in pixel_health.issues:
        issues.append(
            {
                **pi,
                "step": 1,
                "screen_name": "当前前台画面",
                "image_rel": "images/step_01_raw.png",
                "repro_steps": ["连接设备并抓取当前前台画面"],
            }
        )
    if log_events:
        top_sev = "P0" if any(e.severity == "P0" for e in log_events) else "P1"
        issues.append(
            {
                "severity": top_sev,
                "source": "logcat",
                "category": log_events[0].category,
                "title": f"后台日志捕获 {len(log_events)} 条异常",
                "description": log_events[0].line[:220],
                "step": 1,
                "screen_name": "当前前台画面",
                "image_rel": "images/step_01_raw.png",
                "repro_steps": ["连接设备并监听 1.5s 实时日志"],
                "log_snippet": [f"[{e.severity}][{e.category}] {e.line}" for e in log_events[:15]],
            }
        )

    project = cfg.get("_project")
    new_iss, known_iss, bdiff = classify_issues_against_baseline(issues, baseline_path=_resolve_baseline_path(cfg, args))
    issues = new_iss + known_iss

    run_data = {
        "run_id": run_id,
        "meta": {
            "goal": "本机联调体检（零 API Key 验证 ADB + 像素哨兵 + 日志监控 + 终审台）",
            "device_serial": dev.serial,
            "device_model": dev.model,
            "package": pkg,
            "session_identity": watcher.snapshot_identity(),
            "model": "仅本地硬哨兵（Probe 模式）",
            "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "duration_sec": round(t1 - t0, 1),
        },
        "baseline_diff": bdiff,
        "memory_samples": [{"step": m.step, "pss_mb": m.pss_mb} for m in watcher.memory_samples()],
        "steps": [
            {
                "step": 1,
                "screen_name": "当前前台画面",
                "action_summary": f"截图 {raw_img.width}x{raw_img.height}（亮度 {pixel_health.mean_luma}）",
                "observation": f"洋红占比 {pixel_health.magenta_ratio*100:.2f}% | 内存 {mem_mb or '-'} MB",
                "raw_rel": "images/step_01_raw.png",
                "annotated_rel": "images/step_01_raw.png",
                "diff_mad": None,
                "memory_mb": mem_mb,
                "issue_count": len(issues),
            }
        ],
        "issues": issues,
    }
    (run_dir / "summary.json").write_text(json.dumps(run_data, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path = render_html_report(run_data, run_dir / "report.html")
    share_path = render_html_report(run_data, run_dir / "report_share.html", embed_images=True)
    print(f"[Probe] 截图分辨率: {raw_img.width}x{raw_img.height} | 亮度: {pixel_health.mean_luma} | PSS 内存: {mem_mb} MB | 捕获异常: {len(issues)}")
    print(f"[Probe] 终审报告已生成: {report_path}")
    print(f"[Probe] 单文件分享版:   {share_path}")
    return report_path


def run_audit_dir_mode(cfg: Dict[str, Any], args: argparse.Namespace) -> Path:
    """Offline batch visual QA over any folder of PNG/JPG screenshots."""
    src_dir = Path(args.audit_dir)
    if not src_dir.exists() or not src_dir.is_dir():
        raise FileNotFoundError(f"截图目录不存在: {src_dir}")

    imgs = sorted(
        [p for p in src_dir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")]
    )
    if not imgs:
        raise FileNotFoundError(f"目录中没有可检查的图片: {src_dir}")

    client = build_client(cfg, args)
    lqa_lang = str(getattr(args, "lqa_lang", "") or "").strip()
    auditor = VisualAuditor(client=client if client.is_configured() else None, custom_focus=args.focus or "", lqa_lang=lqa_lang)
    run_id = datetime.now().strftime("audit_%Y%m%d_%H%M%S")
    run_dir = get_runs_dir(cfg) / run_id
    img_dir = run_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    steps: List[Dict[str, Any]] = []
    issues: List[Dict[str, Any]] = []
    workers = max(1, int(getattr(args, "audit_workers", 4) or 4))

    print(f"[AuditDir] 共发现 {len(imgs)} 张截图 | VLM 并发审图: {'开启 (' + str(workers) + '线程)' if client.is_configured() else '关闭(仅本地哨兵)'}")

    def _audit_single(idx_and_path):
        idx, p = idx_and_path
        img = Image.open(p).convert("RGB")
        dst_name = f"img_{idx:03d}_{p.stem}.png"
        img.save(img_dir / dst_name, format="PNG", compress_level=1)
        rel = f"images/{dst_name}"

        step_issues: List[Dict[str, Any]] = []
        px = auditor.run_pixel_checks(img)
        step_issues.extend(px.issues)
        if client.is_configured():
            try:
                step_issues.extend(auditor.run_vlm_audit(img, screen_name=p.name))
            except VisionApiError as e:
                print(f"  [!] 第 {idx} 张 VLM 审查失败: {e}")

        built_issues = [
            {
                **item,
                "step": idx,
                "screen_name": p.name,
                "image_rel": rel,
                "repro_steps": [f"离线巡检图片: {p}"],
            }
            for item in step_issues
        ]
        step_rec = {
            "step": idx,
            "screen_name": p.name,
            "action_summary": f"离线并发质检 ({img.width}x{img.height})",
            "observation": f"平均亮度 {px.mean_luma} · 洋红 {px.magenta_ratio*100:.2f}%",
            "raw_rel": rel,
            "annotated_rel": rel,
            "diff_mad": None,
            "memory_mb": None,
            "issue_count": len(step_issues),
        }
        print(f"  [{idx}/{len(imgs)}] {p.name} -> 发现 {len(step_issues)} 个问题")
        return step_rec, built_issues

    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers if client.is_configured() else 2) as pool:
        for step_rec, built_issues in pool.map(_audit_single, list(enumerate(imgs, start=1))):
            steps.append(step_rec)
            issues.extend(built_issues)

    run_data = {
        "run_id": run_id,
        "meta": {
            "goal": f"离线图库批量质检: {src_dir}",
            "device_serial": "offline",
            "device_model": "本地截图目录",
            "package": "-",
            "model": client.model if client.is_configured() else "仅本地像素哨兵",
            "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "duration_sec": round(time.time() - t0, 1),
        },
        "memory_samples": [],
        "steps": steps,
        "issues": issues,
    }
    (run_dir / "summary.json").write_text(json.dumps(run_data, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path = render_html_report(run_data, run_dir / "report.html")
    share_path = render_html_report(run_data, run_dir / "report_share.html", embed_images=True)
    print(f"[AuditDir] 终审报告已生成: {report_path}")
    print(f"[AuditDir] 单文件分享版:   {share_path}")
    return report_path


def run_audit_video_mode(cfg: Dict[str, Any], args: argparse.Namespace, video_path: Path, device_meta: Optional[Dict[str, str]] = None) -> Path:
    """Two-pass video motion & visual QA audit: 1 overview contact sheet -> targeted HD frame review."""
    client = build_client(cfg, args)
    enable_vlm = (not args.no_vlm_audit) and client.is_configured()
    lqa_lang = str(getattr(args, "lqa_lang", "") or "").strip()
    auditor = VisualAuditor(client=client if enable_vlm else None, custom_focus=args.focus or "", lqa_lang=lqa_lang)
    run_id = datetime.now().strftime("video_%Y%m%d_%H%M%S")
    run_dir = get_runs_dir(cfg) / run_id
    img_dir = run_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    max_frames = max(4, int(getattr(args, "video_max_frames", 24) or 24))
    max_zoom = max(1, int(getattr(args, "video_max_zoom", 4) or 4))
    print(
        f"[AuditVideo] 两阶段视频审片: {video_path.name} | 抽帧上限={max_frames} | "
        f"高清复核上限={max_zoom} | VLM={'开启 (' + client.model + ')' if enable_vlm else '关闭(仅本地像素哨兵)'}"
    )

    res = audit_video_two_pass(
        video_path=video_path,
        auditor=auditor,
        work_dir=img_dir,
        max_frames=max_frames,
        max_zoom_frames=max_zoom,
        focus=args.focus or "",
    )

    overview_rel = "images/overview_grid.png"
    steps: List[Dict[str, Any]] = [
        {
            "step": 1,
            "screen_name": f"录屏总览网格 ({res.frame_count}帧 / {res.duration_sec:.1f}s)",
            "action_summary": f"Pass-1 仅用 1 张拼接总览图扫描全片 | 像素标红 {len(res.pixel_flagged_indices)} 帧 · VLM 疑点 {len(res.vlm_suspect_indices)} 帧",
            "observation": res.timeline_summary,
            "raw_rel": overview_rel,
            "annotated_rel": overview_rel,
            "diff_mad": None,
            "memory_mb": None,
            "issue_count": len(res.issues),
        }
    ]
    for z_idx, z in enumerate(res.zoomed_frames, start=2):
        f_rel = f"images/frames/{Path(z['frame_path']).name}"
        steps.append(
            {
                "step": z_idx,
                "screen_name": f"高清单帧复核 #{z['frame_index']:02d} ({z['timestamp_sec']:.1f}s)",
                "action_summary": f"Pass-2 定点复核 | 初筛疑点: {z['reason']}",
                "observation": z.get("screen_summary") or ("复核通过" if z.get("passed") else f"确认 {z.get('issue_count', 0)} 个异常"),
                "raw_rel": f_rel,
                "annotated_rel": f_rel,
                "diff_mad": None,
                "memory_mb": None,
                "issue_count": int(z.get("issue_count", 0)),
            }
        )

    report_issues: List[Dict[str, Any]] = []
    for it in res.issues:
        fp = it.get("frame_path")
        img_rel = f"images/frames/{Path(fp).name}" if fp else overview_rel
        report_issues.append(
            {
                **it,
                "step": int(it.get("frame_index") or 1),
                "screen_name": f"{video_path.name} #{int(it.get('frame_index') or 1):02d} ({float(it.get('timestamp_sec') or 0.0):.1f}s)",
                "image_rel": img_rel,
                "repro_steps": [f"录屏两阶段审片: {video_path.name} @ {float(it.get('timestamp_sec') or 0.0):.1f}s"],
            }
        )

    meta_dev = device_meta or {"device_serial": "offline", "device_model": "本地录屏文件", "package": "-"}
    run_data = {
        "run_id": run_id,
        "meta": {
            "goal": f"两阶段录屏动效审片: {video_path.name}",
            "device_serial": meta_dev.get("device_serial", "offline"),
            "device_model": meta_dev.get("device_model", "本地录屏文件"),
            "package": meta_dev.get("package", "-"),
            "model": client.model if enable_vlm else "仅本地像素哨兵",
            "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "duration_sec": round(res.elapsed_sec, 1),
        },
        "video_audit": res.to_dict(),
        "memory_samples": [],
        "steps": steps,
        "issues": report_issues,
    }
    (run_dir / "summary.json").write_text(json.dumps(run_data, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path = render_html_report(run_data, run_dir / "report.html")
    share_path = render_html_report(run_data, run_dir / "report_share.html", embed_images=True)
    print(f"[AuditVideo] 流转摘要: {res.timeline_summary}")
    print(f"[AuditVideo] 发现异常: {len(report_issues)} 条 | 耗时: {res.elapsed_sec:.1f}s")
    print(f"[AuditVideo] 终审报告: {report_path}")
    print(f"[AuditVideo] 单文件版: {share_path}")
    return report_path


def run_record_audit_mode(cfg: Dict[str, Any], args: argparse.Namespace) -> Path:
    """Record live screen from connected Android device via `adb screenrecord`, then run two-pass audit."""
    adb_cfg = cfg.get("adb", {})
    driver = AdbDriver(
        adb_path=args.adb or adb_cfg.get("adb_path"),
        serial=args.serial or adb_cfg.get("serial"),
        adb_port=_resolve_adb_port(cfg, args),
    )
    dev = driver.ensure_device()
    pkg = args.package or adb_cfg.get("package") or driver.get_foreground_package()
    dur = max(2.0, min(180.0, float(args.record_audit)))

    rec_dir = get_runs_dir(cfg) / "recordings"
    rec_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = rec_dir / datetime.now().strftime("rec_%Y%m%d_%H%M%S.mp4")
    print(f"[RecordAudit] 开始真机录屏 {dur:.0f}s | 设备: {dev.serial} ({dev.model}) | 前台包: {pkg or '未知'}")
    driver.record_screen_to_local(mp4_path, duration_sec=dur)
    print(f"[RecordAudit] 录屏完成: {mp4_path} ({mp4_path.stat().st_size / 1024:.0f} KB)")
    return run_audit_video_mode(
        cfg,
        args,
        video_path=mp4_path,
        device_meta={"device_serial": dev.serial, "device_model": dev.model, "package": pkg or "-"},
    )


def run_autonomous_mode(cfg: Dict[str, Any], args: argparse.Namespace) -> Path:
    """Full zero-intervention autonomous loop: ADB + Logcat + Gemini Navigator + Visual Auditor."""
    client = build_client(cfg, args)
    if not client.is_configured():
        raise VisionApiError(
            "全自动探索模式需要配置 Gemini API Key。\n"
            "请先执行: set GEMINI_API_KEY=你的Key（或在 config.json 中填写 vlm.api_key），\n"
            "如果只想先测 ADB 和报告，请加 --probe 参数。"
        )

    adb_cfg = cfg.get("adb", {})
    driver = AdbDriver(
        adb_path=args.adb or adb_cfg.get("adb_path"),
        serial=args.serial or adb_cfg.get("serial"),
        adb_port=_resolve_adb_port(cfg, args),
    )
    dev = driver.ensure_device()
    pkg = args.package or adb_cfg.get("package") or driver.get_foreground_package()

    goal = args.goal or cfg.get("default_goal") or "探索游戏主要功能入口，自动关闭弹窗，检查界面报错、卡死及模型/UI显示异常"
    max_steps = args.steps or int(cfg.get("max_steps", 15))
    action_wait = float(cfg.get("action_wait_sec", 1.8))
    stall_diff_threshold = float(cfg.get("stall_diff_threshold", 1.8))
    enable_vlm_audit = not args.no_vlm_audit
    vision_mode = normalize_vision_mode(getattr(args, "vision_mode", "") or cfg.get("vision_mode", "som_lite"))

    run_id = datetime.now().strftime("auto_%Y%m%d_%H%M%S")
    run_dir = get_runs_dir(cfg) / run_id
    img_dir = run_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    navigator = VisionNavigator(client, vision_mode=vision_mode, som_config=cfg.get("som"))
    lqa_lang = str(getattr(args, "lqa_lang", "") or "").strip()
    auditor = VisualAuditor(client=client if enable_vlm_audit else None, custom_focus=args.focus or "", lqa_lang=lqa_lang)
    log_cfg = cfg.get("logcat", {})
    driver.refresh_target_display_id(pkg)
    watcher = LogcatWatcher(
        driver,
        package=pkg,
        extra_error_keywords=log_cfg.get("extra_error_keywords"),
        ignore_keywords=log_cfg.get("ignore_keywords"),
        protocol_send_patterns=log_cfg.get("protocol_send_patterns"),
        protocol_error_patterns=log_cfg.get("protocol_error_patterns"),
        protocol_ignore_cmds=log_cfg.get("protocol_ignore_cmds"),
        identity_patterns=log_cfg.get("identity_patterns"),
    )
    watcher.scan_buffered_identity()
    watcher.start(clear_buffer=True)

    t_run_start = time.time()
    prev_img: Optional[Image.Image] = None
    history: List[str] = []
    visited_screens: List[str] = []
    steps_data: List[Dict[str, Any]] = []
    all_issues: List[Dict[str, Any]] = []
    stall_count = 0
    osc_detector = StuckOscillationDetector(same_limit=4, window_size=6, max_unique_in_window=3)

    print(f"[AutoQA] 启动无人值守巡检 | 设备: {dev.serial} ({dev.model}) | 包名: {pkg or '自动检测失败'}")
    print(f"[AutoQA] 模型: {client.model} ({client.provider}) | 视觉定位: {vision_mode} | 步数上限: {max_steps} | 目标: {goal}")

    try:
        for step in range(1, max_steps + 1):
            step_t0 = time.time()
            raw_rel = f"images/step_{step:02d}_raw.png"
            ann_rel = f"images/step_{step:02d}_annotated.png"
            grid_path = img_dir / f"step_{step:02d}_grid.png"

            raw_img = driver.screencap(save_path=run_dir / raw_rel)
            mem_mb = watcher.sample_memory(step=step)
            px = auditor.run_pixel_checks(raw_img, prev_img=prev_img)

            # Detect visual freeze/stall
            if px.diff_mad is not None and px.diff_mad < stall_diff_threshold and history and "wait" not in history[-1]:
                stall_count += 1
            else:
                stall_count = 0

            step_issues: List[Dict[str, Any]] = list(px.issues)
            if stall_count >= 3:
                step_issues.append(
                    {
                        "severity": "P0",
                        "source": "pixel",
                        "category": "ScreenFreeze",
                        "title": f"连续 {stall_count} 步画面无变化（疑似卡死/假死）",
                        "description": f"连续操作后帧差仅 {px.diff_mad}（阈值 {stall_diff_threshold}），疑似界面卡死或被透明遮罩拦截；Agent 将尝试返回/自愈。",
                        "confidence": "high",
                    }
                )

            # Decide next action via Gemini Vision
            decision = navigator.decide(
                raw_img=raw_img,
                goal=goal,
                step_index=step,
                max_steps=max_steps,
                history=history,
                visited_screens=visited_screens,
                stall_count=stall_count,
                grid_save_path=str(grid_path),
            )
            if decision.screen_name not in visited_screens:
                visited_screens.append(decision.screen_name)

            # Black-box low-cardinality oscillation & anti-false-stuck detection
            screen_sig = build_blackbox_screen_signature(
                screen_name=decision.screen_name,
                package=pkg,
                img=raw_img,
            )
            stuck_verdict = osc_detector.observe(
                screen_sig,
                screen_name=decision.screen_name,
                ocr_texts=[decision.observation],
            )
            if stuck_verdict.is_stuck and stuck_verdict.kind == "OSCILLATION_LOOP":
                step_issues.append(
                    {
                        "severity": "P1",
                        "source": "recovery",
                        "category": "OscillationLoop",
                        "title": f"页面低基数往返死循环（{stuck_verdict.unique_states}个状态震荡）",
                        "description": stuck_verdict.detail,
                        "confidence": "high",
                    }
                )
                print(f"  [防卡死] {stuck_verdict.detail}，自动执行 BACK 破环")
                driver.press_back()
                osc_detector.reset()
                time.sleep(action_wait)

            # Draw click marker for the final human reviewer
            if decision.action == "tap":
                tap_tag = f"#{step} TAP[{decision.target_id}]" if decision.target_id is not None else f"#{step} TAP"
                ann_img = draw_click_marker(raw_img, decision.x, decision.y, label=tap_tag)
                if decision.target_id is not None:
                    action_summary = (
                        f"TAP [#{decision.target_id} {decision.target_label}] "
                        f"({decision.x}, {decision.y}) · {decision.reason}"
                    )
                else:
                    action_summary = f"TAP ({decision.x}, {decision.y}) · {decision.reason}"
            elif decision.action == "swipe":
                ann_img = draw_click_marker(raw_img, decision.x, decision.y, decision.x2, decision.y2, label=f"#{step} SWIPE")
                action_summary = f"SWIPE ({decision.x},{decision.y})→({decision.x2},{decision.y2}) · {decision.reason}"
            else:
                ann_img = raw_img
                action_summary = f"{decision.action.upper()} · {decision.reason}"
            ann_img.save(run_dir / ann_rel, format="PNG")

            # Optional VLM visual audit on stable screens
            if enable_vlm_audit and decision.should_audit:
                try:
                    vlm_issues = auditor.run_vlm_audit(
                        raw_img=raw_img,
                        screen_name=decision.screen_name,
                        extra_hint=decision.observation,
                    )
                    step_issues.extend(vlm_issues)
                except VisionApiError as e:
                    print(f"  [!] Step #{step} VLM 质检跳过: {e}")

            print(f"[Step {step:02d}/{max_steps}] {decision.screen_name} | {action_summary}")

            # Execute action on device (unless done)
            if decision.action == "tap":
                driver.tap_norm(decision.x, decision.y)
                time.sleep(action_wait)
            elif decision.action == "swipe":
                driver.swipe_norm(decision.x, decision.y, decision.x2, decision.y2)
                time.sleep(action_wait)
            elif decision.action == "back":
                driver.press_back()
                time.sleep(action_wait)
            elif decision.action == "wait":
                time.sleep(max(2.0, action_wait))

            # Self-recovery if stalled too long
            if stall_count >= 4 and pkg:
                print(f"  [自愈] 连续 {stall_count} 步卡死，自动重启应用 {pkg} 恢复后续巡检...")
                driver.restart_app(pkg)
                stall_count = 0

            step_t1 = time.time()
            # Slice logcat anomalies & protocol traces triggered during this step
            log_events = watcher.slice_events(step_t0, step_t1)
            step_proto_events = watcher.slice_protocols(step_t0, step_t1)
            proto_errs = [p for p in step_proto_events if p.kind == "error"]
            if log_events:
                top_sev = "P0" if any(e.severity == "P0" for e in log_events) else "P1"
                title = (
                    f"接口报错 [code={proto_errs[0].code or '?'}]: {proto_errs[0].cmd}"
                    if (proto_errs and top_sev != "P0")
                    else f"操作触发 {len(log_events)} 条运行时错误 ({log_events[0].category})"
                )
                step_issues.append(
                    {
                        "severity": top_sev,
                        "source": "logcat",
                        "category": log_events[0].category,
                        "title": title,
                        "description": log_events[0].line[:240],
                        "confidence": "high",
                        "log_snippet": [f"[{e.severity}][{e.category}] {e.line}" for e in log_events[:15]],
                    }
                )

            history.append(f"Step {step} [{decision.screen_name}]: {action_summary}")
            repro_snapshot = list(history[-10:])

            for it in step_issues:
                all_issues.append(
                    {
                        **it,
                        "step": step,
                        "screen_name": decision.screen_name,
                        "image_rel": ann_rel,
                        "repro_steps": repro_snapshot,
                    }
                )

            steps_data.append(
                {
                    "step": step,
                    "screen_name": decision.screen_name,
                    "action_summary": action_summary,
                    "observation": decision.observation,
                    "raw_rel": raw_rel,
                    "annotated_rel": ann_rel,
                    "vision_mode": decision.vision_mode,
                    "target_id": decision.target_id,
                    "target_label": decision.target_label,
                    "diff_mad": px.diff_mad,
                    "memory_mb": mem_mb,
                    "issue_count": len(step_issues),
                    **({"protocols": [p.to_dict() for p in step_proto_events]} if step_proto_events else {}),
                }
            )
            prev_img = raw_img

            if decision.action == "done":
                print("[AutoQA] Agent 判定已完成探索目标，提前收尾。")
                break
    finally:
        watcher.stop()

    new_iss, known_iss, bdiff = classify_issues_against_baseline(all_issues, baseline_path=_resolve_baseline_path(cfg, args))
    all_issues = new_iss + known_iss

    run_data = {
        "run_id": run_id,
        "meta": {
            "goal": goal,
            "device_serial": dev.serial,
            "device_model": dev.model,
            "package": pkg,
            "session_identity": watcher.snapshot_identity(),
            "model": client.model,
            "vision_mode": vision_mode,
            "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "duration_sec": round(time.time() - t_run_start, 1),
        },
        "baseline_diff": bdiff,
        "memory_samples": [{"step": m.step, "pss_mb": m.pss_mb} for m in watcher.memory_samples()],
        "protocol_events": [p.to_dict() for p in watcher.all_protocols()],
        "steps": steps_data,
        "issues": all_issues,
    }
    (run_dir / "summary.json").write_text(json.dumps(run_data, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path = render_html_report(run_data, run_dir / "report.html")
    share_path = render_html_report(run_data, run_dir / "report_share.html", embed_images=True)
    print(f"\n[AutoQA] 巡检完成！共走 {len(steps_data)} 步，发现 {len(all_issues)} 条待终审异常。")
    print(f"[AutoQA] 请打开终审台审查: {report_path}")
    print(f"[AutoQA] 单文件分享版:     {share_path}")
    return report_path


def main() -> int:
    parser = argparse.ArgumentParser(description="无人值守手游 QA Agent（ADB + Gemini + 终审台）")
    parser.add_argument("--config", default=str(ROOT / "config.json"), help="框架配置文件路径")
    add_project_arg(parser)
    parser.add_argument("--dry-run", action="store_true", help="仅解析项目包/规则/包名/图标目录与 Hook 命令并打印，不连接真机")
    parser.add_argument("--probe", action="store_true", help="零 API Key 体检模式：测试 ADB 截屏、日志监听和终审台生成")
    parser.add_argument("--rule", default="", help="规则/混合提速模式：指定规则文件路径或项目包 rules/ 下的短名")
    parser.add_argument("--stage", default="", help="仅运行规则中的指定阶段（多个用逗号分隔，如 day1_open,day2_crossday）")
    parser.add_argument("--allow-cmd", action="store_true", help="显式允许执行规则中的本地 cmd 钩子（默认禁用防误操作）")
    parser.add_argument("--non-interactive", action="store_true", help="非交互模式（自动跳过 pause 暂停钩子）")
    parser.add_argument("--audit-workers", type=int, default=3, help="规则模式下并发 VLM 审图线程数（默认 3）")
    parser.add_argument("--audit-dir", default="", help="离线图库模式：对指定目录内的所有截图做批量视觉质检")
    parser.add_argument("--audit-video", default="", help="两阶段视频审片模式：对指定录屏 MP4 抽帧拼总览图并定点高清复核")
    parser.add_argument("--record-audit", type=float, default=0.0, help="真机录屏并立即执行两阶段审片（单位秒，例如 --record-audit 10）")
    parser.add_argument("--video-max-frames", type=int, default=24, help="视频审片最大抽帧数（默认 24）")
    parser.add_argument("--video-max-zoom", type=int, default=4, help="视频二阶段高清复核最大帧数（默认 4）")
    parser.add_argument("--lqa-lang", default="", help="多语言/海外版 LQA 专项巡检模式（如 en / ja / th / zh-tw），本地查漏翻裸Key + VLM 查爆框截断")
    parser.add_argument("--baseline", default="", help="异常指纹基线 JSON 路径（默认读项目包 rules/known_issues_baseline.json）")
    parser.add_argument("--save-baseline", default="", help="将指定运行目录的异常指纹合并记入已知基线（例如 --save-baseline runs/probe_xxx）")
    parser.add_argument("--baseline-ticket", default="", help="配合 --save-baseline 绑定已有需求/Bug单号（如 TICKET-1001）")
    parser.add_argument("--baseline-note", default="", help="配合 --save-baseline 添加基线备注")
    parser.add_argument("--triage", default="", help="对指定运行目录执行黑盒 FAIL 自动分流（前端/后端/配置）并生成 Teambition 提单草稿")
    parser.add_argument("--include-known", action="store_true", help="配合 --triage 时包含历史已知基线异常")
    parser.add_argument("--goal", default="", help="本次无人探索的业务目标")
    parser.add_argument("--focus", default="", help="视觉质检专项关注点（如：重点查3D模型裁切与穿模）")
    parser.add_argument("--steps", type=int, default=0, help="最大自动步数（默认读 config.json）")
    parser.add_argument("--adb", default="", help="手动指定 adb.exe 路径")
    parser.add_argument("--adb-port", type=int, default=0, help="独立 ADB Server 端口（如 5038，防止与其他工具互杀 5037）")
    parser.add_argument("--serial", default="", help="手动指定设备序列号")
    parser.add_argument("--package", default="", help="手动指定游戏包名（留空自动识别前台）")
    parser.add_argument("--api-key", default="", help="Gemini API Key（也可通过 GEMINI_API_KEY 环境变量传入）")
    parser.add_argument("--model", default="", help="模型名，默认 gemini-2.5-flash")
    parser.add_argument(
        "--vision-mode",
        default="",
        choices=("",) + VALID_VISION_MODES,
        help="探索模式视觉定位策略: som_lite(OCR+图标标框+网格兜底, 默认) | grid(纯网格) | raw(纯原图)",
    )
    parser.add_argument("--proxy", default="", help="HTTP/HTTPS 代理，如 http://127.0.0.1:7890")
    parser.add_argument("--no-vlm-audit", action="store_true", help="探索时不调用 VLM 审图，只跑硬哨兵和日志捕获（更省 Token）")
    parser.add_argument("--open", action="store_true", help="运行结束后自动用浏览器打开 HTML 终审报告")
    args = parser.parse_args()

    try:
        cfg, project = load_settings(Path(args.config), cli_project=args.project, required=True)
        if args.dry_run:
            if args.rule:
                rule_path = resolve_rule_path(args.rule, project)
                info = inspect_playbook_dry_run(
                    rule_path=rule_path,
                    cfg=cfg,
                    package_override=args.package or "",
                    stage_filter=args.stage or "",
                )
            else:
                from brain.icon_matcher import get_icon_dir
                info = {
                    "project": project.summary() if project else None,
                    "package": args.package or cfg.get("adb", {}).get("package", ""),
                    "icons_dir": str(get_icon_dir()),
                    "runs_dir": str(get_runs_dir(cfg)),
                }
            print(json.dumps(info, ensure_ascii=False, indent=2))
            return 0
        if args.save_baseline:
            rdir = Path(args.save_baseline)
            sp = rdir / "summary.json" if rdir.is_dir() else rdir
            if not sp.exists():
                raise FileNotFoundError(f"未找到运行摘要文件: {sp}")
            data = json.loads(sp.read_text(encoding="utf-8-sig"))
            bpath = _resolve_baseline_path(cfg, args) or (ROOT / "known_issues_baseline.json")
            res = save_issues_to_baseline(
                data.get("issues") or [],
                bpath,
                ticket=args.baseline_ticket or "",
                note=args.baseline_note or "",
            )
            print(f"[Baseline] 已合并 {res['added']} 条新指纹，当前基线总计 {res['total']} 条 -> {res['baseline_path']}")
            return 0
        if args.triage:
            md_path, json_path, tsum = generate_triage_report(
                Path(args.triage),
                baseline_path=_resolve_baseline_path(cfg, args),
                include_known=bool(args.include_known),
            )
            print(f"[Triage] 分流完成: 待提单草稿 {tsum['draft_count']} 条 | 分布: {tsum['owner_counts']}")
            print(f"[Triage] Markdown 报告: {md_path}")
            print(f"[Triage] JSON 草稿:     {json_path}")
            return 0
        if args.probe:
            report_path = run_probe_mode(cfg, args)
        elif args.rule:
            rule_path = resolve_rule_path(args.rule, project)
            client = build_client(cfg, args)
            report_path = run_playbook(
                rule_path=rule_path,
                cfg=cfg,
                root_dir=ROOT,
                client=client,
                adb_path=args.adb or None,
                serial=args.serial or None,
                adb_port=_resolve_adb_port(cfg, args),
                package_override=args.package or "",
                stage_filter=args.stage or "",
                allow_cmd=args.allow_cmd,
                non_interactive=args.non_interactive,
                enable_vlm_audit=not args.no_vlm_audit,
                audit_workers=args.audit_workers,
                lqa_lang=args.lqa_lang or "",
            )
        elif args.audit_dir:
            report_path = run_audit_dir_mode(cfg, args)
        elif args.audit_video:
            report_path = run_audit_video_mode(cfg, args, Path(args.audit_video))
        elif args.record_audit and args.record_audit > 0:
            report_path = run_record_audit_mode(cfg, args)
        else:
            report_path = run_autonomous_mode(cfg, args)
        if args.open:
            webbrowser.open(report_path.as_uri())
        return 0
    except (ProjectError, AdbError, VisionApiError, HookError, FileNotFoundError, ValueError) as e:
        print(f"[错误] {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
