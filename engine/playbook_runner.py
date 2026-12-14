"""Hybrid Fast Playbook Runner: deterministic speed + VLM intelligence + multi-stage hooks.

Key design for 4-5x speed without losing autonomy:
  1. Deterministic macro steps (tap / swipe / back / wait / tap_sequence / restart_app)
     execute immediately with zero LLM wait.
  2. Visual auditing runs in a concurrent worker pool at the end (capture fast first,
     audit in parallel with Gemini VLM), or synchronously if preferred.
  3. Multi-stage support (`stages[]`) with `before_hooks` / `after_hooks` (pause / http / cmd)
     cleanly handles timed activities (e.g. change time via internal web manager or DB hook).
"""

from __future__ import annotations

import concurrent.futures
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from brain.gemini_client import GeminiClient, VisionApiError
from brain.grid_overlay import draw_click_marker
from brain.icon_matcher import tap_icon as img_tap_icon
from brain.icon_matcher import wait_icon as img_wait_icon
from brain.local_ocr import assert_text as ocr_assert_text
from brain.local_ocr import tap_text as ocr_tap_text
from brain.local_ocr import wait_text as ocr_wait_text
from brain.vision_agent import VisionNavigator, normalize_vision_mode
from brain.visual_auditor import VisualAuditor
from device.adb_driver import AdbDriver
from device.logcat_watcher import LogcatWatcher
from device.perf_watcher import collect_perf_sample, evaluate_perf_redlines, reset_gfxinfo
from engine.assertions import evaluate_screen_assertion, normalize_step_case_ids, validate_playbook_assertions
from engine.hooks import HookError, run_hooks
from engine.issue_baseline import classify_issues_against_baseline
from engine.project import get_runs_dir, resolve_recipe_path
from engine.recovery import (
    RecoveryBudget,
    check_tap_safety_on_raw_ocr,
    classify_dismiss_action,
    load_and_validate_ui_recipe,
    recover_to_target,
    wait_for_anchor,
)
from report.html_reporter import render_html_report


def _save_self_heal_screenshot(img: Image.Image, run_dir: Optional[Path], step_no: int) -> str:
    """Persist the unexpected-popup frame before dismissing it so self-heal is never silent."""
    if run_dir is None:
        return ""
    img_dir = run_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    base = f"step_{step_no:02d}_selfheal_popup"
    cand = img_dir / f"{base}.png"
    idx = 2
    while cand.exists():
        cand = img_dir / f"{base}_{idx}.png"
        idx += 1
    img.convert("RGB").save(cand)
    return f"images/{cand.name}"


def _record_self_heal_issue(
    issues_out: Optional[List[Dict[str, Any]]],
    *,
    img: Image.Image,
    run_dir: Optional[Path],
    step_no: int,
    screen_label: str,
    target_desc: str,
    heal_note: str,
    case_ids: Optional[List[str]] = None,
) -> None:
    popup_rel = _save_self_heal_screenshot(img, run_dir, step_no)
    if issues_out is None:
        return
    issues_out.append(
        {
            "severity": "P2",
            "source": "self_heal",
            "category": "UnexpectedPopup",
            "title": f"自动关闭意外弹窗: {heal_note[:60]}",
            "description": (
                f"在界面 [{screen_label or '未知'}] 寻找目标「{target_desc}」时触发自动关弹窗（{heal_note}）。"
                f"已保留关窗前现场截图，不再静默处理，请核查是否为异常弹框或流程打断。"
            ),
            "confidence": "high",
            "image_rel": popup_rel,
            "case_ids": list(case_ids or []),
        }
    )


def _try_self_heal_popup(
    driver: AdbDriver,
    navigator: Optional[VisionNavigator],
    target_desc: str,
    dismiss_icons: Optional[List[str]] = None,
    dismiss_texts: Optional[List[str]] = None,
    blocking_keywords: Optional[List[str]] = None,
    forbidden_heal_keywords: Optional[List[str]] = None,
    mutating_dismiss_texts: Optional[List[str]] = None,
    *,
    run_dir: Optional[Path] = None,
    step_no: int = 0,
    screen_label: str = "",
    case_ids: Optional[List[str]] = None,
    issues_out: Optional[List[Dict[str, Any]]] = None,
) -> Optional[str]:
    """L2 Self-Healing when L1 local tap_text/tap_icon misses:
      L2-A (0.3s, 0 Token): Try dismissing common unexpected popups (reconnect / confirm / close icons).
           Distinguishes `safe_close` vs `state_mutating` (reward/sign-in) popups in report notes.
      Guard 1: If forced-tutorial blocking keywords are detected, NEVER let L2-B VLM click randomly.
      Guard 2: Before executing ANY L2-B VLM tap, run local OCR safety check around `(dec.x, dec.y)`
               and hard-block payment/spend/gacha/destructive clicks (`SelfHealBlocked`).
    Every triggered dismissal captures the popup frame and records an issue.
    """
    from brain.icon_matcher import find_any_icon
    from brain.local_ocr import get_ocr_engine

    img = driver.screencap(max_age_sec=0.4)
    ocr = get_ocr_engine()
    raw = ocr.recognize_raw(img)
    merged_dismiss_texts: List[str] = []
    for t in list(dismiss_texts or []) + ["重新连接", "知道了", "跳过", "稍后再说"]:
        ts = str(t).strip()
        if ts and ts not in merged_dismiss_texts:
            merged_dismiss_texts.append(ts)
    for dismiss_txt in merged_dismiss_texts:
        m = ocr.find_text(img, dismiss_txt, _precomputed_raw=raw, fallback_white_text=False)
        if m is not None:
            tier = classify_dismiss_action(dismiss_txt, mutating_keywords=mutating_dismiss_texts or ())
            tier_tag = "⚠️状态变更/需重读基线" if tier == "state_mutating" else "纯关闭"
            note = f"L2-A 弹窗自愈[{tier_tag}]：点击「{dismiss_txt}」({m.cx},{m.cy})"
            _record_self_heal_issue(
                issues_out,
                img=img,
                run_dir=run_dir,
                step_no=step_no,
                screen_label=screen_label,
                target_desc=target_desc,
                heal_note=note,
                case_ids=case_ids,
            )
            driver.tap_norm(m.cx, m.cy)
            time.sleep(0.55)
            return note
    if dismiss_icons:
        im = find_any_icon(img, dismiss_icons, threshold=0.82, ignore_missing=True)
        if im is not None:
            note = f"L2-A 弹窗自愈[纯关闭]：关闭图标「{im.icon_name}」({im.cx},{im.cy})"
            _record_self_heal_issue(
                issues_out,
                img=img,
                run_dir=run_dir,
                step_no=step_no,
                screen_label=screen_label,
                target_desc=target_desc,
                heal_note=note,
                case_ids=case_ids,
            )
            driver.tap_norm(im.cx, im.cy)
            time.sleep(0.55)
            return note
    # Guard 1: forced-tutorial keywords -> skip L2-B VLM takeover and hand off to BLOCKED_TUTORIAL fail-fast.
    if blocking_keywords:
        full_txt = "".join(
            str(ln.get("t") or "") for ln in (raw.get("lines") or []) if isinstance(ln, dict)
        ).replace(" ", "").lower()
        for kw in blocking_keywords:
            kws = str(kw).strip()
            if kws and kws.replace(" ", "").lower() in full_txt:
                print(f"    [SelfHeal][Guard] 检测到强引导特征「{kws}」，禁止 VLM 盲点，交由恢复层快速失败")
                return None
    if navigator is not None:
        try:
            dec = navigator.decide(
                raw_img=img,
                goal=f"当前未找到目标「{target_desc}」，请判断是否有弹窗遮挡或直接点击目标「{target_desc}」（严禁点击任何购买、充值、支付、抽奖或消耗按钮）",
                step_index=1,
                max_steps=1,
                history=[],
                visited_screens=[],
            )
            if dec.action == "tap":
                # Guard 2: Hard-block any payment / spend / gacha / destructive click proposed by VLM.
                danger = check_tap_safety_on_raw_ocr(
                    raw,
                    dec.x,
                    dec.y,
                    forbidden_keywords=forbidden_heal_keywords or (),
                    target_label=str(dec.target_label or ""),
                )
                if danger:
                    popup_rel = _save_self_heal_screenshot(img, run_dir, step_no)
                    if issues_out is not None:
                        issues_out.append(
                            {
                                "severity": "P1",
                                "source": "self_heal_guard",
                                "category": "SelfHealBlocked",
                                "title": f"安全熔断拦截 L2-B 高危误点: {danger[:55]}",
                                "description": (
                                    f"在界面 [{screen_label or '未知'}] 寻找「{target_desc}」时，"
                                    f"VLM 自愈建议点击 ({dec.x},{dec.y})，但被防误点熔断拦截（{danger}）。"
                                    f"已拒绝点击并保留现场截图，防止误扣测试号资产或拉起支付。"
                                ),
                                "confidence": "high",
                                "image_rel": popup_rel,
                                "case_ids": list(case_ids or []),
                            }
                        )
                    print(f"    [SelfHeal][SAFETY BLOCK] 拦截高危点击 ({dec.x},{dec.y}): {danger}")
                    return None
                tid_tag = f"[#{dec.target_id} {dec.target_label}] " if dec.target_id is not None else ""
                note = f"L2-B VLM 大脑接管：点击 {tid_tag}({dec.x},{dec.y}) · {dec.reason}"
                _record_self_heal_issue(
                    issues_out,
                    img=img,
                    run_dir=run_dir,
                    step_no=step_no,
                    screen_label=screen_label,
                    target_desc=target_desc,
                    heal_note=note,
                    case_ids=case_ids,
                )
                driver.tap_norm(dec.x, dec.y)
                time.sleep(0.9)
                return note
            if dec.action == "back":
                note = f"L2-B VLM 大脑接管：返回(BACK) · {dec.reason}"
                _record_self_heal_issue(
                    issues_out,
                    img=img,
                    run_dir=run_dir,
                    step_no=step_no,
                    screen_label=screen_label,
                    target_desc=target_desc,
                    heal_note=note,
                    case_ids=case_ids,
                )
                driver.press_back()
                time.sleep(0.9)
                return note
        except Exception as exc:
            print(f"    [SelfHeal][Warn] L2-B VLM 接管失败 ({type(exc).__name__}): {exc}")
    return None


def _expand_stage_steps(raw_steps: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Expand sugar macros like `tap_sequence` and `repeat` into flat executable steps."""
    expanded: List[Dict[str, Any]] = []
    for item in raw_steps or []:
        stype = str(item.get("action", "")).strip().lower()
        if stype == "tap_sequence":
            points = item.get("points") or []
            wait_sec = float(item.get("wait", 1.2))
            base_name = str(item.get("screen_prefix") or item.get("name") or "批量点选")
            audit_flag = bool(item.get("audit", True))
            focus = str(item.get("audit_focus") or "")
            rotate_after = bool(item.get("rotate_after", False))
            for idx, pt in enumerate(points, start=1):
                label = pt.get("label") or f"{base_name}#{idx}"
                expanded.append(
                    {
                        "action": "tap",
                        "x": int(pt["x"]),
                        "y": int(pt["y"]),
                        "wait": float(pt.get("wait", wait_sec)),
                        "screen": label,
                        "reason": f"批量巡检点击 {label}",
                        "audit": bool(pt.get("audit", audit_flag)),
                        "audit_focus": str(pt.get("audit_focus") or focus),
                    }
                )
                if rotate_after:
                    expanded.append(
                        {
                            "action": "swipe",
                            "x": 620,
                            "y": 450,
                            "x2": 360,
                            "y2": 450,
                            "wait": 1.0,
                            "screen": f"{label}(旋转视角)",
                            "reason": f"旋转查看 {label} 侧面与尾鳍边界",
                            "audit": True,
                            "audit_focus": focus or "重点检查旋转后模型是否超出屏幕边界或与UI重叠",
                        }
                    )
        else:
            expanded.append(item)
    return expanded


def _collect_declared_cases(stages: List[Dict[str, Any]]) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Extract unique declared case_ids and metadata from assert_screen steps."""
    declared_ids: List[str] = []
    declared_cases: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for st in stages:
        st_label = str(st.get("name") or st.get("id") or "-")
        for sp in _expand_stage_steps(st.get("steps") or []):
            if str(sp.get("action") or "").strip().lower() != "assert_screen":
                continue
            for cid in normalize_step_case_ids(sp):
                if cid in seen:
                    continue
                seen.add(cid)
                declared_ids.append(cid)
                checks_desc = "; ".join(
                    str(ch.get("desc") or ch.get("text") or ch.get("regex") or ch.get("icon") or "")
                    for ch in (sp.get("checks") or [])
                    if isinstance(ch, dict)
                )
                declared_cases.append(
                    {
                        "id": cid,
                        "module": st_label,
                        "title": str(sp.get("screen") or cid),
                        "expected": checks_desc,
                    }
                )
    return declared_ids, declared_cases


def inspect_playbook_dry_run(
    rule_path: Path,
    cfg: Dict[str, Any],
    package_override: str = "",
    stage_filter: str = "",
) -> Dict[str, Any]:
    """Resolve project/rule/package/icons/hooks without touching ADB or executing side effects."""
    playbook = json.loads(rule_path.read_text(encoding="utf-8-sig"))
    validation = validate_playbook_assertions(playbook)
    project = cfg.get("_project")
    adb_cfg = cfg.get("adb", {})
    pkg = package_override or playbook.get("package") or adb_cfg.get("package") or ""
    stages = playbook.get("stages") or []
    if stage_filter:
        wanted = {s.strip() for s in stage_filter.split(",") if s.strip()}
        stages = [st for st in stages if st.get("id") in wanted or st.get("name") in wanted]
        if not stages:
            raise ValueError(f"规则中未找到指定阶段: {stage_filter}")

    declared_case_ids, declared_cases = _collect_declared_cases(stages)

    stage_summaries = []
    for st in stages:
        hooks_preview = []
        for phase in ("before_hooks", "after_hooks"):
            for hk in st.get(phase) or []:
                entry = {"phase": phase, "type": hk.get("type"), "name": hk.get("name", "")}
                htype = str(hk.get("type", "")).lower()
                if htype == "cmd":
                    raw_cmd = str(hk.get("command") or "").strip()
                    entry["command_template"] = raw_cmd
                    entry["command_expanded"] = project.expand(raw_cmd) if project is not None else raw_cmd
                elif htype == "ui_recipe":
                    raw_ref = str(hk.get("recipe") or "").strip()
                    rp = resolve_recipe_path(raw_ref, project)
                    _, rmeta = load_and_validate_ui_recipe(rp)
                    entry["recipe_path"] = str(rp)
                    entry["recipe_steps"] = rmeta["step_count"]
                    entry["has_target_anchor"] = rmeta["has_target_anchor"]
                hooks_preview.append(entry)
        stage_summaries.append(
            {
                "id": st.get("id", ""),
                "name": st.get("name", ""),
                "has_entry_anchor": bool(st.get("entry_anchor")),
                "step_count": len(_expand_stage_steps(st.get("steps") or [])),
                "hooks": hooks_preview,
            }
        )

    from brain.icon_matcher import get_icon_dir

    return {
        "project": project.summary() if project is not None else None,
        "rule_path": str(rule_path),
        "rule_name": str(playbook.get("name") or rule_path.stem),
        "ticket": validation["ticket"],
        "schema_version": validation["schema_version"],
        "validation": validation,
        "package": pkg,
        "icons_dir": str(get_icon_dir()),
        "runs_dir": str(get_runs_dir(cfg)),
        "dismiss_icons": list(project.dismiss_icons) if project is not None else [],
        "stages": stage_summaries,
    }


def run_playbook(
    rule_path: Path,
    cfg: Dict[str, Any],
    root_dir: Path,
    client: Optional[GeminiClient] = None,
    adb_path: Optional[str] = None,
    serial: Optional[str] = None,
    adb_port: Optional[int] = None,
    package_override: str = "",
    stage_filter: str = "",
    allow_cmd: bool = False,
    non_interactive: bool = False,
    enable_vlm_audit: bool = True,
    audit_workers: int = 3,
    lqa_lang: str = "",
) -> Path:
    playbook = json.loads(rule_path.read_text(encoding="utf-8-sig"))
    validation = validate_playbook_assertions(playbook)
    for w in validation.get("warnings") or []:
        print(f"[Playbook][Warn] {w}")
    project = cfg.get("_project")
    dismiss_icons = list(project.dismiss_icons) if project is not None else []
    dismiss_texts = list(project.dismiss_texts) if project is not None else []
    mutating_dismiss_texts = list(project.mutating_dismiss_texts) if project is not None else []
    forbidden_heal_keywords = list(project.forbidden_heal_keywords) if project is not None else []
    blocking_keywords = list(project.blocking_keywords) if project is not None else []
    home_anchor = project.home_anchor if project is not None else None
    rule_ticket = validation["ticket"]
    rule_name = str(playbook.get("name") or rule_path.stem)
    rule_desc = str(playbook.get("description") or rule_name)
    global_focus = str(playbook.get("audit_focus") or "")
    whitelist_note = str(playbook.get("whitelist_note") or "")
    perf_cfg = playbook.get("perf_redlines") or {}

    adb_cfg = cfg.get("adb", {})
    driver = AdbDriver(
        adb_path=adb_path or adb_cfg.get("adb_path"),
        serial=serial or adb_cfg.get("serial"),
        adb_port=adb_port if adb_port is not None else adb_cfg.get("adb_port"),
    )
    dev = driver.ensure_device()
    driver.keep_awake()
    if adb_cfg.get("use_scrcpy", True):
        sc_max = int(adb_cfg.get("scrcpy_max_size", 0))
        if driver.enable_scrcpy_stream(max_size=sc_max):
            res_tag = "原生分辨率" if sc_max <= 0 else f"{sc_max}p"
            print(f"[Playbook] 已启用 scrcpy 极速视频流取帧 ({res_tag}, ~4ms/帧)")
    pkg = package_override or playbook.get("package") or adb_cfg.get("package") or driver.get_foreground_package()

    stages = playbook.get("stages") or []
    if stage_filter:
        wanted = {s.strip() for s in stage_filter.split(",") if s.strip()}
        stages = [st for st in stages if st.get("id") in wanted or st.get("name") in wanted]
        if not stages:
            raise ValueError(f"规则中未找到指定阶段: {stage_filter}")

    declared_case_ids, declared_cases = _collect_declared_cases(stages)

    run_id = datetime.now().strftime(f"rule_{rule_path.stem}_%Y%m%d_%H%M%S")
    run_dir = get_runs_dir(cfg) / run_id
    img_dir = run_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    vlm_ready = bool(client and client.is_configured())
    auditor = VisualAuditor(
        client=client if (enable_vlm_audit and vlm_ready) else None,
        custom_focus=(global_focus + ("\n免打扰白名单：" + whitelist_note if whitelist_note else "")).strip(),
        lqa_lang=lqa_lang,
    )
    vision_mode = normalize_vision_mode(cfg.get("vision_mode", "som_lite"))
    navigator = (
        VisionNavigator(client, vision_mode=vision_mode, som_config=cfg.get("som"))
        if vlm_ready
        else None
    )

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
    reset_gfxinfo(driver, pkg)

    t_run_start = time.time()
    prev_img: Optional[Image.Image] = None
    step_no = 0
    history: List[str] = []
    steps_data: List[Dict[str, Any]] = []
    all_issues: List[Dict[str, Any]] = []
    assertion_results: List[Dict[str, Any]] = []
    evidence_records: List[Dict[str, Any]] = []
    perf_samples: List[Dict[str, Any]] = []
    pending_vlm_jobs: List[Tuple[int, str, str, str, Path, List[str]]] = []
    hook_logs: List[str] = []
    recovery_logs: List[str] = []
    recovery_budget = RecoveryBudget()

    ident = watcher.snapshot_identity()
    ident_str = " | ".join(f"{k}={v}" for k, v in ident.items()) if ident else "未捕获"
    print(f"[Playbook] 规则: {rule_name} | 阶段数: {len(stages)} | 设备: {dev.serial} ({dev.model}) | 包名: {pkg or '自动'} | 身份: {ident_str}")
    print(f"[Playbook] 混合提速模式: 固定步骤 0 等待直接执行 | 并发 VLM 审图: {'开启' if (enable_vlm_audit and vlm_ready) else '关闭(仅本地硬哨兵与性能红线)'}")

    try:
        for st_idx, stage in enumerate(stages, start=1):
            st_id = str(stage.get("id") or f"stage_{st_idx}")
            st_name = str(stage.get("name") or st_id)
            entry_anchor = stage.get("entry_anchor") if isinstance(stage.get("entry_anchor"), dict) else None
            print(f"\n=== 阶段 {st_idx}/{len(stages)}: {st_name} ({st_id}) ===")

            stage_ui_recipes: List[Path] = []
            for hk in stage.get("before_hooks") or []:
                if (
                    isinstance(hk, dict)
                    and hk.get("enabled", True) is not False
                    and str(hk.get("type") or "").strip().lower() == "ui_recipe"
                    and str(hk.get("recipe") or "").strip()
                ):
                    stage_ui_recipes.append(resolve_recipe_path(str(hk["recipe"]).strip(), project))

            stage_hook_issues: List[Dict[str, Any]] = []

            stage_disable_clear = bool(stage.get("disable_popup_clear", False))

            def _make_popup_healer(
                cur_step: int,
                cur_screen: str,
                cur_case_ids: Optional[List[str]],
                out_list: List[Dict[str, Any]],
                disable_clear: bool = False,
            ):
                if stage_disable_clear or disable_clear:
                    return None

                def _heal(desc: str) -> Optional[str]:
                    return _try_self_heal_popup(
                        driver,
                        navigator,
                        desc,
                        dismiss_icons=dismiss_icons,
                        dismiss_texts=dismiss_texts,
                        blocking_keywords=blocking_keywords,
                        forbidden_heal_keywords=forbidden_heal_keywords,
                        mutating_dismiss_texts=mutating_dismiss_texts,
                        run_dir=run_dir,
                        step_no=cur_step,
                        screen_label=cur_screen,
                        case_ids=cur_case_ids,
                        issues_out=out_list,
                    )

                return _heal

            hook_popup_healer = _make_popup_healer(step_no, f"{st_name}(前置)", [], stage_hook_issues)
            try:
                hook_logs.extend(
                    run_hooks(
                        stage.get("before_hooks") or [],
                        stage_name=st_name,
                        phase="before",
                        safety_cfg=cfg.get("safety"),
                        allow_cmd=allow_cmd,
                        non_interactive=non_interactive,
                        project=project,
                        driver=driver,
                        popup_healer=hook_popup_healer,
                    )
                )
            except HookError as hook_exc:
                # If a UI recipe hook failed, try 3-level recovery before failing the stage
                if stage_ui_recipes:
                    rec = recover_to_target(
                        driver,
                        stage_id=st_id,
                        target_desc=f"{st_name} 前置进入",
                        target_anchor=entry_anchor,
                        home_anchor=home_anchor,
                        package=pkg,
                        entry_recipes=stage_ui_recipes,
                        budget=recovery_budget,
                        popup_healer=hook_popup_healer,
                        blocking_keywords=blocking_keywords,
                    )
                    recovery_logs.append(f"[{st_id}/before_hook] {rec.level}: {rec.detail} ({'; '.join(rec.actions)})")
                    if not rec.recovered:
                        if rec.level == "BLOCKED_TUTORIAL":
                            step_no += 1
                            blk_rel = f"images/step_{step_no:02d}_tutorial_blocked.png"
                            (rec.last_img or driver.screencap(max_age_sec=0.0)).convert("RGB").save(run_dir / blk_rel)
                            blk_issue = {
                                "severity": "P1",
                                "source": "stage_entry_gate",
                                "category": "TutorialBlocked",
                                "title": f"强引导/遮罩阻塞前置进入 [{st_name}]: 命中「{rec.blocking_keyword}」",
                                "description": f"{rec.detail}。已保留现场图并跳过本阶段，避免改脏测试号状态。",
                                "confidence": "high",
                                "image_rel": blk_rel,
                            }
                            from device.perf_watcher import PerfSample
                            _append_step_record(
                                steps_data, all_issues, step_no, st_name, f"{st_name}(强引导阻断)",
                                f"BEFORE_HOOK -> BLOCKED ({rec.level})",
                                rec.detail,
                                blk_rel, blk_rel, None, PerfSample(step=step_no, ts=time.time(), stage=st_name),
                                [blk_issue], history[-10:],
                                extra_fields={"case_ids": [], "step_role": "entry_gate", "assertion_status": "BLOCKED"},
                            )
                            print(f"  [BeforeHook][BLOCKED_TUTORIAL] {st_name} 被强引导阻塞，跳过本阶段 ({rec.detail})")
                            continue
                        raise
                else:
                    raise

            for hi in stage_hook_issues:
                all_issues.append(
                    {
                        **hi,
                        "step": step_no,
                        "stage": st_name,
                        "screen_name": f"{st_name}(前置)",
                        "repro_steps": list(history[-10:]),
                    }
                )

            # Stage-entry anchor gate: confirm expected screen before running any step in this stage
            if entry_anchor:
                ok_entry, _hits, miss_entry, entry_img, _prev = wait_for_anchor(driver, entry_anchor)
                if not ok_entry:
                    entry_issues: List[Dict[str, Any]] = []
                    entry_healer = _make_popup_healer(step_no + 1, f"{st_name}(入口校验)", [], entry_issues)
                    rec = recover_to_target(
                        driver,
                        stage_id=st_id,
                        target_desc=st_name,
                        target_anchor=entry_anchor,
                        home_anchor=home_anchor,
                        package=pkg,
                        entry_recipes=stage_ui_recipes,
                        budget=recovery_budget,
                        popup_healer=entry_healer,
                        blocking_keywords=blocking_keywords,
                    )
                    recovery_logs.append(f"[{st_id}/entry_anchor] {rec.level}: {rec.detail} ({'; '.join(rec.actions)})")
                    for ei in entry_issues:
                        all_issues.append(
                            {
                                **ei,
                                "step": step_no,
                                "stage": st_name,
                                "screen_name": f"{st_name}(入口回退)",
                                "repro_steps": list(history[-10:]),
                            }
                        )
                    if not rec.recovered:
                        step_no += 1
                        is_tut = rec.level == "BLOCKED_TUTORIAL"
                        blk_rel = f"images/step_{step_no:02d}_{'tutorial' if is_tut else 'entry'}_blocked.png"
                        (rec.last_img or entry_img).convert("RGB").save(run_dir / blk_rel)
                        blk_issue = {
                            "severity": "P1",
                            "source": "stage_entry_gate",
                            "category": "TutorialBlocked" if is_tut else "StageEntryAnchorMissing",
                            "title": (
                                f"强引导/遮罩阻塞阶段 [{st_name}]: 命中「{rec.blocking_keyword}」"
                                if is_tut
                                else f"阶段入口锚点未命中，已阻断阶段 [{st_name}]: {', '.join(rec.missing_anchors or miss_entry)}"
                            ),
                            "description": (
                                f"{rec.detail}。已保留现场图并跳过本阶段，避免改脏测试号状态。"
                                if is_tut
                                else f"执行三级回退({rec.level})后仍未进入阶段 [{st_name}] 预期界面，已跳过本阶段后续步骤并保留现场图。"
                            ),
                            "confidence": "high",
                            "image_rel": blk_rel,
                        }
                        from device.perf_watcher import PerfSample
                        _append_step_record(
                            steps_data, all_issues, step_no, st_name, f"{st_name}(入口阻断)",
                            f"STAGE_ENTRY_GATE -> BLOCKED ({rec.level})",
                            f"缺失锚点: {', '.join(rec.missing_anchors or miss_entry)}",
                            blk_rel, blk_rel, None, PerfSample(step=step_no, ts=time.time(), stage=st_name),
                            [blk_issue], history[-10:],
                            extra_fields={"case_ids": [], "step_role": "entry_gate", "assertion_status": "BLOCKED"},
                        )
                        print(f"  [StageEntry][BLOCKED] {st_name} 入口锚点未命中，跳过本阶段 ({rec.detail})")
                        continue
                    print(f"  [StageEntry][RECOVERED] {st_name} 通过 {rec.level} 恢复成功")
                else:
                    print(f"  [StageEntry] 阶段入口锚点已确认: {st_name}")

            reset_gfxinfo(driver, pkg)

            flat_steps = _expand_stage_steps(stage.get("steps") or [])
            for item in flat_steps:
                action = str(item.get("action") or "wait").strip().lower()
                wait_sec = float(item.get("wait", 1.2))
                screen_label = str(item.get("screen") or st_name)
                reason = str(item.get("reason") or f"执行 {action}")
                want_audit = bool(item.get("audit", False))
                step_focus = str(item.get("audit_focus") or "")
                step_case_ids = normalize_step_case_ids(item)
                step_role = str(item.get("step_role") or "").strip().lower()

                # Mini autonomous AI explore sub-loop inside a stage
                if action == "ai_explore":
                    sub_steps = int(item.get("steps", 5))
                    sub_goal = str(item.get("goal") or reason)
                    if navigator is None:
                        print(f"  [跳过] ai_explore 需要配置 Gemini API Key（当前无 Key，跳过该子探索）")
                        continue
                    visited: List[str] = []
                    for _ in range(sub_steps):
                        step_no += 1
                        t0 = time.time()
                        raw_rel = f"images/step_{step_no:02d}_raw.png"
                        ann_rel = f"images/step_{step_no:02d}_annotated.png"
                        raw_img = driver.screencap(save_path=run_dir / raw_rel)
                        dec = navigator.decide(raw_img, sub_goal, step_no, step_no + sub_steps, history, visited)
                        if dec.screen_name not in visited:
                            visited.append(dec.screen_name)
                        if dec.action == "tap":
                            tap_tag = f"#{step_no} AI[{dec.target_id}]" if dec.target_id is not None else f"#{step_no} AI"
                            draw_click_marker(raw_img, dec.x, dec.y, label=tap_tag).save(run_dir / ann_rel)
                            driver.tap_norm(dec.x, dec.y)
                            tid_tag = f"[#{dec.target_id} {dec.target_label}] " if dec.target_id is not None else ""
                            act_sum = f"AI-TAP {tid_tag}({dec.x},{dec.y}) · {dec.reason}"
                        elif dec.action == "swipe":
                            draw_click_marker(raw_img, dec.x, dec.y, dec.x2, dec.y2, label=f"#{step_no} AI").save(run_dir / ann_rel)
                            driver.swipe_norm(dec.x, dec.y, dec.x2, dec.y2)
                            act_sum = f"AI-SWIPE · {dec.reason}"
                        elif dec.action == "back":
                            raw_img.save(run_dir / ann_rel)
                            driver.press_back()
                            act_sum = f"AI-BACK · {dec.reason}"
                        else:
                            raw_img.save(run_dir / ann_rel)
                            act_sum = f"AI-{dec.action.upper()} · {dec.reason}"
                        time.sleep(wait_sec)
                        t1 = time.time()
                        perf = collect_perf_sample(driver, pkg, step_no, stage=st_name)
                        perf_samples.append(perf.to_dict())
                        px = auditor.run_pixel_checks(raw_img, prev_img=prev_img)
                        step_issues = _collect_sync_issues(px.issues, watcher.slice_events(t0, t1))
                        history.append(f"[{st_name}] Step {step_no} ({dec.screen_name}): {act_sum}")
                        _append_step_record(
                            steps_data, all_issues, step_no, st_name, dec.screen_name,
                            act_sum, dec.observation, raw_rel, ann_rel, px.diff_mad, perf, step_issues, history[-10:],
                            extra_fields={"case_ids": step_case_ids, **({"step_role": step_role} if step_role else {})},
                        )
                        if enable_vlm_audit and vlm_ready and dec.should_audit:
                            pending_vlm_jobs.append((step_no, st_name, dec.screen_name, step_focus, run_dir / raw_rel, list(history[-10:])))
                        prev_img = raw_img
                        if dec.action == "done":
                            break
                    continue

                # Anchor-driven, coordinate-free atomic screen assertion (ALWAYS captures judgment frame)
                if action == "assert_screen":
                    step_no += 1
                    t0 = time.time()
                    raw_rel = f"images/step_{step_no:02d}_raw.png"
                    ann_rel = raw_rel
                    a_res, raw_img = evaluate_screen_assertion(
                        driver,
                        item,
                        ticket=rule_ticket,
                        save_image_path=run_dir / raw_rel,
                        screenshot_rel=raw_rel,
                        project=project,
                    )
                    t1 = time.time()
                    assertion_results.append({**a_res.to_dict(), "case_ids": step_case_ids or [a_res.case_id], "step": step_no, "stage": st_name})
                    step_log_events = watcher.slice_events(t0, t1)
                    for cid in (step_case_ids or [a_res.case_id]):
                        evidence_records.append(
                            {
                                "case_id": cid,
                                "type": "assertion",
                                "passed": a_res.status == "PASS",
                                "status": a_res.status,
                                "step": step_no,
                                "screen": screen_label,
                                "screenshot_rel": raw_rel,
                                "detail": a_res.action_summary(),
                            }
                        )
                        if bool(item.get("expect_logcat_clean", False)):
                            evidence_records.append(
                                {
                                    "case_id": cid,
                                    "type": "logcat_clean",
                                    "passed": len(step_log_events) == 0,
                                    "status": "PASS" if not step_log_events else "FAIL",
                                    "step": step_no,
                                    "screen": screen_label,
                                    "screenshot_rel": raw_rel,
                                    "detail": "本步窗口 Logcat 0 报错" if not step_log_events else f"本步捕获 {len(step_log_events)} 条日志异常",
                                }
                            )
                    want_perf = bool(item.get("perf", False))
                    if want_perf:
                        perf = collect_perf_sample(driver, pkg, step_no, stage=st_name)
                        perf_samples.append(perf.to_dict())
                    else:
                        from device.perf_watcher import PerfSample
                        perf = PerfSample(step=step_no, ts=t1, stage=st_name)
                    px = auditor.run_pixel_checks(raw_img, prev_img=prev_img)
                    step_issues = _collect_sync_issues(px.issues + a_res.issues, step_log_events)
                    act_sum = a_res.action_summary()
                    obs = (
                        f"用例 {a_res.case_id} ({a_res.ticket}) · 状态 {a_res.status} · "
                        f"锚点 {'命中' if a_res.anchor_matched else '缺失'} · 亮度 {px.mean_luma}"
                    )
                    history.append(f"[{st_name}] Step {step_no} ({screen_label}): {act_sum}")
                    _append_step_record(
                        steps_data, all_issues, step_no, st_name, screen_label,
                        act_sum, obs, raw_rel, ann_rel, px.diff_mad, perf, step_issues, history[-10:],
                        extra_fields={
                            "ticket": a_res.ticket,
                            "case_id": a_res.case_id,
                            "case_ids": step_case_ids or [a_res.case_id],
                            "assertion_status": a_res.status,
                            "forced_screenshot": a_res.forced_screenshot,
                        },
                    )
                    print(f"  [Step {step_no:02d}] {screen_label} | {act_sum} | {t1 - t0:.1f}s")

                    vlm_focus_parts = [p for p in [step_focus] + a_res.vlm_checks if p]
                    should_vlm = bool(item.get("audit", bool(a_res.vlm_checks)))
                    if enable_vlm_audit and vlm_ready and should_vlm:
                        pending_vlm_jobs.append(
                            (
                                step_no,
                                st_name,
                                f"{a_res.case_id} {screen_label}",
                                "\n".join(vlm_focus_parts),
                                run_dir / raw_rel,
                                list(history[-10:]),
                            )
                        )
                    prev_img = raw_img
                    continue

                # Deterministic fast action execution (zero LLM wait!)
                step_no += 1
                t0 = time.time()
                want_capture = bool(item.get("capture", True))
                want_perf = bool(item.get("perf", want_capture))
                raw_rel = f"images/step_{step_no:02d}_raw.png" if want_capture else ""
                ann_rel = raw_rel

                # Perform action first when capture_after=True (default for fast inspection macros)
                capture_after = bool(item.get("capture_after", True))
                pre_img = None
                if want_capture and not capture_after:
                    pre_img = driver.screencap(save_path=run_dir / raw_rel)

                action_issues: List[dict] = []
                step_aborted = False
                step_popup_healer = _make_popup_healer(
                    step_no,
                    screen_label,
                    step_case_ids,
                    action_issues,
                    disable_clear=bool(item.get("disable_popup_clear", False)),
                )

                def _exec_with_recovery(fn, desc: str):
                    try:
                        return fn()
                    except (LookupError, TimeoutError) as first_exc:
                        if not bool(item.get("self_heal", True)):
                            raise
                        rec = recover_to_target(
                            driver,
                            stage_id=st_id,
                            target_desc=desc,
                            target_anchor=entry_anchor,
                            home_anchor=home_anchor,
                            package=pkg,
                            entry_recipes=stage_ui_recipes,
                            budget=recovery_budget,
                            popup_healer=step_popup_healer,
                            blocking_keywords=blocking_keywords,
                        )
                        recovery_logs.append(
                            f"[{st_id}/step_{step_no:02d}] {rec.level}: {rec.detail} ({'; '.join(rec.actions)})"
                        )
                        if rec.recovered:
                            print(f"    [Recovery][{rec.level}] {rec.detail}，重试本步")
                            return fn()
                        raise first_exc

                try:
                    if action == "tap":
                        x, y = int(item["x"]), int(item["y"])
                        driver.tap_norm(x, y)
                        act_sum = f"TAP ({x}, {y}) · {reason}"
                        time.sleep(wait_sec)
                    elif action == "tap_text":
                        target_text = str(item.get("text") or "")
                        near_text = item.get("near")
                        reg = tuple(item["region"]) if item.get("region") else None
                        offset = tuple(item.get("offset") or (0, 0))
                        timeout_sec = float(item.get("timeout", 5.0))
                        m = _exec_with_recovery(
                            lambda: ocr_tap_text(
                                driver,
                                target_text,
                                timeout=timeout_sec,
                                wait_after=wait_sec,
                                near=str(near_text) if near_text else None,
                                region=reg,
                                index=int(item.get("index", 0)),
                                exact=bool(item.get("exact", False)),
                                offset=(int(offset[0]), int(offset[1])),
                            ),
                            target_text,
                        )
                        act_sum = f"TAP_TEXT '{target_text}' -> ({m.cx}, {m.cy}) · {reason}"
                    elif action == "wait_text":
                        target_text = item.get("text") or ""
                        timeout_sec = float(item.get("timeout", 15.0))

                        def _do_wait_text():
                            found = ocr_wait_text(driver, target_text, timeout=timeout_sec)
                            if found is None:
                                raise TimeoutError(f"wait_text 超时({timeout_sec}s)未出现目标文字: {target_text!r}")
                            return found

                        m = _exec_with_recovery(_do_wait_text, str(target_text))
                        act_sum = f"WAIT_TEXT '{target_text}' OK ({m.cx}, {m.cy}) · {reason}"
                        if wait_sec > 0:
                            time.sleep(wait_sec)
                    elif action == "assert_text":
                        target_text = str(item.get("text") or "")
                        should_exist = bool(item.get("should_exist", True))
                        reg = tuple(item["region"]) if item.get("region") else None
                        ok, m = ocr_assert_text(
                            driver,
                            target_text,
                            should_exist=should_exist,
                            timeout=float(item.get("timeout", 3.0)),
                            region=reg,
                        )
                        act_sum = f"ASSERT_TEXT '{target_text}' ({'存在' if should_exist else '不存在'}) -> {'PASS' if ok else 'FAIL'} · {reason}"
                        for cid in step_case_ids:
                            evidence_records.append(
                                {
                                    "case_id": cid,
                                    "type": "assertion",
                                    "passed": bool(ok),
                                    "status": "PASS" if ok else "FAIL",
                                    "step": step_no,
                                    "screen": screen_label,
                                    "screenshot_rel": raw_rel,
                                    "detail": act_sum,
                                }
                            )
                        if not ok:
                            action_issues.append(
                                {
                                    "severity": str(item.get("severity") or "P1"),
                                    "source": "ocr_assert",
                                    "category": "TextAssertionFailed",
                                    "title": f"文字断言失败: 预期{'存在' if should_exist else '不存在'} '{target_text}'",
                                    "description": f"在界面 [{screen_label}] 执行纯黑盒文字断言失败：{reason}",
                                    "confidence": "high",
                                }
                            )
                    elif action == "tap_icon":
                        icon_name = str(item.get("icon") or "")
                        reg = tuple(item["region"]) if item.get("region") else None
                        offset = tuple(item.get("offset") or (0, 0))
                        m = _exec_with_recovery(
                            lambda: img_tap_icon(
                                driver,
                                icon_name,
                                timeout=float(item.get("timeout", 5.0)),
                                wait_after=wait_sec,
                                threshold=float(item.get("threshold", 0.78)),
                                region=reg,
                                offset=(int(offset[0]), int(offset[1])),
                            ),
                            f"图标:{icon_name}",
                        )
                        act_sum = f"TAP_ICON '{icon_name}' (score={m.score:.2f}) -> ({m.cx}, {m.cy}) · {reason}"
                    elif action == "wait_icon":
                        icon_name = str(item.get("icon") or "")
                        reg = tuple(item["region"]) if item.get("region") else None
                        timeout_sec = float(item.get("timeout", 12.0))

                        def _do_wait_icon():
                            found = img_wait_icon(
                                driver,
                                icon_name,
                                timeout=timeout_sec,
                                threshold=float(item.get("threshold", 0.78)),
                                region=reg,
                            )
                            if found is None:
                                raise TimeoutError(f"wait_icon 超时({timeout_sec}s)未找到图标: '{icon_name}'")
                            return found

                        m = _exec_with_recovery(_do_wait_icon, f"图标:{icon_name}")
                        act_sum = f"WAIT_ICON '{icon_name}' OK ({m.cx}, {m.cy}) · {reason}"
                        if wait_sec > 0:
                            time.sleep(wait_sec)
                    elif action == "swipe":
                        x, y, x2, y2 = int(item["x"]), int(item["y"]), int(item["x2"]), int(item["y2"])
                        driver.swipe_norm(x, y, x2, y2, duration_ms=int(item.get("duration_ms", 350)))
                        act_sum = f"SWIPE ({x},{y})→({x2},{y2}) · {reason}"
                        time.sleep(wait_sec)
                    elif action == "back":
                        driver.press_back()
                        act_sum = f"BACK · {reason}"
                        time.sleep(wait_sec)
                    elif action == "restart_app":
                        driver.restart_app(pkg, wait_sec=max(2.0, wait_sec))
                        act_sum = f"RESTART {pkg} · {reason}"
                    else:
                        act_sum = f"WAIT {wait_sec}s · {reason}"
                        time.sleep(wait_sec)
                except (LookupError, TimeoutError) as step_exc:
                    step_aborted = True
                    fail_rel = raw_rel or f"images/step_{step_no:02d}_failed.png"
                    driver.screencap(save_path=run_dir / fail_rel)
                    act_sum = f"{action.upper()} FAILED (三级回退后仍失败) · {step_exc}"
                    action_issues.append(
                        {
                            "severity": "P1",
                            "source": "step_execution",
                            "category": "StepExecutionFailed",
                            "title": f"步骤执行失败({action}): {screen_label}",
                            "description": f"{step_exc}（已触发三级回退仍无法恢复，已强制留图并安全终止本阶段）",
                            "confidence": "high",
                            "image_rel": fail_rel,
                            "case_ids": step_case_ids,
                        }
                    )
                    want_capture = False
                    from device.perf_watcher import PerfSample
                    _append_step_record(
                        steps_data, all_issues, step_no, st_name, screen_label,
                        act_sum, "步骤失败并中止本阶段（已保留现场图）", fail_rel, fail_rel, None,
                        PerfSample(step=step_no, ts=time.time(), stage=st_name),
                        _collect_sync_issues(action_issues, watcher.slice_events(t0, time.time())),
                        history[-10:],
                        extra_fields={"case_ids": step_case_ids, **({"step_role": step_role} if step_role else {})},
                    )
                    print(f"  [Step {step_no:02d}][FAIL] {screen_label} | {act_sum}")
                    break

                t1 = time.time()
                step_log_events = watcher.slice_events(t0, t1)
                step_proto_events = watcher.slice_protocols(t0, t1)
                if bool(item.get("expect_logcat_clean", False)) and step_case_ids:
                    for cid in step_case_ids:
                        evidence_records.append(
                            {
                                "case_id": cid,
                                "type": "logcat_clean",
                                "passed": len(step_log_events) == 0,
                                "status": "PASS" if not step_log_events else "FAIL",
                                "step": step_no,
                                "screen": screen_label,
                                "screenshot_rel": raw_rel,
                                "detail": "本步窗口 Logcat 0 报错" if not step_log_events else f"本步捕获 {len(step_log_events)} 条日志异常",
                            }
                        )
                step_extra = {
                    "case_ids": step_case_ids,
                    **({"step_role": step_role} if step_role else {}),
                    **({"protocols": [p.to_dict() for p in step_proto_events]} if step_proto_events else {}),
                }
                if not want_capture:
                    step_issues = _collect_sync_issues(action_issues, step_log_events, step_proto_events)
                    history.append(f"[{st_name}] Step {step_no} ({screen_label}): {act_sum}")
                    from device.perf_watcher import PerfSample
                    dummy_perf = PerfSample(step=step_no, ts=t1, stage=st_name)
                    _append_step_record(
                        steps_data, all_issues, step_no, st_name, screen_label,
                        act_sum, "快速过渡步（跳过截屏与性能采样以提速）", "", "", None, dummy_perf, step_issues, history[-10:],
                        extra_fields=step_extra,
                    )
                    print(f"  [Step {step_no:02d}] {screen_label} | {act_sum} | FAST ({t1 - t0:.1f}s)")
                    continue

                raw_img = (
                    driver.screencap(save_path=run_dir / raw_rel, full_res=bool(want_audit))
                    if capture_after
                    else pre_img
                )
                assert raw_img is not None
                if action == "tap" and not capture_after:
                    ann_rel = f"images/step_{step_no:02d}_annotated.png"
                    draw_click_marker(raw_img, int(item["x"]), int(item["y"]), label=f"#{step_no} TAP").save(run_dir / ann_rel)

                if want_perf:
                    perf = collect_perf_sample(driver, pkg, step_no, stage=st_name)
                    perf_samples.append(perf.to_dict())
                else:
                    from device.perf_watcher import PerfSample
                    perf = PerfSample(step=step_no, ts=t1, stage=st_name)
                px = auditor.run_pixel_checks(raw_img, prev_img=prev_img)
                step_issues = _collect_sync_issues(px.issues + action_issues, step_log_events, step_proto_events)

                obs = f"亮度 {px.mean_luma} · FPS {perf.est_fps or '-'} · Jank {perf.janky_pct if perf.janky_pct is not None else '-'}% · 温度 {perf.battery_temp_c or '-'}°C"
                history.append(f"[{st_name}] Step {step_no} ({screen_label}): {act_sum}")
                _append_step_record(
                    steps_data, all_issues, step_no, st_name, screen_label,
                    act_sum, obs, raw_rel, ann_rel, px.diff_mad, perf, step_issues, history[-10:],
                    extra_fields=step_extra,
                )
                print(f"  [Step {step_no:02d}] {screen_label} | {act_sum} | {time.time() - t0:.1f}s | PSS={perf.pss_mb}MB")

                if enable_vlm_audit and vlm_ready and want_audit:
                    pending_vlm_jobs.append((step_no, st_name, screen_label, step_focus, run_dir / raw_rel, list(history[-10:])))

                prev_img = raw_img

            hook_logs.extend(
                run_hooks(
                    stage.get("after_hooks") or [],
                    stage_name=st_name,
                    phase="after",
                    safety_cfg=cfg.get("safety"),
                    allow_cmd=allow_cmd,
                    non_interactive=non_interactive,
                    project=project,
                )
            )
    finally:
        watcher.stop()
        driver.stop_scrcpy_stream()

    # Concurrent batch VLM visual auditing (huge speedup!)
    if pending_vlm_jobs and enable_vlm_audit and vlm_ready:
        print(f"\n[Playbook] 采图完毕，启动 {min(audit_workers, len(pending_vlm_jobs))} 线程并发审图（共 {len(pending_vlm_jobs)} 张关键帧）...")

        def _audit_one(job: Tuple[int, str, str, str, Path, List[str]]):
            s_no, st_nm, sc_nm, focus, img_p, repro = job
            img = Image.open(img_p).convert("RGB")
            try:
                found = auditor.run_vlm_audit(img, screen_name=f"{st_nm} / {sc_nm}", extra_hint=focus)
                return s_no, st_nm, sc_nm, f"images/{img_p.name}", repro, found, None
            except VisionApiError as e:
                return s_no, st_nm, sc_nm, f"images/{img_p.name}", repro, [], str(e)

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, audit_workers)) as pool:
            for s_no, st_nm, sc_nm, img_rel, repro, found, err in pool.map(_audit_one, pending_vlm_jobs):
                if err:
                    print(f"  [!] Step #{s_no} 并发审图失败: {err}")
                    continue
                for it in found:
                    all_issues.append(
                        {
                            **it,
                            "step": s_no,
                            "stage": st_nm,
                            "screen_name": sc_nm,
                            "image_rel": img_rel,
                            "repro_steps": repro,
                        }
                    )
                if found:
                    for sd in steps_data:
                        if sd["step"] == s_no:
                            sd["issue_count"] = int(sd.get("issue_count", 0)) + len(found)

    # Evaluate performance redlines (memory leak slope, severe jank, thermal)
    perf_issues = evaluate_perf_redlines(
        perf_samples,
        max_jank_pct=float(perf_cfg.get("max_jank_pct", 15.0)),
        leak_growth_mb=float(perf_cfg.get("leak_growth_mb", 80.0)),
        max_temp_c=float(perf_cfg.get("max_temp_c", 44.0)),
    )
    all_issues.extend(perf_issues)
    baseline_path = project.baseline_file if project is not None else None
    new_issues, known_issues, baseline_diff = classify_issues_against_baseline(all_issues, baseline_path=baseline_path)
    all_issues = new_issues + known_issues

    run_data = {
        "run_id": run_id,
        "meta": {
            "ticket": rule_ticket,
            "rule_name": rule_name,
            "schema_version": validation["schema_version"],
            "goal": f"[规则模式] {rule_desc}",
            "device_serial": dev.serial,
            "device_model": dev.model,
            "package": pkg,
            "session_identity": watcher.snapshot_identity(),
            "model": client.model if (enable_vlm_audit and vlm_ready) else "混合提速采集 + 本地硬哨兵/性能红线",
            "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "duration_sec": round(time.time() - t_run_start, 1),
            "declared_case_ids": declared_case_ids,
            "declared_cases": declared_cases,
            "hook_logs": hook_logs,
            "recovery_logs": recovery_logs,
        },
        "baseline_diff": baseline_diff,
        "memory_samples": [{"step": p["step"], "pss_mb": p["pss_mb"]} for p in perf_samples if p.get("pss_mb") is not None],
        "perf_samples": perf_samples,
        "assertion_results": assertion_results,
        "evidence_records": evidence_records,
        "protocol_events": [p.to_dict() for p in watcher.all_protocols()],
        "steps": steps_data,
        "issues": all_issues,
    }
    (run_dir / "summary.json").write_text(json.dumps(run_data, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path = render_html_report(run_data, run_dir / "report.html")
    share_path = render_html_report(run_data, run_dir / "report_share.html", embed_images=True)
    print(
        f"\n[Playbook] 规则执行完毕！共 {len(steps_data)} 步，耗时 {run_data['meta']['duration_sec']}s，"
        f"新增异常 {baseline_diff['new_count']} 条 / 已知基线 {baseline_diff['known_count']} 条。"
    )
    print(f"[Playbook] 终审报告:     {report_path}")
    print(f"[Playbook] 单文件分享版: {share_path}")
    return report_path


def _collect_sync_issues(pixel_issues: List[dict], log_events: list, proto_events: Optional[list] = None) -> List[dict]:
    out = list(pixel_issues or [])
    proto_errs = [p for p in (proto_events or []) if getattr(p, "kind", "") == "error"]
    if log_events:
        top_sev = "P0" if any(e.severity == "P0" for e in log_events) else "P1"
        if proto_errs and top_sev != "P0":
            first_err = proto_errs[0]
            title = f"接口报错 [code={first_err.code or '?'}]: {first_err.cmd}"
            if len(proto_errs) > 1:
                title += f"（本步共 {len(proto_errs)} 次）"
        else:
            title = f"捕获 {len(log_events)} 条运行时错误 ({log_events[0].category})"
        out.append(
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
    elif proto_errs:
        first_err = proto_errs[0]
        out.append(
            {
                "severity": "P1",
                "source": "protocol",
                "category": "NetworkError",
                "title": f"接口报错 [code={first_err.code or '?'}]: {first_err.cmd}",
                "description": first_err.raw[:240],
                "confidence": "high",
                "log_snippet": [f"[ERR][{p.code}] {p.cmd} | {p.raw}" for p in proto_errs[:15]],
            }
        )
    return out


def _append_step_record(
    steps_data: List[Dict[str, Any]],
    all_issues: List[Dict[str, Any]],
    step_no: int,
    stage_name: str,
    screen_name: str,
    action_summary: str,
    observation: str,
    raw_rel: str,
    ann_rel: str,
    diff_mad: Optional[float],
    perf: Any,
    step_issues: List[dict],
    repro: List[str],
    extra_fields: Optional[Dict[str, Any]] = None,
) -> None:
    for it in step_issues:
        all_issues.append(
            {
                **it,
                "step": step_no,
                "stage": stage_name,
                "screen_name": screen_name,
                "image_rel": it.get("image_rel") or ann_rel,
                "repro_steps": list(repro),
            }
        )
    rec: Dict[str, Any] = {
        "step": step_no,
        "stage": stage_name,
        "screen_name": screen_name,
        "action_summary": action_summary,
        "observation": observation,
        "raw_rel": raw_rel,
        "annotated_rel": ann_rel,
        "diff_mad": diff_mad,
        "memory_mb": perf.pss_mb,
        "est_fps": perf.est_fps,
        "janky_pct": perf.janky_pct,
        "battery_temp_c": perf.battery_temp_c,
        "issue_count": len(step_issues),
    }
    if extra_fields:
        rec.update(extra_fields)
    steps_data.append(rec)
