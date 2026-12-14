"""Outsourced Batch Visual Auditor & QA Acceptance Report Builder.

Delegates BOTH heavy workloads to the OpenAI-compatible LLM/VLM endpoint configured in `.env.local`:
  1. Concurrent batch visual auditing over all real-device screenshots (Vision model)
  2. Evidence fusion & structured acceptance report generation (Text/Report model)

Outputs (saved into --out-dir or --run-dir):
  - audit_summary.json   : Compact pure-text JSON of every audited screenshot + pixel/logcat checks
  - report_data.json     : Structured acceptance verdict, bug list, case-by-case results
  - acceptance_report.md : Polished Markdown acceptance report with verified clickable file:/// links
  - summary.json / report.html / report_share.html : Interactive Final-Review Dashboard

Usage:
  py build_report.py --run-dir runs/rule_demo_1001_xxx --cases runs/cases_xxx/case_matrix.json
  py build_report.py --images-dir path/to/screenshots --ticket TICKET-1001 --evidence logcat.txt --focus "重点查开发水印与裁切"
  py build_report.py --run-dir runs/audit_20261205_111651 --skip-vlm --ticket TICKET-1001
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import shutil
import sys
import time
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from brain.gemini_client import GeminiClient, VisionApiError
from brain.visual_auditor import VisualAuditor
from device.logcat_watcher import DEFAULT_P0_PATTERNS, DEFAULT_P1_PATTERNS
from engine.project import ProjectError, add_project_arg, get_runs_dir, load_settings
from report.html_reporter import render_html_report


ROOT = Path(__file__).resolve().parent
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")
SEVERITY_ORDER = {"P0": 0, "P1": 1, "P2": 2}
DETERMINISTIC_EVIDENCE_TYPES = frozenset({"assertion", "numeric_diff", "persistence", "logcat_clean"})

REPORT_SYSTEM_PROMPT = """你是一名严谨、客观、零容忍假过的资深手游 QA 负责人。
你的任务是根据【批量视觉审片 JSON 摘要】、【测试用例矩阵（如有）】、【实机客观证据（OCR/相册落盘/包名/数据库数值/Logcat报错）】综合生成一份结构化、可直接对外汇报与提单的验收报告 JSON。

## 严格判定铁律（绝对不能违反）
1. **严禁假过**：
   - 只有在客观证据（截图 `screen_summary`、OCR/相册/数值校验、`logcat` 无异常）中明确看到验证通过，才能判 `PASS`。
   - 发现明确缺陷、报错日志、落盘失败、水印污染、视觉裁切/遮挡或逻辑不符，必须判 `FAIL`，并登记进 `bugs`。
   - 因环境/账号/前置条件受限无法执行，判 `BLOCKED`；本次完全未覆盖的用例，必须如实判 `NOT_TESTED`。
2. **严禁编造文件名**：`evidence_files`、`screenshot_files`、`manual_double_check_screenshots` 中填写的文件名**必须 100% 来自输入中已提供的截图 `filename`**，不得杜撰！
3. **重视隐性报错**：凡是 Logcat 证据中出现明确 Error/Exception/SDK 失败（例如前端无提示但后台报错），必须单独提炼为独立 Bug（通常 P1），绝不遗漏。
4. **反误报复核清单**：在 `manual_double_check_screenshots` 中只挑出 **最多 3 张**最关键的 FAIL 或存在视觉争议的截图文件名，供主控/人工做 10 秒最终复核；如果没有缺陷或争议则留空数组 `[]`。
5. **总验收结论口径**：
   - `FAIL`：存在任一 P0 Bug，或存在阻塞主流程/核心验收目标的 P1 Bug；
   - `CONDITIONAL_PASS`：核心主流程通过，仅存在 P2 视觉/文案瑕疵，或少量次要分支未测/受阻；
   - `PASS`：所有核心与已执行用例全部通过，无 P0/P1/P2 缺陷；
   - `BLOCKED`：因环境/前置阻断，核心流程完全无法验收。

## 严格输出 JSON 结构
{
  "verdict": "PASS | CONDITIONAL_PASS | FAIL | BLOCKED",
  "verdict_reason": "一句话给出明确验收定性与核心依据",
  "executive_summary": [
    "要点1（覆盖范围与关键通过项）",
    "要点2（核心阻断/缺陷汇总）",
    "要点3（未测边界或上线风险提示）"
  ],
  "bugs": [
    {
      "bug_id": "BUG-01",
      "severity": "P0 | P1 | P2",
      "category": "Functional | LogcatError | ModelRender | UILayout | Localization | AssetPersistence | Other",
      "title": "精炼问题标题（25字以内）",
      "description": "现象、影响范围与客观依据",
      "repro_steps": ["步骤1", "步骤2"],
      "expected": "预期结果",
      "actual": "实际表现",
      "evidence_files": ["必须匹配输入的 filename"],
      "log_evidence": "相关 logcat 关键报错摘录（无则留空）",
      "teambition_copy": "可直接复制提交到 Teambition/Jira 的完整规范提单文本"
    }
  ],
  "case_results": [
    {
      "case_id": "TC-001（若无用例矩阵则用 CHK-001）",
      "module": "所属模块/测试点",
      "title": "用例或检查项标题",
      "status": "PASS | FAIL | BLOCKED | NOT_TESTED | NEEDS_REVIEW",
      "evidence_summary": "客观实机依据或未测/失败原因",
      "screenshot_files": ["关联截图 filename（无则空数组）"]
    }
  ],
  "untested_and_risks": [
    "未测试场景 / 受阻原因 / 建议补测动作"
  ],
  "manual_double_check_screenshots": [
    "最值得人工/主控复核的 1~3 张关键截图 filename"
  ]
}
"""


def load_config(config_path: Path) -> Dict[str, Any]:
    if config_path.exists():
        return json.loads(config_path.read_text(encoding="utf-8"))
    example = ROOT / "config.example.json"
    if example.exists():
        return json.loads(example.read_text(encoding="utf-8"))
    return {}


def _safe_slug(text: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z_\-\u4e00-\u9fff]+", "_", (text or "").strip())
    return cleaned.strip("_")[:48] or "qa"


def _to_file_uri(path: Path) -> str:
    return "file:///" + str(path.resolve()).replace("\\", "/")


def _discover_screenshots(images_dir: Path) -> List[Path]:
    """Find screenshots in a folder while skipping *_grid and duplicate *_annotated frames."""
    if not images_dir.exists() or not images_dir.is_dir():
        return []
    all_imgs = sorted(
        [p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS],
        key=lambda p: p.name.lower(),
    )
    raw_stems = {
        p.stem[:-4].lower()
        for p in all_imgs
        if p.stem.lower().endswith("_raw")
    }
    selected: List[Path] = []
    for p in all_imgs:
        low = p.stem.lower()
        if low.endswith("_grid"):
            continue
        if low.endswith("_annotated") and low[:-10] in raw_stems:
            continue
        selected.append(p)
    return selected


def _scan_logcat_text(text: str, source_name: str, limit: int = 30) -> List[Dict[str, str]]:
    """Extract P0/P1 error lines from a raw logcat text file using device/logcat_watcher patterns."""
    found: List[Dict[str, str]] = []
    seen = set()
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(("I/", "D/", "V/")) and not any(
            k in line for k in ("Exception", "FATAL", "ANR in", "NetWorkError", "Error")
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
            sig = line[:160]
            if sig in seen:
                continue
            seen.add(sig)
            found.append(
                {
                    "severity": matched[0],
                    "category": matched[1],
                    "source_file": source_name,
                    "line": line[:260],
                }
            )
            if len(found) >= limit:
                break
    return found


def _collect_evidence_bundle(
    run_dir: Optional[Path],
    explicit_evidence: List[str],
    max_per_file_chars: int = 6000,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    """Load explicit and auto-discovered evidence files + extract logcat errors."""
    files_to_read: List[Path] = []
    seen_paths = set()

    for fp in explicit_evidence:
        p = Path(fp)
        if p.exists() and p.is_file():
            rp = str(p.resolve()).lower()
            if rp not in seen_paths:
                seen_paths.add(rp)
                files_to_read.append(p)

    if run_dir and run_dir.exists():
        skip_names = {"summary.json", "audit_summary.json", "report_data.json", "kb_loaded.json", "acceptance_report.md"}
        for p in sorted(run_dir.iterdir()):
            if not p.is_file() or p.name.lower() in skip_names:
                continue
            if p.suffix.lower() in (".json", ".txt", ".log", ".md"):
                rp = str(p.resolve()).lower()
                if rp not in seen_paths:
                    seen_paths.add(rp)
                    files_to_read.append(p)

    evidence_items: List[Dict[str, Any]] = []
    log_errors: List[Dict[str, str]] = []

    for p in files_to_read:
        raw = p.read_text(encoding="utf-8-sig", errors="replace").strip()
        if not raw:
            continue
        is_log = p.suffix.lower() == ".log" or "logcat" in p.name.lower()
        if is_log:
            errs = _scan_logcat_text(raw, p.name)
            log_errors.extend(errs)
            evidence_items.append(
                {
                    "file": p.name,
                    "type": "logcat",
                    "matched_errors": len(errs),
                    "preview": "\n".join(f"[{e['severity']}][{e['category']}] {e['line']}" for e in errs[:20])
                    if errs
                    else raw[: min(len(raw), 1500)],
                }
            )
        else:
            snippet = raw if len(raw) <= max_per_file_chars else (raw[:max_per_file_chars] + "\n...(证据过长已截断)")
            evidence_items.append({"file": p.name, "type": p.suffix.lower().lstrip("."), "content": snippet})

    return evidence_items, log_errors


def _extract_cases_from_markdown(raw: str) -> List[Dict[str, Any]]:
    """Best-effort extraction of individual cases from a Markdown table or bullet list without truncating."""
    cases: List[Dict[str, Any]] = []
    seen = set()
    # Match Markdown table rows like: | T01 | ... | or | TC-001 | ... |
    for ln in raw.splitlines():
        s = ln.strip()
        if not s.startswith("|"):
            continue
        cols = [c.strip() for c in s.strip("|").split("|")]
        if len(cols) >= 2:
            cid = cols[0].strip("`* ")
            if re.fullmatch(r"(?:TC[-_]?\d+|T\d{2,}|CASE[-_]?\d+)", cid, re.IGNORECASE):
                if cid not in seen:
                    seen.add(cid)
                    cases.append(
                        {
                            "id": cid,
                            "title": cols[1] if len(cols) > 1 else "",
                            "expected": " | ".join(cols[2:]) if len(cols) > 2 else "",
                        }
                    )
    return cases


def _load_cases_input(cases_path_str: str) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]], str]:
    """Load case_matrix.json or markdown cases file WITHOUT silent truncation."""
    if not cases_path_str:
        return None, [], ""
    p = Path(cases_path_str)
    if not p.exists():
        raise FileNotFoundError(f"用例文件不存在: {p}")
    raw = p.read_text(encoding="utf-8-sig", errors="replace").strip()
    if p.suffix.lower() == ".json":
        obj = json.loads(raw)
        compact_cases = [
            {
                "id": str(c.get("id") or "").strip(),
                "priority": c.get("priority"),
                "dimension": c.get("dimension"),
                "module": c.get("module"),
                "title": c.get("title"),
                "expected": c.get("expected"),
                "verification_evidence": c.get("verification_evidence"),
            }
            for c in (obj.get("cases") or [])
            if isinstance(c, dict)
        ]
        return obj, compact_cases, ""
    md_cases = _extract_cases_from_markdown(raw)
    return None, md_cases, raw


def _batch_cases_for_prompt(
    cases_list: List[Dict[str, Any]],
    max_batch_chars: int = 48000,
    max_batch_cases: int = 60,
) -> List[List[Dict[str, Any]]]:
    """Split cases into batches of COMPLETE case objects so trailing cases are never truncated.

    Enforces dual guards: both `max_batch_chars` (input budget) and `max_batch_cases`
    (output token safety so JSON `case_results` never overflows `max_tokens`).
    """
    if not cases_list:
        return []
    batches: List[List[Dict[str, Any]]] = []
    cur: List[Dict[str, Any]] = []
    cur_len = 2  # []
    for item in cases_list:
        item_str = json.dumps(item, ensure_ascii=False)
        item_len = len(item_str) + 4
        hit_char_limit = max_batch_chars > 0 and (cur_len + item_len > max_batch_chars)
        hit_case_limit = max_batch_cases > 0 and (len(cur) >= max_batch_cases)
        if cur and (hit_char_limit or hit_case_limit):
            batches.append(cur)
            cur = [item]
            cur_len = 2 + item_len
        else:
            cur.append(item)
            cur_len += item_len
    if cur:
        batches.append(cur)
    return batches


def _batch_markdown_chunks(raw_md: str, max_batch_chars: int = 48000) -> List[str]:
    """Split plain markdown cases on line boundaries without dropping tail content."""
    if not raw_md.strip():
        return []
    if len(raw_md) <= max_batch_chars:
        return [raw_md]
    chunks: List[str] = []
    cur_lines: List[str] = []
    cur_len = 0
    for ln in raw_md.splitlines(keepends=True):
        if cur_lines and cur_len + len(ln) > max_batch_chars:
            chunks.append("".join(cur_lines))
            cur_lines = [ln]
            cur_len = len(ln)
        else:
            cur_lines.append(ln)
            cur_len += len(ln)
    if cur_lines:
        chunks.append("".join(cur_lines))
    return chunks


def _can_reuse_existing_summary(summary_data: Dict[str, Any], images: List[Path], reaudit: bool) -> bool:
    if reaudit or not summary_data:
        return False
    model_str = str((summary_data.get("meta") or {}).get("model") or "")
    if not model_str or "仅本地" in model_str or "Probe" in model_str or "混合提速采集" in model_str:
        return False
    steps = summary_data.get("steps") or []
    return len(steps) > 0 and (len(images) == 0 or len(steps) >= len(images))


def run_batch_visual_audit(
    images: List[Path],
    out_dir: Path,
    vision_client: Optional[GeminiClient],
    focus: str,
    workers: int,
    skip_vlm: bool,
    existing_summary: Optional[Dict[str, Any]] = None,
    reaudit: bool = False,
    source_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run concurrent pixel + VLM audit across all screenshots, returning compact audit_summary."""
    t0 = time.time()
    out_img_dir = out_dir / "images"
    out_img_dir.mkdir(parents=True, exist_ok=True)

    # Reuse existing VLM audit if requested / already complete and not --reaudit
    if existing_summary and (skip_vlm or _can_reuse_existing_summary(existing_summary, images, reaudit)):
        base_dir = source_dir or out_dir
        issues_by_step: Dict[int, List[Dict[str, Any]]] = {}
        for it in existing_summary.get("issues") or []:
            s = int(it.get("step") or 0)
            issues_by_step.setdefault(s, []).append(it)

        records: List[Dict[str, Any]] = []
        for idx, st in enumerate(existing_summary.get("steps") or [], start=1):
            step_no = int(st.get("step") or idx)
            recorded_rel = str(st.get("raw_rel") or st.get("annotated_rel") or "").strip()
            img_p = (base_dir / recorded_rel) if recorded_rel else None
            has_screenshot = bool(img_p and img_p.exists() and img_p.is_file())
            rel = ""
            if has_screenshot and img_p is not None:
                dst_p = out_img_dir / img_p.name
                if img_p.resolve() != dst_p.resolve():
                    shutil.copy2(img_p, dst_p)
                rel = f"images/{dst_p.name}"
                img_p = dst_p
            else:
                img_p = None
            screen_name = str(st.get("screen_name") or (img_p.name if img_p else f"Step #{step_no}"))
            fname = img_p.name if img_p else ""
            step_issues = issues_by_step.get(step_no, [])
            records.append(
                {
                    "index": step_no,
                    "screen_name": screen_name,
                    "has_screenshot": has_screenshot,
                    "missing_recorded_file": bool(recorded_rel and not has_screenshot),
                    "filename": fname,
                    "rel_path": rel,
                    "abs_path": str(img_p.resolve()) if has_screenshot and img_p else "",
                    "file_uri": _to_file_uri(img_p) if has_screenshot and img_p else "",
                    "observation": str(st.get("observation") or ""),
                    "action_summary": str(st.get("action_summary") or ""),
                    "passed": len(step_issues) == 0,
                    "screen_summary": str(st.get("screen_summary") or st.get("observation") or screen_name),
                    "issues": step_issues,
                }
            )
        return {
            "reused_existing_summary": True,
            "vision_model": str((existing_summary.get("meta") or {}).get("model") or "reused"),
            "duration_sec": 0.0,
            "total_steps": len(records),
            "total_images": sum(1 for r in records if r.get("has_screenshot")),
            "images_with_issues": sum(1 for r in records if r["issues"]),
            "total_issues": sum(len(r["issues"]) for r in records),
            "records": records,
            "extra_issues": [
                it for it in (existing_summary.get("issues") or []) if int(it.get("step") or 0) <= 0
            ],
        }

    use_vlm = (not skip_vlm) and (vision_client is not None) and vision_client.is_configured()
    auditor = VisualAuditor(client=vision_client if use_vlm else None, custom_focus=focus or "")

    print(
        f"[BuildReport][Audit] 发现 {len(images)} 张实机截图 | "
        f"中转视觉模型: {vision_client.model if use_vlm and vision_client else '关闭(仅本地像素哨兵)'} | "
        f"并发线程: {workers}"
    )

    def _audit_one(idx_and_path: Tuple[int, Path]) -> Dict[str, Any]:
        idx, src_path = idx_and_path
        img = Image.open(src_path).convert("RGB")
        # Copy into out_dir/images only if not already inside out_dir/images
        try:
            src_resolved = src_path.resolve()
            dst_resolved = (out_img_dir / src_path.name).resolve()
            if src_resolved != dst_resolved:
                dst_name = src_path.name
                dst_path = out_img_dir / dst_name
                if dst_path.exists():
                    dst_name = f"img_{idx:03d}_{src_path.name}"
                    dst_path = out_img_dir / dst_name
                shutil.copy2(src_path, dst_path)
            else:
                dst_name = src_path.name
                dst_path = src_path
        except Exception:
            dst_name = f"img_{idx:03d}_{src_path.stem}.png"
            dst_path = out_img_dir / dst_name
            img.save(dst_path, format="PNG", compress_level=1)

        px = auditor.run_pixel_checks(img)
        issues: List[Dict[str, Any]] = list(px.issues)
        screen_summary = ""
        vlm_err = ""
        if use_vlm:
            try:
                detail = auditor.run_vlm_audit_detail(img, screen_name=src_path.name)
                screen_summary = detail.get("screen_summary") or ""
                issues.extend(detail.get("issues") or [])
            except VisionApiError as e:
                vlm_err = str(e)
                print(f"  [!] [{idx}/{len(images)}] {src_path.name} VLM 审片失败: {e}")

        print(f"  [{idx}/{len(images)}] {src_path.name} -> {len(issues)} 个异常 | {screen_summary[:48]}")
        return {
            "index": idx,
            "screen_name": src_path.name,
            "has_screenshot": True,
            "missing_recorded_file": False,
            "filename": src_path.name,
            "rel_path": f"images/{dst_name}",
            "abs_path": str(dst_path.resolve()),
            "file_uri": _to_file_uri(dst_path),
            "size": f"{img.width}x{img.height}",
            "mean_luma": px.mean_luma,
            "magenta_ratio": px.magenta_ratio,
            "passed": len(issues) == 0 and not vlm_err,
            "screen_summary": screen_summary or f"{src_path.name} ({img.width}x{img.height})",
            "vlm_error": vlm_err,
            "issues": issues,
        }

    records: List[Dict[str, Any]] = []
    if images:
        max_w = max(1, min(workers, len(images))) if use_vlm else max(1, min(2, len(images)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_w) as pool:
            records = list(pool.map(_audit_one, list(enumerate(images, start=1))))

    return {
        "reused_existing_summary": False,
        "vision_model": vision_client.model if (use_vlm and vision_client) else "仅本地像素哨兵",
        "duration_sec": round(time.time() - t0, 1),
        "total_steps": len(records),
        "total_images": len(records),
        "images_with_issues": sum(1 for r in records if r["issues"]),
        "total_issues": sum(len(r["issues"]) for r in records),
        "records": records,
        "extra_issues": [],
    }


def _build_report_user_prompt(
    ticket: str,
    title: str,
    req_text: str,
    audit_summary: Dict[str, Any],
    cases_batch_text: str,
    evidence_items: List[Dict[str, Any]],
    log_errors: List[Dict[str, str]],
    batch_note: str = "",
) -> str:
    # Keep per-step summary compact (no base64, never fabricate filename when has_screenshot=False)
    compact_imgs = []
    for rec in audit_summary.get("records") or []:
        has_img = bool(rec.get("has_screenshot", bool(rec.get("file_uri"))))
        compact_imgs.append(
            {
                "index": rec["index"],
                "screen_name": rec.get("screen_name") or rec.get("filename") or f"Step #{rec['index']}",
                "has_screenshot": has_img,
                "filename": rec["filename"] if has_img else None,
                "note": "" if has_img else "本步无截图（执行阶段未采图，禁止借用其他步骤截图）",
                "size": rec.get("size", ""),
                "passed": rec.get("passed", True),
                "screen_summary": rec.get("screen_summary", ""),
                "issues": [
                    {
                        "severity": it.get("severity"),
                        "source": it.get("source"),
                        "category": it.get("category"),
                        "title": it.get("title"),
                        "description": it.get("description"),
                        "confidence": it.get("confidence", ""),
                        "log_snippet": (it.get("log_snippet") or [])[:5],
                    }
                    for it in (rec.get("issues") or [])
                ],
            }
        )

    parts = [
        f"## 需求单号：{ticket or '未指定'}",
        f"## 验收标题：{title or '真机 QA 自动化验收'}",
    ]
    if batch_note:
        parts.append(f"## 分批提示\n{batch_note}")
    if req_text.strip():
        parts.append("## 一、需求背景摘要\n" + req_text.strip()[:5000])
    if cases_batch_text.strip():
        parts.append("## 二、本批完整用例矩阵（必须逐条对照输出，严禁遗漏任一用例编号）\n" + cases_batch_text.strip())
    parts.append(
        "## 三、批量视觉审片与硬哨兵摘要（纯文本）\n"
        + json.dumps(
            {
                "vision_model": audit_summary.get("vision_model"),
                "total_steps": audit_summary.get("total_steps", len(compact_imgs)),
                "total_images": audit_summary.get("total_images"),
                "images_with_issues": audit_summary.get("images_with_issues"),
                "total_issues": audit_summary.get("total_issues"),
                "screenshots": compact_imgs,
                "extra_issues": audit_summary.get("extra_issues") or [],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if evidence_items:
        # Keep deterministic assertion_results compact and UNTRUNCATED; cap other free-form evidence cleanly
        structured_ev = [e for e in evidence_items if str(e.get("type") or "") == "assertion_results"]
        other_ev = [e for e in evidence_items if str(e.get("type") or "") != "assertion_results"]
        ev_blocks: List[str] = []
        if structured_ev:
            ev_blocks.append(json.dumps(structured_ev, ensure_ascii=False, indent=2))
        if other_ev:
            ev_blocks.append(json.dumps(other_ev, ensure_ascii=False, indent=2)[:20000])
        parts.append(
            "## 四、实机附加客观证据（断言结果 / OCR / 相册落盘 / 数据库 / 包名 / 脚本日志）\n"
            + "\n\n".join(ev_blocks)
        )
    if log_errors:
        parts.append(
            "## 五、Logcat 自动抽取到的后台报错\n"
            + json.dumps(log_errors[:25], ensure_ascii=False, indent=2)
        )
    parts.append(
        "\n请严格按 System Prompt 输出结构化验收报告 JSON。"
        "特别提醒：所有 filename 必须精确取自上方 `has_screenshot=true` 的 `screenshots[].filename`，绝不编造、绝不借用其他步骤截图；本批每一条用例编号都必须出现在 `case_results` 中，未测到的用例必须标 `NOT_TESTED`。"
    )
    return "\n\n".join(parts)


def _extract_case_ids_from_obj(obj: Dict[str, Any]) -> List[str]:
    out: List[str] = []
    seen: set[str] = set()
    raw_list = obj.get("case_ids")
    if isinstance(raw_list, list):
        for item in raw_list:
            cid = str(item or "").strip()
            if cid and cid not in seen:
                seen.add(cid)
                out.append(cid)
    single = str(obj.get("case_id") or "").strip()
    if single and single not in seen:
        seen.add(single)
        out.append(single)
    return out


def _ingest_evidence_record_list(
    records: Any,
    ledger: Dict[str, List[Dict[str, Any]]],
    touched: set[str],
    source_tag: str,
) -> None:
    if not isinstance(records, list):
        return
    for rec in records:
        if not isinstance(rec, dict):
            continue
        cids = _extract_case_ids_from_obj(rec)
        if not cids:
            continue
        for cid in cids:
            touched.add(cid)
        etype = str(rec.get("type") or "").strip().lower()
        if etype not in DETERMINISTIC_EVIDENCE_TYPES:
            continue
        passed = rec.get("passed")
        if passed is None and str(rec.get("status") or "").strip().upper() == "PASS":
            passed = True
        if passed is True:
            entry = {
                "type": etype,
                "source": source_tag,
                "detail": str(rec.get("detail") or rec.get("summary") or "").strip(),
                "screenshot_rel": str(rec.get("screenshot_rel") or "").strip(),
            }
            for cid in cids:
                ledger.setdefault(cid, []).append(entry)


def _build_deterministic_evidence_ledger(
    existing_summary: Optional[Dict[str, Any]],
    evidence_items: Optional[List[Dict[str, Any]]],
) -> Tuple[Dict[str, List[Dict[str, Any]]], set[str]]:
    """Build a machine-verified evidence ledger per case_id (NEVER trusts LLM prose).

    Accepted deterministic evidence types:
      - assertion    : Anchor-verified assert_screen / assert_text PASS
      - numeric_diff : Structured numeric/DB delta verification passed
      - persistence  : Structured persistence/album/chat artifact check passed
      - logcat_clean : Step-scoped logcat zero-error check explicitly bound to case_id
    """
    ledger: Dict[str, List[Dict[str, Any]]] = {}
    touched: set[str] = set()

    if isinstance(existing_summary, dict):
        for st in existing_summary.get("steps") or []:
            if isinstance(st, dict):
                for cid in _extract_case_ids_from_obj(st):
                    touched.add(cid)

        for ar in existing_summary.get("assertion_results") or []:
            if not isinstance(ar, dict):
                continue
            cids = _extract_case_ids_from_obj(ar)
            for cid in cids:
                touched.add(cid)
            if str(ar.get("status") or "").strip().upper() == "PASS":
                entry = {
                    "type": "assertion",
                    "source": "summary.json#assertion_results",
                    "detail": f"锚点已命中 ({ar.get('screen', '')})",
                    "screenshot_rel": str(ar.get("screenshot_rel") or "").strip(),
                }
                for cid in cids:
                    ledger.setdefault(cid, []).append(entry)

        _ingest_evidence_record_list(
            existing_summary.get("evidence_records"),
            ledger,
            touched,
            "summary.json#evidence_records",
        )

    for item in evidence_items or []:
        if not isinstance(item, dict):
            continue
        src = str(item.get("file") or "evidence")
        content = item.get("content")
        parsed: Any = None
        if isinstance(content, (dict, list)):
            parsed = content
        elif isinstance(content, str) and content.lstrip().startswith(("{", "[")):
            try:
                parsed = json.loads(content)
            except Exception:
                parsed = None
        if isinstance(parsed, dict):
            _ingest_evidence_record_list(parsed.get("evidence_records"), ledger, touched, src)
            _ingest_evidence_record_list(parsed.get("assertion_results"), ledger, touched, src)
        elif isinstance(parsed, list):
            _ingest_evidence_record_list(parsed, ledger, touched, src)

    return ledger, touched


def verify_and_finalize_report(
    report_data: Dict[str, Any],
    expected_cases: List[Dict[str, Any]],
    audit_summary: Dict[str, Any],
    existing_summary: Optional[Dict[str, Any]] = None,
    evidence_items: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Deterministic post-check gate:
      1. Verify every original case_id is present in case_results.
      2. If any case_id is missing, mark report incomplete and FORBID verdict == PASS.
      3. Strip invalid/unverified screenshot references (only allow records with has_screenshot=True).
      4. Enforce PASS-requires-deterministic-evidence gate: any PASS case without machine-verified
         evidence (assertion / numeric_diff / persistence / step-scoped logcat_clean) is downgraded
         to NEEDS_REVIEW, and overall verdict is FORBIDDEN from staying PASS.
      5. Compute coverage strictly in code (never trusting model-computed coverage numbers).
    """
    valid_files = {
        rec["filename"]
        for rec in (audit_summary.get("records") or [])
        if rec.get("has_screenshot", bool(rec.get("file_uri"))) and rec.get("filename")
    }

    def _clean_files(files: Any) -> List[str]:
        out: List[str] = []
        for fn in (files or []):
            name = str(fn or "").strip()
            if not name:
                continue
            if name in valid_files:
                if name not in out:
                    out.append(name)
            elif Path(name).name in valid_files:
                bn = Path(name).name
                if bn not in out:
                    out.append(bn)
        return out

    ledger, touched_ids = _build_deterministic_evidence_ledger(existing_summary, evidence_items)

    case_results = [c for c in (report_data.get("case_results") or []) if isinstance(c, dict)]
    for c in case_results:
        c["screenshot_files"] = _clean_files(c.get("screenshot_files"))

    bugs = [b for b in (report_data.get("bugs") or []) if isinstance(b, dict)]
    for b in bugs:
        b["evidence_files"] = _clean_files(b.get("evidence_files"))

    report_data["manual_double_check_screenshots"] = _clean_files(
        report_data.get("manual_double_check_screenshots")
    )[:3]

    expected_ids = [str(c.get("id") or "").strip() for c in expected_cases if str(c.get("id") or "").strip()]
    expected_map = {str(c.get("id") or "").strip(): c for c in expected_cases if str(c.get("id") or "").strip()}
    reported_ids = {str(c.get("case_id") or "").strip() for c in case_results if str(c.get("case_id") or "").strip()}

    missing_ids = [cid for cid in expected_ids if cid not in reported_ids]
    for mid in missing_ids:
        src = expected_map.get(mid, {})
        case_results.append(
            {
                "case_id": mid,
                "module": str(src.get("module") or src.get("dimension") or "-"),
                "title": str(src.get("title") or "（原始用例遗漏未判定）"),
                "status": "MISSING_IN_REPORT",
                "evidence_summary": "报告模型未返回该用例编号，已由完整性门禁拦截标记为遗漏",
                "screenshot_files": [],
            }
        )

    # Sort case_results to match original expected_ids order when available
    if expected_ids:
        order = {cid: i for i, cid in enumerate(expected_ids)}
        case_results.sort(key=lambda c: (order.get(str(c.get("case_id") or "").strip(), 10**9), str(c.get("case_id") or "")))

    # Deterministic PASS-evidence gate: downgrade unsupported PASS -> NEEDS_REVIEW
    downgraded_ids: List[str] = []
    for c in case_results:
        cid = str(c.get("case_id") or "").strip()
        st = str(c.get("status") or "NOT_TESTED").strip().upper()
        ev_list = ledger.get(cid) or []
        ev_types = sorted({e["type"] for e in ev_list})
        c["evidence_types"] = ev_types
        if st == "PASS":
            if ev_list:
                c["evidence_gate"] = "VERIFIED"
            else:
                c["original_status"] = "PASS"
                c["status"] = "NEEDS_REVIEW"
                c["evidence_gate"] = "DOWNGRADED_NO_HARD_EVIDENCE"
                prev_sum = str(c.get("evidence_summary") or "").strip()
                prefix = "[缺确定证据已降级为 NEEDS_REVIEW]"
                if prefix not in prev_sum:
                    c["evidence_summary"] = f"{prefix} {prev_sum}".strip()
                if cid:
                    downgraded_ids.append(cid)
        else:
            c["status"] = st
            c["evidence_gate"] = "N/A" if not ev_list else "HAS_EVIDENCE"

    report_data["case_results"] = case_results
    report_data["bugs"] = bugs

    # Pure code-computed coverage metrics (NEVER delegated to LLM)
    counts = {
        "PASS": 0,
        "NEEDS_REVIEW": 0,
        "FAIL": 0,
        "BLOCKED": 0,
        "NOT_TESTED": 0,
        "MISSING_IN_REPORT": 0,
    }
    executed_id_set: set[str] = set()
    hard_evidence_id_set: set[str] = set()
    scope_ids = set(expected_ids) if expected_ids else {str(c.get("case_id") or "").strip() for c in case_results if str(c.get("case_id") or "").strip()}
    for c in case_results:
        cid = str(c.get("case_id") or "").strip()
        st = str(c.get("status") or "NOT_TESTED").upper()
        counts[st] = counts.get(st, 0) + 1
        if cid:
            if st in ("PASS", "FAIL", "BLOCKED", "NEEDS_REVIEW") or cid in touched_ids:
                executed_id_set.add(cid)
            if ledger.get(cid):
                hard_evidence_id_set.add(cid)

    total_cases = len(expected_ids) if expected_ids else len(case_results)
    script_touched_in_scope = sorted(touched_ids & scope_ids) if scope_ids else sorted(touched_ids)
    executed_cnt = len(executed_id_set & scope_ids) if scope_ids else len(executed_id_set)
    hard_ev_cnt = len(hard_evidence_id_set & scope_ids) if scope_ids else len(hard_evidence_id_set)

    auto_judged_cnt = counts["PASS"] + counts["FAIL"]
    report_data["coverage"] = {
        "calculated_by": "code",
        "total_cases": total_cases,
        "executed_cases": executed_cnt,
        "script_touched_cases": len(script_touched_in_scope),
        "hard_evidence_cases": hard_ev_cnt,
        "verified_pass": counts["PASS"],
        "needs_review": counts["NEEDS_REVIEW"],
        "failed": counts["FAIL"],
        "blocked": counts["BLOCKED"],
        "not_tested": counts["NOT_TESTED"],
        "missing_in_report": counts["MISSING_IN_REPORT"],
        "auto_judged_cases": auto_judged_cnt,
        "downgraded_case_ids": downgraded_ids,
        "execution_coverage_pct": round(executed_cnt * 100.0 / total_cases, 1) if total_cases > 0 else 0.0,
        "hard_evidence_coverage_pct": round(hard_ev_cnt * 100.0 / total_cases, 1) if total_cases > 0 else 0.0,
        "verified_pass_rate_pct": round(counts["PASS"] * 100.0 / total_cases, 1) if total_cases > 0 else 0.0,
        "auto_judged_rate_pct": round(auto_judged_cnt * 100.0 / total_cases, 1) if total_cases > 0 else 0.0,
    }

    complete = len(missing_ids) == 0
    report_data["completeness"] = {
        "complete": complete,
        "expected_count": len(expected_ids),
        "reported_count": len(expected_ids) - len(missing_ids),
        "missing_case_ids": missing_ids,
    }

    verdict = str(report_data.get("verdict") or "CONDITIONAL_PASS").upper()
    reason = str(report_data.get("verdict_reason") or "").strip()
    untested = list(report_data.get("untested_and_risks") or [])

    if not complete:
        warn = f"报告不完整：原始用例共 {len(expected_ids)} 条，遗漏 {len(missing_ids)} 条（{', '.join(missing_ids[:10])}{'...' if len(missing_ids) > 10 else ''}）"
        if verdict == "PASS":
            verdict = "INCOMPLETE"
        if warn not in reason:
            reason = f"【{warn}】{reason}".strip()
        untested.insert(0, f"⚠️ {warn}，不可直接签验收。")

    if downgraded_ids:
        dg_warn = (
            f"证据门禁拦截：{len(downgraded_ids)} 条用例缺少确定性证据"
            f"（断言/数值差值/落盘/单步Logcat），已自动降级为 NEEDS_REVIEW"
            f"（{', '.join(downgraded_ids[:10])}{'...' if len(downgraded_ids) > 10 else ''}）"
        )
        if verdict == "PASS":
            verdict = "NEEDS_REVIEW"
        if dg_warn not in reason:
            reason = f"【{dg_warn}】{reason}".strip()
        untested.insert(0, f"🔍 {dg_warn}，禁止无证据直接判 PASS。")

    report_data["verdict"] = verdict
    report_data["verdict_reason"] = reason
    report_data["untested_and_risks"] = untested
    return report_data


def _merge_batch_reports(batch_reports: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge multiple complete-case batch LLM responses into a single report_data dict."""
    if not batch_reports:
        return {"verdict": "INCOMPLETE", "verdict_reason": "未生成任何批次报告", "bugs": [], "case_results": []}
    if len(batch_reports) == 1:
        return batch_reports[0]

    merged_cases: List[Dict[str, Any]] = []
    seen_case_ids = set()
    merged_bugs: List[Dict[str, Any]] = []
    seen_bug_keys = set()
    exec_summary: List[str] = []
    untested: List[str] = []
    dbl_check: List[str] = []
    verdicts: List[str] = []
    reasons: List[str] = []

    for rep in batch_reports:
        v = str(rep.get("verdict") or "").upper()
        if v:
            verdicts.append(v)
        r = str(rep.get("verdict_reason") or "").strip()
        if r and r not in reasons:
            reasons.append(r)
        for s in rep.get("executive_summary") or []:
            if s and s not in exec_summary:
                exec_summary.append(s)
        for u in rep.get("untested_and_risks") or []:
            if u and u not in untested:
                untested.append(u)
        for fn in rep.get("manual_double_check_screenshots") or []:
            if fn and fn not in dbl_check:
                dbl_check.append(fn)
        for c in rep.get("case_results") or []:
            if not isinstance(c, dict):
                continue
            cid = str(c.get("case_id") or "").strip()
            if cid and cid in seen_case_ids:
                continue
            if cid:
                seen_case_ids.add(cid)
            merged_cases.append(c)
        for b in rep.get("bugs") or []:
            if not isinstance(b, dict):
                continue
            bkey = (str(b.get("severity") or "").upper(), str(b.get("title") or "").strip().lower())
            if bkey in seen_bug_keys:
                continue
            seen_bug_keys.add(bkey)
            merged_bugs.append(b)

    for idx, b in enumerate(merged_bugs, start=1):
        b["bug_id"] = f"BUG-{idx:02d}"

    # Strict worst-verdict aggregation across batches
    if "FAIL" in verdicts or any(str(b.get("severity") or "").upper() in ("P0", "P1") for b in merged_bugs):
        final_verdict = "FAIL"
    elif "BLOCKED" in verdicts:
        final_verdict = "BLOCKED"
    elif "INCOMPLETE" in verdicts:
        final_verdict = "INCOMPLETE"
    elif "NEEDS_REVIEW" in verdicts or any(
        str(c.get("status") or "").upper() == "NEEDS_REVIEW" for c in merged_cases
    ):
        final_verdict = "NEEDS_REVIEW"
    elif "CONDITIONAL_PASS" in verdicts or merged_bugs or any(
        str(c.get("status") or "").upper() in ("BLOCKED", "NOT_TESTED") for c in merged_cases
    ):
        final_verdict = "CONDITIONAL_PASS"
    else:
        final_verdict = "PASS"

    return {
        "verdict": final_verdict,
        "verdict_reason": "；".join(reasons[:3]),
        "executive_summary": exec_summary[:8],
        "bugs": merged_bugs,
        "case_results": merged_cases,
        "untested_and_risks": untested,
        "manual_double_check_screenshots": dbl_check[:3],
    }


def _esc_md(text: str) -> str:
    return (text or "").replace("|", "\\|").replace("\r\n", "\n").replace("\n", "<br>")


def _resolve_screenshot_links(
    filenames: List[str],
    file_map: Dict[str, Dict[str, Any]],
) -> str:
    links: List[str] = []
    for name in filenames or []:
        key = str(name).strip()
        rec = file_map.get(key) or file_map.get(Path(key).name)
        if rec and rec.get("file_uri"):
            links.append(f"[{rec['filename']}]({rec['file_uri']})")
        elif key:
            links.append(f"`{key}`")
    return "、".join(links) if links else "-"


def render_acceptance_md(
    report_data: Dict[str, Any],
    audit_summary: Dict[str, Any],
    meta: Dict[str, Any],
) -> str:
    file_map: Dict[str, Dict[str, Any]] = {}
    for rec in audit_summary.get("records") or []:
        if not rec.get("has_screenshot", bool(rec.get("file_uri"))):
            continue
        if rec.get("filename"):
            file_map[rec["filename"]] = rec
        if rec.get("rel_path"):
            file_map[Path(rec["rel_path"]).name] = rec

    verdict = str(report_data.get("verdict") or "CONDITIONAL_PASS").upper()
    verdict_badge = {
        "PASS": "✅ PASS（验收通过）",
        "NEEDS_REVIEW": "🔍 NEEDS_REVIEW（存在缺少确定性证据的用例，需人工复核）",
        "CONDITIONAL_PASS": "⚠️ CONDITIONAL_PASS（有条件通过 / 含次要瑕疵或未测项）",
        "FAIL": "❌ FAIL（验收不通过 / 存在阻断或核心缺陷）",
        "BLOCKED": "⛔ BLOCKED（前置或环境受阻）",
        "INCOMPLETE": "🚧 INCOMPLETE（报告不完整 / 存在遗漏用例，不可直接签验收）",
    }.get(verdict, verdict)

    bugs = sorted(
        [b for b in (report_data.get("bugs") or []) if isinstance(b, dict)],
        key=lambda x: SEVERITY_ORDER.get(str(x.get("severity") or "P2").upper(), 9),
    )
    case_results = [c for c in (report_data.get("case_results") or []) if isinstance(c, dict)]

    cnt_status = {"PASS": 0, "NEEDS_REVIEW": 0, "FAIL": 0, "BLOCKED": 0, "NOT_TESTED": 0, "MISSING_IN_REPORT": 0}
    for c in case_results:
        st = str(c.get("status") or "NOT_TESTED").upper()
        cnt_status[st] = cnt_status.get(st, 0) + 1

    cnt_bug = {"P0": 0, "P1": 0, "P2": 0}
    for b in bugs:
        sv = str(b.get("severity") or "P2").upper()
        cnt_bug[sv] = cnt_bug.get(sv, 0) + 1

    comp = report_data.get("completeness") or {}
    heading = f"{meta.get('ticket', '')} {meta.get('title', '真机 QA 验收报告')}".strip()
    lines: List[str] = [
        f"# {heading}",
        "",
        f"**最终结论**：{verdict_badge}",
        "",
        f"> **定性依据**：{report_data.get('verdict_reason', '')}",
        f"> 生成时间：{meta.get('generated_at', '')} ｜ 审片模型：`{audit_summary.get('vision_model', '-')}` ｜ 报告模型：`{meta.get('report_model', '-')}`",
    ]
    if comp and not comp.get("complete", True):
        miss = comp.get("missing_case_ids") or []
        lines.extend(
            [
                "",
                f"> ⚠️ **报告不完整警告**：原始用例共 {comp.get('expected_count', 0)} 条，已核对 {comp.get('reported_count', 0)} 条，遗漏 {len(miss)} 条（`{', '.join(miss)}`），**禁止直接签验收**。",
            ]
        )
    cov = report_data.get("coverage") or {}
    cov_line = (
        f"| 覆盖率（代码计算） | 执行覆盖 {cov.get('executed_cases', 0)}/{cov.get('total_cases', 0)} "
        f"({cov.get('execution_coverage_pct', 0.0)}%) ｜ 硬证据覆盖 {cov.get('hard_evidence_cases', 0)}/{cov.get('total_cases', 0)} "
        f"({cov.get('hard_evidence_coverage_pct', 0.0)}%) ｜ 自动判定比例 {cov.get('auto_judged_cases', 0)}/{cov.get('total_cases', 0)} "
        f"({cov.get('auto_judged_rate_pct', 0.0)}%) ｜ 确定证据 PASS 率 {cov.get('verified_pass_rate_pct', 0.0)}% |"
        if cov
        else None
    )
    lines.extend(
        [
            "",
            "## 1. 验收总览",
            "",
            "| 指标 | 统计 |",
            "|---|---|",
            f"| 步骤与审片截图 | 共 {audit_summary.get('total_steps', audit_summary.get('total_images', 0))} 步，其中有截图 {audit_summary.get('total_images', 0)} 张（异常 {audit_summary.get('images_with_issues', 0)} 处） |",
            f"| 缺陷分级统计 | **P0: {cnt_bug['P0']}** / **P1: {cnt_bug['P1']}** / **P2: {cnt_bug['P2']}**（共 {len(bugs)} 条） |",
            f"| 用例执行统计 | PASS: {cnt_status['PASS']} / NEEDS_REVIEW: {cnt_status['NEEDS_REVIEW']} / FAIL: {cnt_status['FAIL']} / BLOCKED: {cnt_status['BLOCKED']} / NOT_TESTED: {cnt_status['NOT_TESTED']}"
            + (f" / **遗漏: {cnt_status['MISSING_IN_REPORT']}**" if cnt_status["MISSING_IN_REPORT"] else "")
            + " |",
        ]
        + ([cov_line] if cov_line else [])
    )

    exec_sum = report_data.get("executive_summary") or []
    if exec_sum:
        lines.append("")
        for item in exec_sum:
            lines.append(f"- {item}")

    lines.append("")
    lines.append("## 2. 缺陷清单（可直接复制提单）")
    if not bugs:
        lines.append("")
        lines.append("本次实机验收未发现 P0/P1/P2 缺陷。")
    else:
        for idx, b in enumerate(bugs, start=1):
            bid = b.get("bug_id") or f"BUG-{idx:02d}"
            sev = str(b.get("severity") or "P2").upper()
            lines.append("")
            lines.append(f"### [{sev}] {bid}：{b.get('title', '')}")
            lines.append(f"- **分类**：`{b.get('category', 'Other')}`")
            lines.append(f"- **问题描述**：{b.get('description', '')}")
            if b.get("repro_steps"):
                steps = b["repro_steps"]
                if isinstance(steps, list):
                    lines.append("- **复现步骤**：" + " → ".join(str(s) for s in steps))
                else:
                    lines.append(f"- **复现步骤**：{steps}")
            if b.get("expected"):
                lines.append(f"- **预期结果**：{b['expected']}")
            if b.get("actual"):
                lines.append(f"- **实际表现**：{b['actual']}")
            lines.append(f"- **实机截图证据**：{_resolve_screenshot_links(b.get('evidence_files') or [], file_map)}")
            if b.get("log_evidence"):
                lines.append(f"- **Logcat 报错摘录**：`{b['log_evidence']}`")
            if b.get("teambition_copy"):
                lines.append("")
                lines.append("<details><summary>展开可复制提单文案</summary>")
                lines.append("")
                lines.append("```text")
                lines.append(str(b["teambition_copy"]).strip())
                lines.append("```")
                lines.append("</details>")

    lines.append("")
    lines.append("## 3. 用例 / 检查项逐条结果")
    lines.append("")
    lines.append("| 编号 | 模块 | 测试项 | 结论 | 实机证据 / 原因 | 关联截图 |")
    lines.append("|---|---|---|---|---|---|")
    for c in case_results:
        st = str(c.get("status") or "NOT_TESTED").upper()
        st_icon = {
            "PASS": "✅ PASS",
            "NEEDS_REVIEW": "🔍 NEEDS_REVIEW",
            "FAIL": "❌ FAIL",
            "BLOCKED": "⛔ BLOCKED",
            "NOT_TESTED": "⚪ NOT_TESTED",
            "MISSING_IN_REPORT": "🚧 遗漏未判定",
        }.get(st, st)
        lines.append(
            f"| {_esc_md(str(c.get('case_id', '')))} "
            f"| {_esc_md(str(c.get('module', '')))} "
            f"| {_esc_md(str(c.get('title', '')))} "
            f"| {st_icon} "
            f"| {_esc_md(str(c.get('evidence_summary', '')))} "
            f"| {_resolve_screenshot_links(c.get('screenshot_files') or [], file_map)} |"
        )

    untested = report_data.get("untested_and_risks") or []
    if untested:
        lines.append("")
        lines.append("## 4. 未覆盖场景与风险提示")
        lines.append("")
        for item in untested:
            lines.append(f"- {item}")

    double_check = report_data.get("manual_double_check_screenshots") or []
    if double_check:
        lines.append("")
        lines.append("## 5. 建议人工/主控重点复核的关键截图（≤3张）")
        lines.append("")
        for fn in double_check[:3]:
            lines.append(f"- {_resolve_screenshot_links([fn], file_map)}")

    lines.append("")
    lines.append("## 6. 全量步骤与截图证据索引")
    lines.append("")
    lines.append("| # | 画面/步骤 | 截图链接 | 审片结论 | 画面摘要 | 异常数 |")
    lines.append("|---|---|---|---|---|---|")
    for rec in audit_summary.get("records") or []:
        has_img = bool(rec.get("has_screenshot", bool(rec.get("file_uri"))))
        st = "✅ 正常" if rec.get("passed") else "⚠️ 有异常"
        sname = _esc_md(str(rec.get("screen_name") or rec.get("filename") or f"Step #{rec['index']}"))
        if has_img and rec.get("file_uri"):
            link = f"[{rec['filename']}]({rec['file_uri']})"
        elif rec.get("missing_recorded_file"):
            link = "⚠️ 记录路径文件缺失"
        else:
            link = "本步无截图"
        lines.append(
            f"| {rec['index']} | {sname} | {link} | {st} | {_esc_md(str(rec.get('screen_summary', '')))} | {len(rec.get('issues') or [])} |"
        )

    lines.append("")
    return "\n".join(lines)


def _build_html_run_data(
    run_id: str,
    meta_title: str,
    audit_summary: Dict[str, Any],
    existing_summary: Optional[Dict[str, Any]],
    log_errors: List[Dict[str, str]],
) -> Dict[str, Any]:
    steps: List[Dict[str, Any]] = []
    issues: List[Dict[str, Any]] = []
    for rec in audit_summary.get("records") or []:
        has_img = bool(rec.get("has_screenshot", bool(rec.get("rel_path"))))
        rel = str(rec.get("rel_path") or "") if has_img else ""
        rec_issues = rec.get("issues") or []
        sname = str(rec.get("screen_name") or rec.get("filename") or f"Step #{rec['index']}")
        steps.append(
            {
                "step": rec["index"],
                "screen_name": sname,
                "action_summary": rec.get("action_summary") or (f"中转批量审片 ({rec.get('size', '-')})" if has_img else "本步无截图"),
                "observation": rec.get("screen_summary") or rec.get("observation") or "",
                "raw_rel": rel,
                "annotated_rel": rel,
                "diff_mad": None,
                "memory_mb": None,
                "issue_count": len(rec_issues),
            }
        )
        for it in rec_issues:
            issues.append(
                {
                    **it,
                    "step": rec["index"],
                    "screen_name": sname,
                    "image_rel": rel,
                    "repro_steps": it.get("repro_steps") or ([f"审片截图: {rec['filename']}"] if has_img else [f"步骤 #{rec['index']}（本步无截图）"]),
                }
            )

    if log_errors:
        top_sev = "P0" if any(e["severity"] == "P0" for e in log_errors) else "P1"
        issues.append(
            {
                "severity": top_sev,
                "source": "logcat",
                "category": log_errors[0]["category"],
                "title": f"日志扫描捕获 {len(log_errors)} 条后台异常",
                "description": log_errors[0]["line"],
                "confidence": "high",
                "step": 0,
                "screen_name": log_errors[0]["source_file"],
                "image_rel": "",
                "repro_steps": [f"来源日志: {log_errors[0]['source_file']}"],
                "log_snippet": [f"[{e['severity']}][{e['category']}] {e['line']}" for e in log_errors[:15]],
            }
        )

    base_meta = dict((existing_summary or {}).get("meta") or {})
    return {
        "run_id": run_id,
        "meta": {
            "goal": meta_title,
            "device_serial": base_meta.get("device_serial", "offline"),
            "device_model": base_meta.get("device_model", "真机证据包"),
            "package": base_meta.get("package", "-"),
            "model": audit_summary.get("vision_model", "-"),
            "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "duration_sec": audit_summary.get("duration_sec", 0.0),
        },
        "memory_samples": (existing_summary or {}).get("memory_samples") or [],
        "perf_samples": (existing_summary or {}).get("perf_samples") or [],
        "steps": steps,
        "issues": issues,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="将批量视觉审片与验收报告撰写外包给 .env.local 配置的多模态模型端点"
    )
    parser.add_argument("--run-dir", default="", help="实机运行输出目录（可含 images/、summary.json、logcat*.txt、evidence*.json）")
    parser.add_argument("--images-dir", default="", help="显式指定截图目录（留空则自动探测 --run-dir/images 或 --run-dir）")
    parser.add_argument("--cases", default="", help="design_cases.py 生成的 case_matrix.json 或 .md 路径")
    parser.add_argument("--evidence", action="append", default=[], help="附加客观证据文件（可多次传入：JSON/TXT/LOG/MD）")
    parser.add_argument("--ticket", default="", help="需求单号（如 TICKET-123）")
    parser.add_argument("--title", default="", help="验收报告标题")
    parser.add_argument("--req", default="", help="简要需求说明文本")
    parser.add_argument("--req-file", default="", help="需求文档文件路径")
    parser.add_argument("--focus", default="", help="批量审片专项关注点（如：重点查开发水印/裁切/遮挡）")
    parser.add_argument("--audit-workers", type=int, default=4, help="并发视觉审片线程数（默认 4）")
    parser.add_argument("--skip-vlm", action="store_true", help="跳过 VLM 审片（复用已有 summary.json 或仅跑像素哨兵）")
    parser.add_argument("--reaudit", action="store_true", help="即使已有 summary.json 审片结果，仍强制重新并发审片")
    parser.add_argument("--skip-report-llm", action="store_true", help="仅做批量审片输出 audit_summary.json + HTML，不调写报告模型")
    parser.add_argument("--config", default=str(ROOT / "config.json"), help="框架配置文件路径")
    add_project_arg(parser)
    parser.add_argument("--vision-model", default="", help="视觉审片模型覆盖（默认读 .env.local 的 OPENAI_VISION_MODEL/OPENAI_MODEL）")
    parser.add_argument("--report-model", default="", help="写报告模型覆盖（默认读 .env.local 的 OPENAI_REPORT_MODEL/OPENAI_TEXT_MODEL/OPENAI_MODEL）")
    parser.add_argument("--timeout", type=float, default=180.0, help="接口超时秒数（默认 180）")
    parser.add_argument("--max-tokens", type=int, default=16384, help="写报告最大 Token 数（默认 16384）")
    parser.add_argument("--max-batch-cases", type=int, default=60, help="单批最多送检用例数（防输出 JSON 超出 max_tokens，默认 60）")
    parser.add_argument("--out-dir", default="", help="输出目录（默认写回 --run-dir，或新建 runs/report_xxx）")
    parser.add_argument("--no-html", action="store_true", help="不生成 HTML 终审台")
    parser.add_argument("--open", action="store_true", help="完成后自动用浏览器打开 report.html")
    args = parser.parse_args()

    run_dir = Path(args.run_dir) if args.run_dir else None
    if run_dir and not run_dir.exists():
        print(f"[错误] 运行目录不存在: {run_dir}", file=sys.stderr)
        return 1

    # Load optional cases file (NO silent truncation!)
    cases_obj, expected_cases, cases_raw_md = _load_cases_input(args.cases) if args.cases else (None, [], "")

    ticket = args.ticket.strip() or (str(cases_obj.get("ticket") or "").strip() if cases_obj else "")
    title = args.title.strip() or (str(cases_obj.get("title") or "").strip() if cases_obj else "")

    existing_summary: Optional[Dict[str, Any]] = None
    if run_dir and (run_dir / "summary.json").exists():
        try:
            existing_summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8-sig"))
            if not ticket:
                ticket = str((existing_summary.get("meta") or {}).get("ticket") or "").strip()
            if not title:
                title = str((existing_summary.get("meta") or {}).get("goal") or "").strip()
        except Exception:
            existing_summary = None

    # Auto-derive expected_cases from Schema v2.0 declared_cases (preferred, preserves full denominator even on early abort)
    # or fallback to assertion_results when --cases is omitted.
    if not expected_cases and not cases_raw_md and existing_summary:
        meta_decl = (existing_summary.get("meta") or {}).get("declared_cases")
        derived_cases: List[Dict[str, Any]] = []
        seen_cid: set[str] = set()
        if isinstance(meta_decl, list) and meta_decl:
            for item in meta_decl:
                if not isinstance(item, dict):
                    continue
                cid = str(item.get("id") or "").strip()
                if not cid or cid in seen_cid:
                    continue
                seen_cid.add(cid)
                derived_cases.append(
                    {
                        "id": cid,
                        "module": str(item.get("module") or "-"),
                        "title": str(item.get("title") or cid),
                        "expected": str(item.get("expected") or ""),
                    }
                )
        for ar in existing_summary.get("assertion_results") or []:
            if not isinstance(ar, dict):
                continue
            for cid in _extract_case_ids_from_obj(ar):
                if cid in seen_cid:
                    continue
                seen_cid.add(cid)
                checks_desc = "; ".join(
                    str(ch.get("desc") or ch.get("detail") or "")
                    for ch in (ar.get("checks") or [])
                    if isinstance(ch, dict) and (ch.get("desc") or ch.get("detail"))
                )
                derived_cases.append(
                    {
                        "id": cid,
                        "module": str(ar.get("stage") or "-"),
                        "title": str(ar.get("screen") or cid),
                        "expected": checks_desc,
                    }
                )
        if derived_cases:
            expected_cases = derived_cases
            cases_obj = {
                "ticket": ticket,
                "title": title,
                "summary": "自动从规则声明用例提取的完整用例清单（必须逐条按原 case_id 输出判定，跳过/未执行项必须如实标 NOT_TESTED 或 BLOCKED）",
                "cases": derived_cases,
            }

    # Resolve images directory
    if args.images_dir:
        images_dir = Path(args.images_dir)
    elif run_dir:
        images_dir = (run_dir / "images") if (run_dir / "images").is_dir() else run_dir
    else:
        images_dir = None

    images = _discover_screenshots(images_dir) if images_dir else []
    evidence_items, log_errors = _collect_evidence_bundle(run_dir, args.evidence)
    if existing_summary and existing_summary.get("assertion_results"):
        compact_assertions = []
        for ar in existing_summary["assertion_results"]:
            if not isinstance(ar, dict):
                continue
            compact_assertions.append(
                {
                    "case_id": ar.get("case_id"),
                    "case_ids": ar.get("case_ids"),
                    "stage": ar.get("stage"),
                    "screen": ar.get("screen"),
                    "status": ar.get("status"),
                    "reason_code": ar.get("reason_code"),
                    "has_negative_check": ar.get("has_negative_check"),
                    "forced_screenshot": ar.get("forced_screenshot"),
                    "screenshot_rel": ar.get("screenshot_rel"),
                    "anchor_matched": ar.get("anchor_matched"),
                    "anchor_missing": ar.get("anchor_missing"),
                    "checks": [
                        {
                            "type": ch.get("type"),
                            "target": ch.get("target"),
                            "status": ch.get("status"),
                            "detail": ch.get("detail"),
                        }
                        for ch in (ar.get("checks") or [])
                        if isinstance(ch, dict)
                    ],
                }
            )
        evidence_items.insert(
            0,
            {
                "file": "summary.json#assertion_results",
                "type": "assertion_results",
                "content": compact_assertions,
            },
        )

    if not images and not existing_summary and not evidence_items:
        print("[错误] 未找到任何截图、summary.json 或客观证据文件，请传入 --run-dir / --images-dir / --evidence。", file=sys.stderr)
        return 1

    try:
        cfg, _project = load_settings(Path(args.config), cli_project=args.project, required=True)
    except ProjectError as e:
        print(f"[错误] {e}", file=sys.stderr)
        return 1

    # Resolve output directory
    if args.out_dir:
        out_dir = Path(args.out_dir)
    elif run_dir:
        out_dir = run_dir
    else:
        slug = _safe_slug(ticket or title or (images_dir.name if images_dir else "qa"))
        out_dir = get_runs_dir(cfg) / f"report_{slug}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    vlm_cfg = cfg.get("vlm", {})

    vision_client = GeminiClient(
        api_key=vlm_cfg.get("api_key", ""),
        model=args.vision_model or vlm_cfg.get("model", "gemini-2.5-flash"),
        provider=vlm_cfg.get("provider", "gemini"),
        base_url=vlm_cfg.get("base_url", ""),
        proxy=vlm_cfg.get("proxy", ""),
        timeout=max(float(vlm_cfg.get("timeout", 60)), 90.0),
        task="vision",
    )
    report_client = GeminiClient(
        api_key=vlm_cfg.get("api_key", ""),
        model=args.report_model or vlm_cfg.get("model", "gemini-2.5-flash"),
        provider=vlm_cfg.get("provider", "gemini"),
        base_url=vlm_cfg.get("base_url", ""),
        proxy=vlm_cfg.get("proxy", ""),
        timeout=max(float(vlm_cfg.get("timeout", 60)), float(args.timeout)),
        task="report",
    )

    # Stage 1: Concurrent batch visual audit (reuse cached audit_summary.json if present & fresh)
    audit_json_path = out_dir / "audit_summary.json"
    cached_audit: Optional[Dict[str, Any]] = None
    if not args.reaudit and not args.skip_vlm and audit_json_path.exists():
        try:
            cand = json.loads(audit_json_path.read_text(encoding="utf-8-sig"))
            vm = str(cand.get("vision_model") or "")
            if vm and "仅本地" not in vm and int(cand.get("total_images", -1)) == len(images) and cand.get("records"):
                cached_audit = cand
        except Exception:
            cached_audit = None

    if cached_audit is not None:
        audit_summary = cached_audit
        print(
            f"[BuildReport][Audit] 复用已有审片摘要 ({audit_json_path.name}) | "
            f"模型: {audit_summary.get('vision_model')} | 截图: {audit_summary.get('total_images')} | "
            f"原耗时: {audit_summary.get('duration_sec', 0.0)}s（如需重审请加 --reaudit）"
        )
    else:
        audit_summary = run_batch_visual_audit(
            images=images,
            out_dir=out_dir,
            vision_client=vision_client,
            focus=args.focus,
            workers=max(1, args.audit_workers),
            skip_vlm=args.skip_vlm,
            existing_summary=existing_summary,
            reaudit=args.reaudit,
            source_dir=run_dir,
        )
        audit_json_path.write_text(json.dumps(audit_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Render HTML dashboard if requested
    html_path: Optional[Path] = None
    share_path: Optional[Path] = None
    if not args.no_html and audit_summary.get("records"):
        run_data = _build_html_run_data(
            run_id=out_dir.name,
            meta_title=f"{ticket} {title}".strip() or f"离线批量质检 ({out_dir.name})",
            audit_summary=audit_summary,
            existing_summary=existing_summary,
            log_errors=log_errors,
        )
        if not existing_summary or args.reaudit or not (out_dir / "summary.json").exists():
            (out_dir / "summary.json").write_text(json.dumps(run_data, ensure_ascii=False, indent=2), encoding="utf-8")
        html_path = render_html_report(run_data, out_dir / "report.html")
        share_path = render_html_report(run_data, out_dir / "report_share.html", embed_images=True)

    if args.skip_report_llm:
        print(f"[BuildReport] 已完成批量审片（跳过报告 LLM）| 截图: {audit_summary['total_images']} | 异常: {audit_summary['total_issues']}")
        print(f"[BuildReport] 审片摘要: {audit_json_path}")
        if html_path:
            print(f"[BuildReport] HTML报告: {html_path}")
        return 0

    if not report_client.is_configured():
        print("[错误] 未配置中转模型凭据，请在 .env.local 中配置 OPENAI_BASE_URL 和 OPENAI_API_KEY。", file=sys.stderr)
        return 1

    req_text = args.req.strip()
    if args.req_file:
        rp = Path(args.req_file)
        if not rp.exists():
            print(f"[错误] 需求文件不存在: {rp}", file=sys.stderr)
            return 1
        req_text = (req_text + "\n\n" + rp.read_text(encoding="utf-8-sig", errors="replace")).strip()

    # Build complete-case batches (NEVER silently truncate trailing cases!)
    batch_texts: List[str] = []
    if cases_obj is not None and expected_cases:
        case_batches = _batch_cases_for_prompt(
            expected_cases,
            max_batch_chars=48000,
            max_batch_cases=max(1, int(getattr(args, "max_batch_cases", 60) or 60)),
        )
        for b_idx, batch in enumerate(case_batches, start=1):
            payload = {
                "ticket": cases_obj.get("ticket", ""),
                "title": cases_obj.get("title", ""),
                "summary": cases_obj.get("summary", "") if b_idx == 1 else "",
                "open_questions": cases_obj.get("open_questions", []) if b_idx == 1 else [],
                "batch": f"{b_idx}/{len(case_batches)}",
                "cases": batch,
            }
            batch_texts.append(json.dumps(payload, ensure_ascii=False, indent=2))
    elif cases_raw_md:
        batch_texts = _batch_markdown_chunks(cases_raw_md, max_batch_chars=48000)
    else:
        batch_texts = [""]

    print(
        f"[BuildReport][Report] 调用中转模型撰写验收报告: {report_client.model} ({report_client.provider}) | "
        f"用例数: {len(expected_cases)} | 分批数: {len(batch_texts)} | 证据文件: {len(evidence_items)} | Logcat报错: {len(log_errors)}"
    )
    t_rep = time.time()
    batch_reports: List[Dict[str, Any]] = []
    try:
        for b_idx, b_text in enumerate(batch_texts, start=1):
            b_note = (
                f"当前为第 {b_idx}/{len(batch_texts)} 批完整用例，请务必对本批全部用例编号逐条输出判定，不要跳过任何一条。"
                if len(batch_texts) > 1
                else ""
            )
            user_prompt = _build_report_user_prompt(
                ticket=ticket,
                title=title,
                req_text=req_text,
                audit_summary=audit_summary,
                cases_batch_text=b_text,
                evidence_items=evidence_items,
                log_errors=log_errors,
                batch_note=b_note,
            )
            rep_part = report_client.generate_json(
                system_prompt=REPORT_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                images_jpeg=None,
                temperature=0.15,
                max_tokens=args.max_tokens,
            )
            batch_reports.append(rep_part)
    except VisionApiError as e:
        print(f"[错误] 调用中转模型撰写报告失败: {e}", file=sys.stderr)
        return 1
    rep_sec = round(time.time() - t_rep, 1)

    report_data = _merge_batch_reports(batch_reports)
    report_data = verify_and_finalize_report(
        report_data,
        expected_cases,
        audit_summary,
        existing_summary=existing_summary,
        evidence_items=evidence_items,
    )

    meta = {
        "ticket": ticket,
        "title": title or "真机 QA 验收报告",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "vision_model": audit_summary.get("vision_model", "-"),
        "report_model": report_client.model,
        "report_duration_sec": rep_sec,
        "audit_duration_sec": audit_summary.get("duration_sec", 0.0),
    }

    report_json_path = out_dir / "report_data.json"
    report_md_path = out_dir / "acceptance_report.md"
    report_json_path.write_text(
        json.dumps({"meta": meta, **report_data}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report_md_path.write_text(
        render_acceptance_md(report_data, audit_summary, meta),
        encoding="utf-8",
    )

    # Concise terminal summary for main agent (zero screenshot token waste!)
    bugs = report_data.get("bugs") or []
    cases = report_data.get("case_results") or []
    st_cnt = {"PASS": 0, "NEEDS_REVIEW": 0, "FAIL": 0, "BLOCKED": 0, "NOT_TESTED": 0}
    for c in cases:
        if isinstance(c, dict):
            s = str(c.get("status") or "NOT_TESTED").upper()
            st_cnt[s] = st_cnt.get(s, 0) + 1

    cov = report_data.get("coverage") or {}
    print(f"\n[BuildReport] 验收报告生成完成（耗时 {rep_sec}s）")
    print(f"[BuildReport] 总结论:   {report_data.get('verdict', 'UNKNOWN')} — {report_data.get('verdict_reason', '')}")
    print(
        f"[BuildReport] 用例统计: PASS={st_cnt['PASS']} | NEEDS_REVIEW={st_cnt['NEEDS_REVIEW']} | "
        f"FAIL={st_cnt['FAIL']} | BLOCKED={st_cnt['BLOCKED']} | NOT_TESTED={st_cnt['NOT_TESTED']}"
    )
    if cov:
        print(
            f"[BuildReport] 代码覆盖率: 执行 {cov.get('executed_cases', 0)}/{cov.get('total_cases', 0)} "
            f"({cov.get('execution_coverage_pct', 0.0)}%) | 硬证据 {cov.get('hard_evidence_cases', 0)}/{cov.get('total_cases', 0)} "
            f"({cov.get('hard_evidence_coverage_pct', 0.0)}%) | 自动判定 {cov.get('auto_judged_cases', 0)}/{cov.get('total_cases', 0)} "
            f"({cov.get('auto_judged_rate_pct', 0.0)}%) | 确定PASS率 {cov.get('verified_pass_rate_pct', 0.0)}%"
        )
    print(f"[BuildReport] 缺陷清单: 共 {len(bugs)} 条")
    for b in bugs[:8]:
        if isinstance(b, dict):
            print(f"  - [{b.get('severity', 'P2')}] {b.get('bug_id', '')}: {b.get('title', '')}")

    dbl = report_data.get("manual_double_check_screenshots") or []
    if dbl:
        rec_map = {r["filename"]: r["abs_path"] for r in (audit_summary.get("records") or [])}
        print("[BuildReport] 建议主控/人工复核的关键截图（≤3张）:")
        for fn in dbl[:3]:
            print(f"  - {fn} -> {rec_map.get(fn, fn)}")

    print(f"[BuildReport] 审片摘要: {audit_json_path}")
    print(f"[BuildReport] 报告JSON: {report_json_path}")
    print(f"[BuildReport] 验收MD:   {report_md_path}")
    if html_path:
        print(f"[BuildReport] HTML终审: {html_path}")
        print(f"[BuildReport] 单文件版: {share_path}")
        if args.open:
            webbrowser.open(html_path.as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
