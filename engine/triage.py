"""Black-box failure auto-triage & Teambition bug-draft generator.

Analyzes any completed run directory (`summary.json`) offline (0 Token, pure deterministic):
  1. Separates NEW vs KNOWN baseline issues.
  2. Routes each issue to a suggested owner (`前端` / `后端` / `配置/策划` / `测试环境`) with
     explicit evidence strength and concrete next-step verification guidance.
  3. Emits ready-to-file Markdown (`triage_report.md`) and JSON (`triage_drafts.json`)
     bug drafts that map cleanly to Teambition task fields.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from engine.issue_baseline import classify_issues_against_baseline, compute_issue_fingerprint


_SERVER_SIGNAL_RE = re.compile(
    r"NetWorkError|NetworkError|code\[[^\]]+\]|HTTP/[0-9.]+ [45]\d\d|TimeoutException|SocketException|HttpRequestException|接口报错|CDN下载失败|DNS文件下载失败",
    re.I,
)
_CONFIG_SIGNAL_RE = re.compile(
    r"配置真值|from_config|配置驱动断言|UI_TXT_|STR_|LANG_|\{\d+\}|漏翻|未翻译|InvalidKeyException",
    re.I,
)
_ENV_SIGNAL_RE = re.compile(
    r"TutorialBlocked|AnchorNotFound|StageEntryAnchorMissing|SelfHealBlocked|UnexpectedPopup|强引导",
    re.I,
)
_CLIENT_SIGNAL_RE = re.compile(
    r"Crash|ANR|NullRef|NullReferenceException|MissingReferenceException|UnityException|UnityError|ModelRender|UILayout|BlackScreen|BlackFlash|MagentaShader|ScreenFreeze|OscillationLoop|PerfRedline|AnimationGlitch",
    re.I,
)


def infer_owner_triage(issue: Dict[str, Any], step_protocols: Optional[List[Dict[str, Any]]] = None) -> Dict[str, str]:
    """Deterministically infer suggested owner + evidence strength + next check for an issue."""
    cat = str(issue.get("category") or "")
    src = str(issue.get("source") or "")
    title = str(issue.get("title") or "")
    desc = str(issue.get("description") or "")
    logs = "\n".join(str(x) for x in (issue.get("log_snippet") or [])[:6])
    blob = f"{cat} {src} {title} {desc} {logs}"

    proto_errs = [p for p in (step_protocols or []) if p.get("kind") == "error"]

    if proto_errs or _SERVER_SIGNAL_RE.search(blob):
        err_hint = f"{proto_errs[0].get('cmd')} (code={proto_errs[0].get('code')})" if proto_errs else "网络/协议错误日志"
        return {
            "owner": "后端 (Server)",
            "evidence_level": "强证据（协议/错误码实锤）" if proto_errs else "中证据（网络异常日志，建议核对服务端日志）",
            "reason": f"捕获到接口/网络异常：{err_hint}",
            "next_step": "携带协议名、错误码与时间戳核查后端服务日志、回包与数据库状态。",
        }

    if _ENV_SIGNAL_RE.search(blob):
        return {
            "owner": "测试前置/环境 (QA/Env)",
            "evidence_level": "强证据（黑盒前置门禁）",
            "reason": f"触发前置/自愈护栏（{cat}），需先确认测试账号状态或入口是否变更",
            "next_step": "核对测试号快照/强引导状态或页面文案是否改版，确认非环境问题后再转研发。",
        }

    if _CONFIG_SIGNAL_RE.search(blob) or cat == "Localization":
        return {
            "owner": "配置 / 策划 (Config/LQA)",
            "evidence_level": "强证据（配置真值/裸Key实锤）" if ("配置真值" in blob or "{" in blob or "UI_TXT_" in blob) else "中证据（画面本地化疑似异常，建议核对多语言表）",
            "reason": "界面显示值与配置表真值不符，或出现未替换本地化 Key / 占位符 / 漏翻",
            "next_step": "用 config_reader.py --find / --schema 核对最新 Excel 配置表与多语言表；若表正确则转前端查读表口径。",
        }

    if _CLIENT_SIGNAL_RE.search(blob) or src in ("pixel", "vlm", "vlm_video_pass1", "vlm_video_pass2"):
        strong = src in ("logcat", "pixel") or cat in ("Crash", "ANR", "NullRef")
        return {
            "owner": "前端 (Client)",
            "evidence_level": "强证据（堆栈/像素哨兵实锤）" if strong else "中证据（视觉审片命中，建议复核原图）",
            "reason": f"客户端运行时报错或渲染/UI/动效表现异常（{cat}）",
            "next_step": "附上高清截图与 Logcat 堆栈转前端排查；必要时进入白盒归因模式只读核对对应 View/Prefab。",
        }

    return {
        "owner": "待复核 (Triage Needed)",
        "evidence_level": "待核实（需人工结合截图与接口复判）",
        "reason": f"黑盒断言或常规巡检失败（{cat or src}）",
        "next_step": "复核现场截图、操作路径与前后端回包后再分派。",
    }


def generate_triage_report(
    run_dir: Path,
    *,
    baseline_path: Optional[Path] = None,
    include_known: bool = False,
) -> Tuple[Path, Path, Dict[str, Any]]:
    """Read `<run_dir>/summary.json` and emit `triage_report.md` + `triage_drafts.json`."""
    summary_path = run_dir / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"未找到运行摘要文件: {summary_path}")

    data = json.loads(summary_path.read_text(encoding="utf-8-sig"))
    meta = data.get("meta") or {}
    steps = data.get("steps") or []
    step_map = {int(s.get("step", 0)): s for s in steps if isinstance(s, dict)}
    raw_issues = data.get("issues") or []

    new_issues, known_issues, bstats = classify_issues_against_baseline(raw_issues, baseline_path=baseline_path)
    target_issues = (new_issues + known_issues) if include_known else new_issues

    drafts: List[Dict[str, Any]] = []
    owner_counts: Dict[str, int] = {}

    for idx, it in enumerate(target_issues, start=1):
        step_no = int(it.get("step") or 0)
        step_rec = step_map.get(step_no) or {}
        step_protos = step_rec.get("protocols") or []
        routed = infer_owner_triage(it, step_protocols=step_protos)
        owner = routed["owner"]
        owner_counts[owner] = owner_counts.get(owner, 0) + 1

        img_rel = str(it.get("image_rel") or "")
        img_abs = str((run_dir / img_rel).resolve()) if img_rel else ""
        sev = str(it.get("severity") or "P2")
        cat = str(it.get("category") or "General")
        title = str(it.get("title") or "疑似异常").strip()
        fp = str(it.get("fingerprint") or compute_issue_fingerprint(it))

        bug_title = f"[{sev}][{cat}] {title}"
        repro = [str(x) for x in (it.get("repro_steps") or [])]
        logs = [str(x) for x in (it.get("log_snippet") or [])[:12]]
        proto_lines = [
            f"{p.get('cmd')}" + (f" [ERR:{p.get('code')}]" if p.get("kind") == "error" else "")
            for p in step_protos[:8]
        ]

        drafts.append(
            {
                "index": idx,
                "fingerprint": fp,
                "baseline_status": it.get("baseline_status", "NEW"),
                "known_ticket": it.get("known_ticket", ""),
                "severity": sev,
                "category": cat,
                "suggested_owner": owner,
                "evidence_level": routed["evidence_level"],
                "triage_reason": routed["reason"],
                "next_step": routed["next_step"],
                "bug_title": bug_title,
                "screen_name": str(it.get("screen_name") or ""),
                "step": step_no,
                "description": str(it.get("description") or ""),
                "screenshot_path": img_abs,
                "repro_steps": repro,
                "protocols": proto_lines,
                "log_snippet": logs,
                "device": f"{meta.get('device_model', '')} ({meta.get('device_serial', '')})".strip(),
                "package": str(meta.get("package") or ""),
            }
        )

    md_lines: List[str] = [
        f"# 自动分流与提单草稿 · {data.get('run_id', run_dir.name)}",
        "",
        f"- **设备**：{meta.get('device_model', '-')} (`{meta.get('device_serial', '-')}`)",
        f"- **包名**：`{meta.get('package', '-')}`",
        f"- **异常统计**：总计 `{len(raw_issues)}` 条 ｜ 🔥 本次新增 `{len(new_issues)}` 条 ｜ 📎 已知基线 `{len(known_issues)}` 条",
        f"- **分流汇总**：" + (" / ".join(f"{k}: {v}" for k, v in owner_counts.items()) if owner_counts else "无待分流新增异常"),
        "",
    ]

    if not drafts:
        md_lines.append("> ✅ 本次无新增待提单异常（历史已知基线已自动过滤；如需包含请加 `--include-known`）。")
    else:
        md_lines.extend(
            [
                "| # | 级别 | 状态 | 建议指派 | 证据强度 | 标题 | 指纹 |",
                "| :---: | :---: | :---: | :--- | :--- | :--- | :---: |",
            ]
        )
        for d in drafts:
            st_lbl = "🔥新增" if d["baseline_status"] == "NEW" else f"已知({d['known_ticket'] or '-'})"
            md_lines.append(
                f"| {d['index']} | **{d['severity']}** | {st_lbl} | {d['suggested_owner']} | {d['evidence_level']} | {d['bug_title']} | `{d['fingerprint']}` |"
            )
        md_lines.append("")
        md_lines.append("---")
        md_lines.append("")
        md_lines.append("## Teambition 一键提单草稿")
        md_lines.append("")
        for d in drafts:
            md_lines.append(f"### {d['index']}. {d['bug_title']}")
            md_lines.append(f"- **建议指派**：{d['suggested_owner']}（{d['evidence_level']}）")
            md_lines.append(f"- **分流依据**：{d['triage_reason']}")
            md_lines.append(f"- **下一步建议**：{d['next_step']}")
            md_lines.append(f"- **环境**：{d['device']} ｜ `{d['package']}` ｜ 界面：{d['screen_name']} (Step #{d['step']})")
            md_lines.append(f"- **现象描述**：{d['description']}")
            if d["screenshot_path"]:
                md_lines.append(f"- **现场截图**：`{d['screenshot_path']}`")
            if d["protocols"]:
                md_lines.append(f"- **时间窗协议**：`{', '.join(d['protocols'])}`")
            if d["repro_steps"]:
                md_lines.append("- **复现步骤**：")
                for n, r in enumerate(d["repro_steps"], start=1):
                    md_lines.append(f"  {n}. {r}")
            if d["log_snippet"]:
                md_lines.append("- **关键日志**：")
                md_lines.append("```text")
                md_lines.extend(d["log_snippet"])
                md_lines.append("```")
            md_lines.append("")

    md_path = run_dir / "triage_report.md"
    json_path = run_dir / "triage_drafts.json"
    summary_obj = {
        "run_id": data.get("run_id", run_dir.name),
        "baseline_diff": bstats,
        "owner_counts": owner_counts,
        "draft_count": len(drafts),
        "drafts": drafts,
    }
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    json_path.write_text(json.dumps(summary_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return md_path, json_path, summary_obj
