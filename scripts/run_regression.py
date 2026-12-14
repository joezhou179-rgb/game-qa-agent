"""Repeatable regression & baseline runner for Schema v2.0 QA playbooks.

Runs a playbook end-to-end (live execution + optional proxy VLM audit & report build),
extracts strictly code-computed baseline metrics (auto-judgment rate, duration breakdown,
stability & logcat health), optionally compares against a saved baseline JSON, and can
persist a new JSON + Markdown baseline record.

Examples:
  # Full regression (live playbook + company proxy VLM audit + report + save baseline)
  python scripts/run_regression.py --rule <rule.json> --save-baseline <project>/baselines/<name>.json

  # Routine regression check before/after big changes (compare against saved baseline)
  python scripts/run_regression.py --rule <rule.json> --baseline <project>/baselines/<name>.json

  # Pure local deterministic regression (skip VLM/Report LLM)
  python scripts/run_regression.py --rule <rule.json> --local-only --baseline <project>/baselines/<name>.json

  # Recompute / compare baseline from an existing run directory (offline)
  python scripts/run_regression.py --from-run-dir <run_dir> --baseline <baseline.json>
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain.gemini_client import GeminiClient
from engine.playbook_runner import run_playbook
from engine.project import ProjectError, add_project_arg, load_settings, resolve_rule_path


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return None


def _unique_assertion_by_case(assertion_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Aggregate assertion records per case_id using strict worst-status precedence."""
    rank = {"FAIL": 3, "BLOCKED": 2, "PASS": 1}
    order: List[str] = []
    by_id: Dict[str, Dict[str, Any]] = {}
    for ar in assertion_results:
        if not isinstance(ar, dict):
            continue
        cids = []
        if isinstance(ar.get("case_ids"), list):
            cids.extend(str(x).strip() for x in ar["case_ids"] if str(x).strip())
        cid_single = str(ar.get("case_id") or "").strip()
        if cid_single and cid_single not in cids:
            cids.append(cid_single)
        st = str(ar.get("status") or "BLOCKED").strip().upper()
        for cid in cids:
            if cid not in by_id:
                order.append(cid)
                by_id[cid] = {
                    "case_id": cid,
                    "status": st,
                    "stage": str(ar.get("stage") or ""),
                    "screen": str(ar.get("screen") or ""),
                    "screenshot_rel": str(ar.get("screenshot_rel") or ""),
                }
            else:
                prev_st = by_id[cid]["status"]
                if rank.get(st, 0) > rank.get(prev_st, 0):
                    by_id[cid]["status"] = st
    return [by_id[cid] for cid in order]


def extract_baseline_metrics(
    run_dir: Path,
    *,
    rule_ref: str = "",
) -> Dict[str, Any]:
    """Compute standardized regression metrics strictly from code artifacts on disk."""
    summary = _load_json(run_dir / "summary.json")
    if not summary:
        raise FileNotFoundError(f"运行目录缺少 summary.json: {run_dir}")

    report_data = _load_json(run_dir / "report_data.json")
    audit_summary = _load_json(run_dir / "audit_summary.json")

    meta = summary.get("meta") or {}
    steps = [s for s in (summary.get("steps") or []) if isinstance(s, dict)]
    issues = [i for i in (summary.get("issues") or []) if isinstance(i, dict)]
    raw_assertions = [a for a in (summary.get("assertion_results") or []) if isinstance(a, dict)]
    case_assertions = _unique_assertion_by_case(raw_assertions)

    a_pass = sum(1 for a in case_assertions if a["status"] == "PASS")
    a_fail = sum(1 for a in case_assertions if a["status"] == "FAIL")
    a_blocked = sum(1 for a in case_assertions if a["status"] not in ("PASS", "FAIL"))

    decl_ids_raw = meta.get("declared_case_ids") or []
    declared_ids: List[str] = [str(x).strip() for x in decl_ids_raw if str(x).strip()]
    declared_map: Dict[str, Dict[str, Any]] = {}
    for dc in meta.get("declared_cases") or []:
        if isinstance(dc, dict) and str(dc.get("id") or "").strip():
            declared_map[str(dc["id"]).strip()] = dc

    cov = (report_data.get("coverage") or {}) if isinstance(report_data, dict) else {}
    total_cases = max(int(cov.get("total_cases") or 0), len(declared_ids), len(case_assertions))
    a_auto_cnt = a_pass + a_fail
    a_skipped = max(0, total_cases - len(case_assertions))
    a_auto_rate = round(a_auto_cnt * 100.0 / total_cases, 1) if total_cases > 0 else 0.0

    # End-to-end report layer metrics (present when build_report.py ran)
    has_report = isinstance(report_data, dict) and bool(cov)
    if has_report:
        r_pass = int(cov.get("verified_pass", 0))
        r_fail = int(cov.get("failed", 0))
        r_review = int(cov.get("needs_review", 0))
        r_blocked = int(cov.get("blocked", 0))
        r_not_tested = int(cov.get("not_tested", 0))
        r_auto_cnt = int(cov.get("auto_judged_cases", r_pass + r_fail))
        r_auto_rate: Optional[float] = round(r_auto_cnt * 100.0 / total_cases, 1) if total_cases > 0 else 0.0
        exec_cov_pct: Optional[float] = float(cov.get("execution_coverage_pct", 0.0))
        hard_ev_pct: Optional[float] = float(cov.get("hard_evidence_coverage_pct", 0.0))
        verdict = str(report_data.get("verdict") or "UNKNOWN").upper()
    else:
        r_pass = a_pass
        r_fail = a_fail
        r_review = 0
        r_blocked = a_blocked
        r_not_tested = a_skipped
        r_auto_cnt = None
        r_auto_rate = None
        exec_cov_pct = round(len(case_assertions) * 100.0 / total_cases, 1) if total_cases > 0 else 0.0
        hard_ev_pct = round(a_pass * 100.0 / total_cases, 1) if total_cases > 0 else 0.0
        if a_fail > 0:
            verdict = "FAIL"
        elif a_blocked > 0 or a_skipped > 0:
            verdict = "BLOCKED"
        elif total_cases > 0 and a_pass == total_cases:
            verdict = "PASS_LOCAL_ONLY"
        else:
            verdict = "UNKNOWN"

    playbook_sec = round(float(meta.get("duration_sec") or 0.0), 1)
    rep_meta = (report_data.get("meta") or {}) if isinstance(report_data, dict) else {}
    audit_sec = round(
        float(
            rep_meta.get("audit_duration_sec")
            or (audit_summary.get("duration_sec") if isinstance(audit_summary, dict) else 0.0)
            or 0.0
        ),
        1,
    )
    report_sec = round(float(rep_meta.get("report_duration_sec") or 0.0), 1)
    total_sec = round(playbook_sec + audit_sec + report_sec, 1)

    recovery_logs = [str(x) for x in (meta.get("recovery_logs") or []) if str(x).strip()]
    stages_blocked = sum(1 for s in steps if str(s.get("step_role") or "") == "entry_gate" and str(s.get("assertion_status") or "").upper() == "BLOCKED")
    p2_popups = sum(1 for it in issues if str(it.get("source") or "") == "self_heal")
    logcat_p0_p1 = sum(
        1
        for it in issues
        if str(it.get("source") or "") == "logcat" and str(it.get("severity") or "").upper() in ("P0", "P1")
    )

    rep_case_map: Dict[str, Dict[str, Any]] = {}
    if isinstance(report_data, dict):
        for c in report_data.get("case_results") or []:
            if isinstance(c, dict) and c.get("case_id"):
                rep_case_map[str(c["case_id"]).strip()] = c

    per_case: List[Dict[str, Any]] = []
    assert_map = {a["case_id"]: a for a in case_assertions}
    ordered_ids: List[str] = []
    for cid in declared_ids:
        if cid not in ordered_ids:
            ordered_ids.append(cid)
    for a in case_assertions:
        if a["case_id"] not in ordered_ids:
            ordered_ids.append(a["case_id"])
    for cid in rep_case_map:
        if cid not in ordered_ids:
            ordered_ids.append(cid)

    for cid in ordered_ids:
        a = assert_map.get(cid)
        rc = rep_case_map.get(cid) or {}
        dc = declared_map.get(cid) or {}
        per_case.append(
            {
                "case_id": cid,
                "stage": str((a or {}).get("stage") or dc.get("module") or rc.get("module") or ""),
                "screen": str((a or {}).get("screen") or dc.get("title") or rc.get("title") or ""),
                "assertion_status": str(a["status"]) if a else "SKIPPED",
                "report_status": str(rc.get("status") or "-").upper() if rc else "-",
                "evidence_gate": str(rc.get("evidence_gate") or "-") if rc else "-",
                "screenshot_rel": str((a or {}).get("screenshot_rel") or ""),
            }
        )

    return {
        "schema_version": "1.0",
        "recorded_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "ticket": str(meta.get("ticket") or rep_meta.get("ticket") or ""),
        "rule": rule_ref or str(meta.get("rule_name") or ""),
        "run_id": str(summary.get("run_id") or run_dir.name),
        "run_dir": str(run_dir.resolve()),
        "mode": "full" if has_report else "local_only",
        "device_model": str(meta.get("device_model") or ""),
        "package": str(meta.get("package") or ""),
        "vision_model": str(rep_meta.get("vision_model") or (audit_summary.get("vision_model") if isinstance(audit_summary, dict) else "-") or "-"),
        "report_model": str(rep_meta.get("report_model") or "-"),
        "metrics": {
            "calculated_by": "code",
            "total_cases": total_cases,
            "assertion_pass": a_pass,
            "assertion_fail": a_fail,
            "assertion_blocked": a_blocked,
            "assertion_skipped": a_skipped,
            "assertion_auto_judged_cases": a_auto_cnt,
            "assertion_auto_judged_rate_pct": a_auto_rate,
            "report_verified_pass": r_pass if has_report else None,
            "report_failed": r_fail if has_report else None,
            "report_needs_review": r_review if has_report else None,
            "report_blocked": r_blocked if has_report else None,
            "report_not_tested": r_not_tested if has_report else None,
            "report_auto_judged_cases": r_auto_cnt,
            "report_auto_judged_rate_pct": r_auto_rate,
            "execution_coverage_pct": exec_cov_pct,
            "hard_evidence_coverage_pct": hard_ev_pct,
            "playbook_duration_sec": playbook_sec,
            "audit_duration_sec": audit_sec,
            "report_duration_sec": report_sec,
            "total_duration_sec": total_sec,
            "steps_count": len(steps),
            "stages_blocked": stages_blocked,
            "recovery_count": len(recovery_logs),
            "p2_popup_count": p2_popups,
            "logcat_p0_p1_count": logcat_p0_p1,
            "verdict": verdict,
        },
        "recovery_logs": recovery_logs,
        "per_case": per_case,
    }


def compare_with_baseline(
    current: Dict[str, Any],
    baseline: Dict[str, Any],
    *,
    duration_tol_pct: float = 35.0,
    duration_tol_sec: float = 15.0,
) -> Dict[str, Any]:
    """Compare current regression metrics against a saved baseline record."""
    cm = current.get("metrics") or {}
    bm = baseline.get("metrics") or {}
    failures: List[str] = []
    warnings: List[str] = []

    c_ar = float(cm.get("assertion_auto_judged_rate_pct") or 0.0)
    b_ar = float(bm.get("assertion_auto_judged_rate_pct") or 0.0)
    if c_ar < b_ar:
        failures.append(f"断言自动判定比例下降: {c_ar}% < 基线 {b_ar}%")

    c_rr = cm.get("report_auto_judged_rate_pct")
    b_rr = bm.get("report_auto_judged_rate_pct")
    if c_rr is not None and b_rr is not None and float(c_rr) < float(b_rr):
        failures.append(f"端到端报告自动判定比例下降: {c_rr}% < 基线 {b_rr}%")

    if int(cm.get("assertion_fail") or 0) > int(bm.get("assertion_fail") or 0):
        failures.append(f"断言 FAIL 数量增加: {cm.get('assertion_fail')} > 基线 {bm.get('assertion_fail')}")
    if int(cm.get("assertion_blocked") or 0) > int(bm.get("assertion_blocked") or 0):
        failures.append(f"断言 BLOCKED 数量增加: {cm.get('assertion_blocked')} > 基线 {bm.get('assertion_blocked')}")
    if int(cm.get("stages_blocked") or 0) > int(bm.get("stages_blocked") or 0):
        failures.append(f"阶段入口阻断增加: {cm.get('stages_blocked')} > 基线 {bm.get('stages_blocked')}")
    if int(cm.get("logcat_p0_p1_count") or 0) > int(bm.get("logcat_p0_p1_count") or 0):
        failures.append(f"Logcat P0/P1 报错增加: {cm.get('logcat_p0_p1_count')} > 基线 {bm.get('logcat_p0_p1_count')}")

    c_dur = float(cm.get("playbook_duration_sec") or 0.0)
    b_dur = float(bm.get("playbook_duration_sec") or 0.0)
    if b_dur > 0:
        max_ok = max(b_dur * (1.0 + duration_tol_pct / 100.0), b_dur + duration_tol_sec)
        if c_dur > max_ok:
            warnings.append(f"真机执行耗时明显变慢: {c_dur}s > 基线 {b_dur}s (警戒线 {round(max_ok, 1)}s)")

    if int(cm.get("recovery_count") or 0) > int(bm.get("recovery_count") or 0):
        warnings.append(f"三级回退触发次数增加: {cm.get('recovery_count')} > 基线 {bm.get('recovery_count')}")

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "warnings": warnings,
        "delta": {
            "assertion_auto_judged_rate_pct": round(c_ar - b_ar, 1),
            "report_auto_judged_rate_pct": (
                round(float(c_rr) - float(b_rr), 1) if (c_rr is not None and b_rr is not None) else None
            ),
            "playbook_duration_sec": round(c_dur - b_dur, 1),
            "total_duration_sec": round(
                float(cm.get("total_duration_sec") or 0.0) - float(bm.get("total_duration_sec") or 0.0), 1
            ),
        },
    }


def render_baseline_md(
    record: Dict[str, Any],
    comparison: Optional[Dict[str, Any]] = None,
    baseline_rel_hint: str = "",
) -> str:
    m = record.get("metrics") or {}
    ticket = record.get("ticket") or "REGRESSION"
    rule = record.get("rule") or "-"
    run_dir_uri = Path(record["run_dir"]).as_uri() if record.get("run_dir") else ""

    lines = [
        f"# {ticket} 回归基线记录",
        "",
        f"- **基线采样时间**：{record.get('recorded_at', '-')}",
        f"- **回归规则**：`{rule}`",
        f"- **运行模式**：`{record.get('mode', '-')}` ｜ **设备**：`{record.get('device_model') or '-'}` ｜ **包名**：`{record.get('package') or '-'}`",
        f"- **审片/报告模型**：`{record.get('vision_model', '-')}` / `{record.get('report_model', '-')}`",
        f"- **对应运行目录**：[{record.get('run_id', '-')}]({run_dir_uri})" if run_dir_uri else f"- **运行 ID**：`{record.get('run_id', '-')}`",
        "",
        "## 1. 核心基线指标（代码严格计算）",
        "",
        "| 指标 | 基线值 | 说明 |",
        "|---|---|---|",
        f"| 断言层自动判定比例 | **{m.get('assertion_auto_judged_rate_pct', 0.0)}%** ({m.get('assertion_auto_judged_cases', 0)}/{m.get('total_cases', 0)}) | PASS={m.get('assertion_pass', 0)} / FAIL={m.get('assertion_fail', 0)} / BLOCKED={m.get('assertion_blocked', 0)} |",
    ]
    if m.get("report_auto_judged_rate_pct") is not None:
        lines.append(
            f"| 端到端报告自动判定比例 | **{m.get('report_auto_judged_rate_pct')}%** ({m.get('report_auto_judged_cases')}/{m.get('total_cases', 0)}) | "
            f"VERIFIED PASS={m.get('report_verified_pass')} / FAIL={m.get('report_failed')} / NEEDS_REVIEW={m.get('report_needs_review')} / BLOCKED={m.get('report_blocked')} |"
        )
    lines.extend(
        [
            f"| 真机脚本实际耗时 | **{m.get('playbook_duration_sec', 0.0)}s** | 共 {m.get('steps_count', 0)} 步，阶段阻断 {m.get('stages_blocked', 0)} 次 |",
            f"| 审片 + 报告耗时 | **{m.get('audit_duration_sec', 0.0)}s + {m.get('report_duration_sec', 0.0)}s** | 端到端总耗时 **{m.get('total_duration_sec', 0.0)}s** |",
            f"| 稳定性与健康度 | 回退 {m.get('recovery_count', 0)} 次 ｜ 意外弹窗 P2={m.get('p2_popup_count', 0)} ｜ Logcat P0/P1={m.get('logcat_p0_p1_count', 0)} | 总结论：`{m.get('verdict', '-')}` |",
            "",
            "## 2. 逐用例基线状态",
            "",
            "| 用例编号 | 阶段/画面 | 断言层结论 | 报告层结论 | 证据门禁 |",
            "|---|---|---|---|---|",
        ]
    )
    for item in record.get("per_case") or []:
        lines.append(
            f"| `{item.get('case_id', '')}` | {item.get('screen', '')} | {item.get('assertion_status', '-')} | "
            f"{item.get('report_status', '-')} | {item.get('evidence_gate', '-')} |"
        )

    if comparison is not None:
        lines.extend(
            [
                "",
                "## 3. 与基线对比结果",
                "",
                f"- **回归判定**：{'✅ PASS（无退化）' if comparison.get('passed') else '❌ REGRESSION（检测到退化）'}",
                f"- **耗时差值**：真机 `{comparison['delta'].get('playbook_duration_sec'):+.1f}s` ｜ 总计 `{comparison['delta'].get('total_duration_sec'):+.1f}s`",
            ]
        )
        for f in comparison.get("failures") or []:
            lines.append(f"- ❌ 退化项：{f}")
        for w in comparison.get("warnings") or []:
            lines.append(f"- ⚠️ 预警项：{w}")

    cmd_sec_no = 4 if comparison is not None else 3
    base_cmd_path = baseline_rel_hint or f"baselines/{Path(rule).stem}_baseline.json"
    lines.extend(
        [
            "",
            f"## {cmd_sec_no}. 后续每次大改前的一键回归命令",
            "",
            "```powershell",
            f'python scripts/run_regression.py --rule {rule} --baseline "{base_cmd_path}"',
            "# 若仅快速验证本地真机执行与确定性断言（跳过云端审片与写报告）：",
            f'python scripts/run_regression.py --rule {rule} --local-only --baseline "{base_cmd_path}"',
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def _run_build_report(
    run_dir: Path,
    *,
    config_path: Path,
    project_arg: str,
    skip_vlm: bool,
    audit_workers: int,
) -> int:
    cmd = [
        sys.executable,
        str(ROOT / "build_report.py"),
        "--run-dir",
        str(run_dir),
        "--config",
        str(config_path),
        "--audit-workers",
        str(max(1, audit_workers)),
    ]
    if project_arg:
        cmd.extend(["--project", project_arg])
    if skip_vlm:
        cmd.append("--skip-vlm")
    proc = subprocess.run(cmd, cwd=str(ROOT), check=False)
    return int(proc.returncode)


def main() -> int:
    parser = argparse.ArgumentParser(description="Schema v2.0 规则一键回归与基线对比工具")
    parser.add_argument("--config", default=str(ROOT / "config.json"), help="框架配置文件路径")
    add_project_arg(parser)
    parser.add_argument("--rule", default="", help="规则文件名或路径（如 fish_12365_book_share.json）")
    parser.add_argument("--from-run-dir", default="", help="跳过真机运行，直接基于已有运行目录核算/保存/对比基线")
    parser.add_argument("--local-only", action="store_true", help="仅跑真机执行与本地确定性断言，跳过 build_report 云端审片与写报告")
    parser.add_argument("--skip-vlm", action="store_true", help="调用 build_report 时跳过视觉审片，仅跑报告合成与证据门禁")
    parser.add_argument("--audit-workers", type=int, default=3, help="build_report 并发审片线程数")
    parser.add_argument("--stage", default="", help="仅运行指定阶段")
    parser.add_argument("--adb", default="", help="手动指定 adb.exe 路径")
    parser.add_argument("--serial", default="", help="手动指定设备序列号")
    parser.add_argument("--package", default="", help="手动指定游戏包名")
    parser.add_argument("--non-interactive", action="store_true", help="非交互模式")
    parser.add_argument("--baseline", default="", help="已有基线 JSON 路径（用于回归对比；若退化则退出码为 2）")
    parser.add_argument("--save-baseline", default="", help="保存本次基线到指定 JSON 路径（并自动生成同名 .md）")
    parser.add_argument("--duration-tolerance-pct", type=float, default=35.0, help="耗时预警允许波动百分比（默认 35%%）")
    parser.add_argument("--duration-tolerance-sec", type=float, default=15.0, help="耗时预警允许波动秒数（默认 15s）")
    args = parser.parse_args()

    config_path = Path(args.config)
    rule_label = args.rule.strip()

    if args.from_run_dir:
        run_dir = Path(args.from_run_dir).resolve()
        if not run_dir.exists():
            print(f"[错误] 运行目录不存在: {run_dir}", file=sys.stderr)
            return 1
    else:
        if not rule_label:
            print("[错误] 请提供 --rule <规则文件> 或 --from-run-dir <运行目录>", file=sys.stderr)
            return 1
        try:
            cfg, project = load_settings(config_path, cli_project=args.project, required=True)
            rule_path = resolve_rule_path(rule_label, project)
        except (ProjectError, FileNotFoundError) as e:
            print(f"[错误] {e}", file=sys.stderr)
            return 1

        vlm = cfg.get("vlm", {})
        client = GeminiClient(
            api_key=vlm.get("api_key", ""),
            model=vlm.get("model", "gemini-2.5-flash"),
            provider=vlm.get("provider", "gemini"),
            base_url=vlm.get("base_url", ""),
            proxy=vlm.get("proxy", ""),
            timeout=float(vlm.get("timeout", 60)),
            task="vision",
        )
        report_html = run_playbook(
            rule_path=rule_path,
            cfg=cfg,
            root_dir=ROOT,
            client=client,
            adb_path=args.adb or None,
            serial=args.serial or None,
            package_override=args.package or "",
            stage_filter=args.stage or "",
            allow_cmd=False,
            non_interactive=args.non_interactive,
            enable_vlm_audit=False,
            audit_workers=args.audit_workers,
        )
        run_dir = report_html.parent

        if not args.local_only:
            rc = _run_build_report(
                run_dir,
                config_path=config_path,
                project_arg=args.project or "",
                skip_vlm=args.skip_vlm,
                audit_workers=args.audit_workers,
            )
            if rc != 0:
                print(f"[错误] build_report.py 执行失败 (exit={rc})", file=sys.stderr)
                return rc

    record = extract_baseline_metrics(run_dir, rule_ref=rule_label)
    comparison: Optional[Dict[str, Any]] = None
    exit_code = 0

    if args.baseline:
        base_path = Path(args.baseline)
        base_data = _load_json(base_path)
        if not base_data:
            print(f"[错误] 基线文件不存在或无法解析: {base_path}", file=sys.stderr)
            return 1
        comparison = compare_with_baseline(
            record,
            base_data,
            duration_tol_pct=args.duration_tolerance_pct,
            duration_tol_sec=args.duration_tolerance_sec,
        )
        if not comparison["passed"]:
            exit_code = 2

    if args.save_baseline:
        out_json = Path(args.save_baseline)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        out_md = out_json.with_suffix(".md")
        out_md.write_text(
            render_baseline_md(record, comparison, baseline_rel_hint=args.save_baseline),
            encoding="utf-8",
        )
        print(f"[Baseline] 已保存基线 JSON: {out_json}")
        print(f"[Baseline] 已保存基线说明: {out_md}")

    m = record["metrics"]
    print("\n================ 回归基线摘要 ================")
    print(f"规则/单号:   {record['rule']} ({record['ticket']}) | 模式: {record['mode']}")
    print(f"运行目录:    {record['run_dir']}")
    print(
        f"断言自动判定: {m['assertion_auto_judged_cases']}/{m['total_cases']} ({m['assertion_auto_judged_rate_pct']}%) "
        f"[PASS={m['assertion_pass']} FAIL={m['assertion_fail']} BLOCKED={m['assertion_blocked']}]"
    )
    if m["report_auto_judged_rate_pct"] is not None:
        print(
            f"报告自动判定: {m['report_auto_judged_cases']}/{m['total_cases']} ({m['report_auto_judged_rate_pct']}%) "
            f"[VERIFIED_PASS={m['report_verified_pass']} FAIL={m['report_failed']} NEEDS_REVIEW={m['report_needs_review']} BLOCKED={m['report_blocked']}]"
        )
    print(
        f"实际耗时:    真机 {m['playbook_duration_sec']}s | 审片 {m['audit_duration_sec']}s | "
        f"报告 {m['report_duration_sec']}s | 总计 {m['total_duration_sec']}s"
    )
    print(
        f"稳定性指标:  回退={m['recovery_count']} | P2弹窗={m['p2_popup_count']} | "
        f"Logcat P0/P1={m['logcat_p0_p1_count']} | 结论={m['verdict']}"
    )
    if comparison is not None:
        print(f"基线对比:    {'PASS（无退化）' if comparison['passed'] else 'FAIL（检测到退化）'}")
        for item in comparison["failures"]:
            print(f"  [退化] {item}")
        for item in comparison["warnings"]:
            print(f"  [预警] {item}")
    print("==============================================")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
