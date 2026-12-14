"""Outsourced 6-Dimension QA Test Case Designer (Powered by Company Proxy LLM).

Automatically loads matched domain knowledge & coupling registries from the active
project pack's `kb_dir`, then delegates deep 6-dimension test matrix divergence to
the OpenAI-compatible company proxy model configured in `.env.local`.

Outputs:
  - case_matrix.json : Machine-readable cases (directly consumable by build_report.py)
  - case_matrix.md   : Human-readable review matrix for 30-second alignment
  - kb_loaded.json   : Traceability of matched knowledge base files & coupling rows

Usage:
  py design_cases.py --ticket TICKET-123 --req-file path/to/spec.md
  py design_cases.py --ticket TICKET-124 --req "功能需求描述..." --keywords "分享,社交"
  py design_cases.py --ticket TICKET-124 --req-file spec.md --dry-run
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from brain.gemini_client import GeminiClient, VisionApiError
from engine.project import ProjectError, add_project_arg, get_runs_dir, load_settings


ROOT = Path(__file__).resolve().parent

DIMENSIONS_ORDER = [
    "入口与Tab",
    "真实落盘闭环",
    "枚举与状态",
    "数据边界极值",
    "异常与日志",
    "耦合回归",
]

DESIGN_SYSTEM_PROMPT = """你是一名资深手游 QA 架构师，精通黑盒测试设计、防漏发散与实机验收闭环。
你的任务是根据给定的【需求原文】、【补充备注】以及【已加载的游戏系统知识库与耦合登记表】，严格按「6 维深度用例发散」规则输出一份**可直接用于真机验收的原子化测试矩阵**。

## 强制遵循的 6 个发散维度（绝不照搬策划案字面）
1. **入口与Tab**（`入口与Tab`）：排查同模块所有兄弟页签、二级入口、共用 UI（例如图鉴必拆主题/地区常规/地区异化/水生生态区 + 共用排行榜入口）。
2. **真实落盘闭环**（`真实落盘闭环`）：严禁停留在弹窗/Toast 表象！所有操作必须明确校验最终落盘产物（如保存本地→ADB 校验相册新增原图与画质/无测试水印；俱乐部分享→进聊天核实落地卡片与数值；领奖→核对背包/货币精确增量；三方渠道→核实真实拉起与返回恢复）。
3. **枚举与状态**（`枚举与状态`）：全枚举穷举，**严格禁止合并用例**！一个状态（可点击/置灰/隐藏）、一个渠道（保存本地/俱乐部/微信/朋友圈/QQ/QQ空间/微博/抖音等）、一个档位、一个页签各拆一条，绝不合并、绝不抽样。
4. **数据边界极值**（`数据边界极值`）：0 值（如评分 0、余额 0）、空态、未上榜、1、消耗-1/刚好/消耗+1、最大值、超长文案截断、跨界面/排行榜与详情数值交叉一致。
5. **异常与日志**（`异常与日志`）：未安装三方 App、未登录、前置未满足（如未加俱乐部/未解锁/未捕获）、权限拒绝、快速连点防抖、拉起三方后取消返回游戏恢复、弱网/断线/切后台/重登恢复；且每类关键操作必须明确核查 `logcat` 后台报错（抓出前端静默但后台报 `E/Unity` 或 SDK Error 的隐性 Bug）。
6. **耦合回归**（`耦合回归`）：基于加载到的知识库与耦合点，检查改动是否波及共用组件、旧入口、关联模块（红点/弹窗/背包/邮件/排行榜/俱乐部/社交等）。耦合用例的 `module` 必须以 `XX耦合` 结尾（如 `社交耦合`、`俱乐部耦合`、`红点耦合`），并统一放在 `cases` 数组末尾。

## 绝对红线
- **禁止合并用例**：禁止出现“验证XX功能正常”“验证边界值”“验证全部渠道”这类笼统汇总用例，一条用例只验证一个明确测试点。
- **不生成「多端同步」用例**：本项目为单端游戏，禁止任何双端同步/多端一致性用例（但仍须覆盖客户端←服务端数据一致、跨界面刷新、重登恢复）。
- **不生成「数据埋点」用例**：埋点不由 QA 测，直接忽略。
- **需求未明确绝不脑补**：遇到口径冲突或需求未写清但影响测试结果的点，写入对应测试用例（`expected` 标明「待确定：...」），并归并到 `open_questions` 清单（供 30 秒轻确认门向人核实）。
- **强制时间归属判定**：涉及倒计时/周期/解锁天数时必须明确判定属于 `A_global_server`（全服统一时间，改时服）、`B_personal_db`（个人库生命周期时间，仅改白名单测试号库字段）还是 `C_hybrid`（混合型）；若无时间周期则填 `N/A`。
- **真机安全红线**：凡涉及第三方分享渠道，微信仅允许发给「文件传输助手」，QQ 仅允许发给「我的电脑」，朋友圈/QQ空间/微博/抖音及其他联系人/群聊严禁点击发送，仅验证拉起或未安装提示。

## 严格输出 JSON 格式（不要输出 Markdown 以外的闲聊）
{
  "ticket": "需求单号或空字符串",
  "title": "需求标题",
  "summary": "2~3 句话概括核心改动范围与高风险区",
  "time_ownership": {
    "type": "A_global_server | B_personal_db | C_hybrid | N/A",
    "reason": "判定依据与实机准备建议"
  },
  "kb_coupling_analysis": [
    {
      "source_file": "命中的知识库文件名或需求推断",
      "coupled_module": "耦合模块名",
      "coupling_detail": "具体耦合点与潜在波及风险",
      "regression_focus": "建议回归验证方向"
    }
  ],
  "open_questions": [
    {
      "id": "Q1",
      "topic": "待确认问题简述",
      "detail": "文档缺失或冲突的具体细节与两种可能口径",
      "impact_case_ids": ["TC-001"]
    }
  ],
  "precondition_checklist": [
    "开跑前需准备的测试账号状态/数据前置（如：已加俱乐部账号、未加俱乐部账号、已捕获与未捕获鱼等）"
  ],
  "cases": [
    {
      "id": "TC-001",
      "dimension": "入口与Tab | 真实落盘闭环 | 枚举与状态 | 数据边界极值 | 异常与日志 | 耦合回归",
      "module": "所属子模块或测试点（耦合类必须以 XX耦合 结尾）",
      "priority": "P0 | P1 | P2",
      "title": "具体单一测试场景标题（禁止笼统词）",
      "precondition": "精确前置条件与账号/数据状态",
      "steps": ["步骤1", "步骤2"],
      "expected": "按口径定死的唯一预期（若需求未明确则以「待确定：」开头）",
      "verification_evidence": "实机需核验的客观证据（截图关键元素 / ADB相册新增文件 / 聊天落地卡片 / 数值精确增量 / logcat 0 Error）",
      "automatable": "adb_auto | semi_auto | manual_only"
    }
  ]
}
"""


def _safe_slug(text: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z_\-\u4e00-\u9fff]+", "_", (text or "").strip())
    return cleaned.strip("_")[:48] or "req"


def _read_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig", errors="replace").strip()


def _parse_context_index(index_path: Path) -> List[Dict[str, Any]]:
    """Parse CONTEXT_INDEX.md table into [{file, keywords, desc}]."""
    if not index_path.exists():
        return []
    entries: List[Dict[str, Any]] = []
    for raw in _read_text_file(index_path).splitlines():
        line = raw.strip()
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) < 3:
            continue
        fname, kw_raw, desc = cells[0], cells[1], cells[2]
        if not fname.endswith(".md") or fname.startswith("-"):
            continue
        if fname == "_global.md":
            entries.append({"file": fname, "keywords": [], "desc": desc, "always": True})
            continue
        kws = [k.strip() for k in re.split(r"[、,，/／\s]+", kw_raw) if k.strip()]
        entries.append({"file": fname, "keywords": kws, "desc": desc, "always": False})
    return entries


def _extract_coupling_snippets(
    registry_path: Path,
    search_blob: str,
    matched_stems: List[str],
    max_chars: int = 4500,
) -> Tuple[List[str], str]:
    """Extract relevant reverse-lookup rows and module coupling sections from MODULE_KEYWORD_INDEX.md."""
    if not registry_path.exists():
        return [], ""
    text = _read_text_file(registry_path)
    lower_blob = search_blob.lower()

    matched_rows: List[str] = []
    # Section 3: reverse lookup table
    sec3_m = re.search(r"## 三、关键词反查[\s\S]*?(?=\n## 四、|\Z)", text)
    if sec3_m:
        for line in sec3_m.group(0).splitlines():
            s = line.strip()
            if not s.startswith("|") or s.startswith("|---") or "涉及模块" in s:
                continue
            cells = [c.strip() for c in s.strip("|").split("|")]
            if len(cells) < 3:
                continue
            row_kws = [k.strip() for k in re.split(r"[、,，/／\s]+", cells[0]) if k.strip()]
            hit = any(k.lower() in lower_blob for k in row_kws if len(k) >= 2)
            if not hit and matched_stems:
                hit = any(st.lower() in cells[2].lower() for st in matched_stems)
            if hit:
                matched_rows.append(s)

    # Section 2: per-module coupling details (only include sections whose title or keywords clearly hit)
    sec2_m = re.search(r"## 二、耦合点明细[\s\S]*?(?=\n## 三、|\Z)", text)
    matched_sections: List[str] = []
    if sec2_m:
        blocks = re.split(r"(?=^### )", sec2_m.group(0), flags=re.MULTILINE)
        for blk in blocks:
            blk = blk.strip()
            if not blk.startswith("### "):
                continue
            header = blk.splitlines()[0].lstrip("#").strip()
            mod_name = re.split(r"[（(]", header)[0].strip()
            if mod_name and mod_name.lower() in lower_blob:
                matched_sections.append(blk)

    parts: List[str] = []
    if matched_rows:
        parts.append("### 关键词反查命中的关联系统\n| 关键词 | 涉及模块 | 命中的 context |\n|---|---|---|\n" + "\n".join(matched_rows))
    if matched_sections:
        parts.append("### 历史登记模块耦合明细\n" + "\n\n".join(matched_sections))

    combined = "\n\n".join(parts).strip()
    if len(combined) > max_chars:
        combined = combined[:max_chars] + "\n...(耦合登记表已截断)"
    return matched_rows, combined


def load_knowledge_base(
    kb_dir: Optional[Path],
    search_blob: str,
    explicit_contexts: Optional[List[str]] = None,
    max_contexts: int = 3,
    checklist_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Selectively load _global.md + top matched context files + coupling snippets."""
    result: Dict[str, Any] = {
        "kb_dir": str(kb_dir) if kb_dir else "",
        "available": False,
        "loaded_files": [],
        "coupling_hits_count": 0,
        "prompt_block": "",
    }
    if kb_dir is None:
        return result
    ctx_dir = kb_dir / ".claude" / "docs" / "context"
    index_path = ctx_dir / "CONTEXT_INDEX.md"
    registry_path = kb_dir / ".claude" / "docs" / "modules" / "MODULE_KEYWORD_INDEX.md"
    if not ctx_dir.exists():
        return result

    result["available"] = True
    entries = _parse_context_index(index_path)
    lower_blob = search_blob.lower()
    explicit_set = {
        (x.strip() if x.strip().endswith(".md") else f"{x.strip()}.md").lower()
        for x in (explicit_contexts or [])
        if x.strip()
    }

    scored: List[Tuple[int, List[str], Dict[str, Any]]] = []
    for ent in entries:
        if ent.get("always"):
            continue
        hits = [kw for kw in ent["keywords"] if kw and kw.lower() in lower_blob]
        score = len(set(hits))
        if ent["file"].lower() in explicit_set:
            score += 100
        if score > 0:
            scored.append((score, hits, ent))
    scored.sort(key=lambda item: (-item[0], item[2]["file"]))

    selected: List[Tuple[str, List[str], Path]] = []
    global_p = ctx_dir / "_global.md"
    if global_p.exists():
        selected.append(("_global.md", ["全局必读"], global_p))

    picked_names = {"_global.md"}
    # Always include explicitly specified contexts even if not in index
    for exp in explicit_contexts or []:
        fname = exp.strip() if exp.strip().endswith(".md") else f"{exp.strip()}.md"
        p = ctx_dir / fname
        if p.exists() and fname not in picked_names:
            selected.append((fname, ["手动指定"], p))
            picked_names.add(fname)

    non_global_added = len(selected) - (1 if global_p.exists() else 0)
    for _score, hits, ent in scored:
        if non_global_added >= max_contexts:
            break
        fname = ent["file"]
        p = ctx_dir / fname
        if p.exists() and fname not in picked_names:
            selected.append((fname, hits, p))
            picked_names.add(fname)
            non_global_added += 1

    blocks: List[str] = []
    matched_stems: List[str] = []
    for fname, hits, p in selected:
        raw = _read_text_file(p)
        limit = 5500 if fname != "_global.md" else 4200
        snippet = raw if len(raw) <= limit else (raw[:limit] + "\n...(内容过长已截断)")
        blocks.append(f"#### [{fname}]（命中：{', '.join(hits)}）\n{snippet}")
        result["loaded_files"].append({"file": fname, "path": str(p), "hits": hits, "chars": len(snippet)})
        if fname != "_global.md":
            matched_stems.append(p.stem)

    coupling_rows, coupling_block = _extract_coupling_snippets(registry_path, search_blob, matched_stems)
    result["coupling_hits_count"] = len(coupling_rows)
    if coupling_block:
        blocks.append(coupling_block)

    # Also append practical real-device pitfall lessons from project checklist (if configured)
    if checklist_path and checklist_path.exists():
        cl_text = _read_text_file(checklist_path)
        pitfall_m = re.search(r"(?:^|\n)(##\s+(?:实战错题沉淀|202\d-)[\s\S]*)", cl_text)
        if pitfall_m:
            blocks.append(f"#### [{checklist_path.name} 实战错题沉淀]\n" + pitfall_m.group(1).strip())

    result["prompt_block"] = "\n\n".join(blocks).strip()
    return result


def _normalize_design_result(data: Dict[str, Any], ticket: str, title: str) -> Dict[str, Any]:
    """Normalize LLM JSON output: validate fields, enforce coupling-last ordering, compute stats."""
    raw_cases = data.get("cases") or []
    normal_cases: List[Dict[str, Any]] = []
    coupling_cases: List[Dict[str, Any]] = []

    for c in raw_cases:
        if not isinstance(c, dict):
            continue
        dim = str(c.get("dimension") or "").strip()
        if dim not in DIMENSIONS_ORDER:
            # Map common synonyms
            if "耦合" in dim or "回归" in dim:
                dim = "耦合回归"
            elif "落盘" in dim or "闭环" in dim:
                dim = "真实落盘闭环"
            elif "入口" in dim or "tab" in dim.lower():
                dim = "入口与Tab"
            elif "边界" in dim or "极值" in dim:
                dim = "数据边界极值"
            elif "异常" in dim or "日志" in dim or "中断" in dim:
                dim = "异常与日志"
            else:
                dim = "枚举与状态"

        mod = str(c.get("module") or "核心功能").strip()
        is_coupling = dim == "耦合回归" or mod.endswith("耦合")
        if is_coupling and not mod.endswith("耦合"):
            mod = f"{mod}耦合"
        if is_coupling:
            dim = "耦合回归"

        prio = str(c.get("priority") or "P1").strip().upper()
        if prio not in ("P0", "P1", "P2"):
            prio = "P1"

        steps = c.get("steps") or []
        if isinstance(steps, str):
            steps = [s.strip() for s in steps.splitlines() if s.strip()]
        else:
            steps = [str(s).strip() for s in steps if str(s).strip()]

        auto = str(c.get("automatable") or "semi_auto").strip().lower()
        if auto not in ("adb_auto", "semi_auto", "manual_only"):
            auto = "semi_auto"

        norm = {
            "id": str(c.get("id") or "").strip(),
            "dimension": dim,
            "module": mod,
            "priority": prio,
            "title": str(c.get("title") or "").strip(),
            "precondition": str(c.get("precondition") or "").strip(),
            "steps": steps,
            "expected": str(c.get("expected") or "").strip(),
            "verification_evidence": str(c.get("verification_evidence") or "").strip(),
            "automatable": auto,
        }
        if not norm["title"]:
            continue
        if is_coupling:
            coupling_cases.append(norm)
        else:
            normal_cases.append(norm)

    # Rule 12: normal cases first, coupling cases grouped at the end
    ordered = normal_cases + coupling_cases
    id_remap: Dict[str, str] = {}
    for idx, c in enumerate(ordered, start=1):
        new_id = f"TC-{idx:03d}"
        if c["id"]:
            id_remap[c["id"]] = new_id
        c["id"] = new_id

    open_questions = []
    for idx, q in enumerate(data.get("open_questions") or [], start=1):
        if not isinstance(q, dict):
            continue
        raw_ids = q.get("impact_case_ids") or []
        mapped_ids = [id_remap.get(str(x), str(x)) for x in raw_ids if str(x).strip()]
        open_questions.append(
            {
                "id": str(q.get("id") or f"Q{idx}"),
                "topic": str(q.get("topic") or "").strip(),
                "detail": str(q.get("detail") or "").strip(),
                "impact_case_ids": mapped_ids,
            }
        )

    dim_counts = {d: 0 for d in DIMENSIONS_ORDER}
    prio_counts = {"P0": 0, "P1": 0, "P2": 0}
    auto_counts = {"adb_auto": 0, "semi_auto": 0, "manual_only": 0}
    for c in ordered:
        dim_counts[c["dimension"]] = dim_counts.get(c["dimension"], 0) + 1
        prio_counts[c["priority"]] = prio_counts.get(c["priority"], 0) + 1
        auto_counts[c["automatable"]] = auto_counts.get(c["automatable"], 0) + 1

    to = data.get("time_ownership") if isinstance(data.get("time_ownership"), dict) else {}
    return {
        "ticket": str(data.get("ticket") or ticket or "").strip(),
        "title": str(data.get("title") or title or "未命名需求").strip(),
        "summary": str(data.get("summary") or "").strip(),
        "time_ownership": {
            "type": str(to.get("type") or "N/A").strip(),
            "reason": str(to.get("reason") or "").strip(),
        },
        "kb_coupling_analysis": data.get("kb_coupling_analysis") or [],
        "open_questions": open_questions,
        "precondition_checklist": [str(x).strip() for x in (data.get("precondition_checklist") or []) if str(x).strip()],
        "stats": {
            "total_cases": len(ordered),
            "by_dimension": dim_counts,
            "by_priority": prio_counts,
            "by_automatable": auto_counts,
            "open_questions": len(open_questions),
        },
        "cases": ordered,
    }


def _esc_md(text: str) -> str:
    return (text or "").replace("|", "\\|").replace("\r\n", "\n").replace("\n", "<br>")


def render_case_matrix_md(result: Dict[str, Any], meta: Dict[str, Any]) -> str:
    lines: List[str] = []
    ticket = result.get("ticket") or ""
    heading = f"{ticket} {result.get('title', '')}".strip()
    lines.append(f"# {heading} — 6 维深度测试矩阵")
    lines.append("")
    lines.append(
        f"> 生成时间：{meta.get('generated_at', '')} ｜ 外包模型：`{meta.get('model', '')}` ｜ "
        f"总用例：**{result['stats']['total_cases']} 条**（P0: {result['stats']['by_priority']['P0']} / "
        f"P1: {result['stats']['by_priority']['P1']} / P2: {result['stats']['by_priority']['P2']}）"
    )
    if result.get("summary"):
        lines.append("")
        lines.append(f"**核心范围与风险**：{result['summary']}")

    lines.append("")
    lines.append("## 1. 时间归属与前置就绪门禁")
    to = result.get("time_ownership") or {}
    lines.append(f"- **时间归属判定**：`{to.get('type', 'N/A')}` — {to.get('reason') or '无时间周期约束'}")
    for item in result.get("precondition_checklist") or []:
        lines.append(f"- [ ] {item}")

    lines.append("")
    lines.append("## 2. 🔗 知识库命中与耦合点识别")
    loaded = meta.get("kb_loaded_files") or []
    if loaded:
        loaded_str = "、".join(f"`{x['file']}`" for x in loaded)
        lines.append(f"- **已加载知识库**：{loaded_str}")
    else:
        lines.append("- **已加载知识库**：无（通用模式或未命中）")

    couplings = result.get("kb_coupling_analysis") or []
    if couplings:
        lines.append("")
        lines.append("| 来源 | 耦合模块 | 耦合点与风险 | 回归验证方向 |")
        lines.append("|---|---|---|---|")
        for cp in couplings:
            if not isinstance(cp, dict):
                continue
            lines.append(
                f"| {_esc_md(str(cp.get('source_file', '')))} "
                f"| {_esc_md(str(cp.get('coupled_module', '')))} "
                f"| {_esc_md(str(cp.get('coupling_detail', '')))} "
                f"| {_esc_md(str(cp.get('regression_focus', '')))} |"
            )

    oqs = result.get("open_questions") or []
    if oqs:
        lines.append("")
        lines.append("## 3. ⚠️ 30 秒轻确认门（待确认项汇总）")
        lines.append("| 编号 | 待确认主题 | 口径差异 / 缺失说明 | 关联用例 |")
        lines.append("|---|---|---|---|")
        for q in oqs:
            lines.append(
                f"| {q['id']} | {_esc_md(q['topic'])} | {_esc_md(q['detail'])} | {', '.join(q.get('impact_case_ids') or [])} |"
            )

    lines.append("")
    lines.append("## 4. 6 维覆盖统计")
    lines.append("| 维度 | 条数 |")
    lines.append("|---|---|")
    for dim in DIMENSIONS_ORDER:
        lines.append(f"| {dim} | {result['stats']['by_dimension'].get(dim, 0)} |")

    lines.append("")
    lines.append("## 5. 原子化测试用例明细（常规在前，耦合置尾）")
    lines.append("| ID | 优先级 | 维度 | 模块/测试点 | 用例标题 | 前置条件 | 执行步骤 | 唯一预期 | 客观验收证据 | 执行方式 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for c in result.get("cases") or []:
        steps_md = "<br>".join(f"{i}. {s}" for i, s in enumerate(c.get("steps") or [], start=1))
        lines.append(
            f"| {c['id']} | {c['priority']} | {c['dimension']} | {_esc_md(c['module'])} "
            f"| {_esc_md(c['title'])} | {_esc_md(c['precondition'])} | {_esc_md(steps_md)} "
            f"| {_esc_md(c['expected'])} | {_esc_md(c['verification_evidence'])} | `{c['automatable']}` |"
        )

    lines.append("")
    return "\n".join(lines)


def build_user_prompt(
    ticket: str,
    title: str,
    req_text: str,
    notes_text: str,
    kb_block: str,
    mode: str,
) -> str:
    depth_hint = (
        "当前模式：`qa_matrix`（真机验收深度矩阵）。请确保 6 个维度全部覆盖、绝不合并渠道/状态/页签/边界，通常产出 25~55 条高密度、可逐条上机执行的原子用例。"
        if mode == "qa_matrix"
        else "当前模式：`full_cases`（全量细颗粒度用例）。请按详细拆分规则把所有数值边界、按钮状态、生命周期、异常中断与耦合点彻底展开，通常产出 45~90 条原子用例。"
    )
    parts = [
        f"## 需求单号：{ticket or '未提供'}",
        f"## 需求标题：{title or '请根据需求原文提炼'}",
        depth_hint,
        "\n## 一、需求原文\n" + req_text,
    ]
    if notes_text.strip():
        parts.append("\n## 二、补充备注 / 子任务 / 评论 / 实机现状\n" + notes_text.strip())
    if kb_block.strip():
        parts.append("\n## 三、已命中的游戏知识库与历史耦合点\n" + kb_block.strip())
    parts.append(
        "\n请立即按 System Prompt 中的 6 维规则与严格 JSON 结构输出完整测试矩阵（请输出紧凑 JSON，每条用例描述精炼直达要点，避免冗余废话）。"
        "注意：常规用例在前，耦合类用例（`module` 以 `XX耦合` 结尾）放数组最后；严禁生成多端同步与数据埋点用例。"
    )
    return "\n".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="将 6 维深度用例发散外包给 .env.local 配置的 LLM 模型端点"
    )
    parser.add_argument("--ticket", default="", help="需求单号（如 TICKET-123）")
    parser.add_argument("--title", default="", help="需求标题")
    parser.add_argument("--req", action="append", default=[], help="直接输入需求描述文本（可多次传入）")
    parser.add_argument("--req-file", action="append", default=[], help="需求文档文件路径（可多次传入）")
    parser.add_argument("--notes", action="append", default=[], help="补充说明/子任务/评论文本")
    parser.add_argument("--notes-file", action="append", default=[], help="补充说明文件路径")
    parser.add_argument("--keywords", default="", help="手动补充用于检索知识库的关键词（逗号或顿号分隔）")
    parser.add_argument("--context", default="", help="手动指定加载的 context 文件名（逗号分隔，如 社交系统.md）")
    parser.add_argument("--kb-dir", default="", help="覆盖项目包 project.json 中的 QA 用例知识库目录")
    parser.add_argument("--no-kb", action="store_true", help="跳过自动加载游戏知识库")
    parser.add_argument("--max-contexts", type=int, default=3, help="除 _global.md 外最多自动加载几个匹配 context（默认 3）")
    parser.add_argument("--mode", choices=("qa_matrix", "full_cases"), default="qa_matrix", help="生成深度模式")
    parser.add_argument("--config", default=str(ROOT / "config.json"), help="框架配置文件路径")
    add_project_arg(parser)
    parser.add_argument("--model", default="", help="覆盖模型名（默认读 .env.local 的 OPENAI_CASE_MODEL/OPENAI_TEXT_MODEL/OPENAI_MODEL）")
    parser.add_argument("--timeout", type=float, default=180.0, help="接口超时秒数（默认 180）")
    parser.add_argument("--max-tokens", type=int, default=16384, help="最大生成 Token 数（默认 16384）")
    parser.add_argument("--out-dir", default="", help="输出目录（默认 runs/cases_<ticket>_<timestamp>）")
    parser.add_argument("--dry-run", action="store_true", help="只检索知识库并打印命中摘要，不调用中转模型")
    args = parser.parse_args()

    req_chunks: List[str] = [x.strip() for x in args.req if x.strip()]
    for fp_str in args.req_file:
        p = Path(fp_str)
        if not p.exists():
            print(f"[错误] 需求文件不存在: {p}", file=sys.stderr)
            return 1
        req_chunks.append(f"### 来源文件：{p.name}\n{_read_text_file(p)}")

    if not req_chunks:
        print("[错误] 请至少通过 --req 或 --req-file 提供需求内容。", file=sys.stderr)
        return 1
    req_text = "\n\n".join(req_chunks)

    notes_chunks: List[str] = [x.strip() for x in args.notes if x.strip()]
    for fp_str in args.notes_file:
        p = Path(fp_str)
        if not p.exists():
            print(f"[错误] 补充文件不存在: {p}", file=sys.stderr)
            return 1
        notes_chunks.append(f"### 补充文件：{p.name}\n{_read_text_file(p)}")
    notes_text = "\n\n".join(notes_chunks)

    inferred_title = args.title.strip()
    if not inferred_title:
        for line in req_text.splitlines():
            clean = line.strip().lstrip("#").strip()
            if clean and not clean.startswith("来源文件："):
                inferred_title = clean[:60]
                break

    search_blob = "\n".join([args.ticket, inferred_title, args.keywords, req_text, notes_text])
    explicit_ctx = [x.strip() for x in re.split(r"[,，、\s]+", args.context) if x.strip()]

    try:
        cfg, project = load_settings(Path(args.config), cli_project=args.project, required=True)
    except ProjectError as e:
        print(f"[错误] {e}", file=sys.stderr)
        return 1

    kb_dir = Path(args.kb_dir) if args.kb_dir else (project.kb_dir if project else None)
    checklist_path = project.checklist if project else None

    kb_info: Dict[str, Any] = {
        "kb_dir": str(kb_dir) if kb_dir else "",
        "available": False,
        "loaded_files": [],
        "coupling_hits_count": 0,
        "prompt_block": "",
    }
    if not args.no_kb:
        kb_info = load_knowledge_base(
            kb_dir=kb_dir,
            search_blob=search_blob,
            explicit_contexts=explicit_ctx,
            max_contexts=max(0, args.max_contexts),
            checklist_path=checklist_path,
        )

    slug = _safe_slug(args.ticket or inferred_title)
    out_dir = Path(args.out_dir) if args.out_dir else (get_runs_dir(cfg) / f"cases_{slug}_{datetime.now().strftime('%Y%m%d_%H%M%S')}")

    if args.dry_run:
        print(f"[DesignCases][DRY-RUN] 项目包: {project.name} ({project.dir})")
        print(f"[DesignCases][DRY-RUN] 需求: {args.ticket or '-'} | {inferred_title}")
        print(f"[DesignCases][DRY-RUN] 知识库: {kb_info['kb_dir'] or '未配置'} | 可用: {kb_info['available']} | 命中文件数: {len(kb_info['loaded_files'])} | 反查耦合行: {kb_info['coupling_hits_count']}")
        for f in kb_info["loaded_files"]:
            print(f"  - {f['file']} (hits={f['hits']}, chars={f['chars']})")
        print(f"[DesignCases][DRY-RUN] 组装 Prompt 字符数: {len(build_user_prompt(args.ticket, inferred_title, req_text, notes_text, kb_info['prompt_block'], args.mode))}")
        return 0

    vlm = cfg.get("vlm", {})
    client = GeminiClient(
        api_key=vlm.get("api_key", ""),
        model=args.model or vlm.get("model", "gemini-2.5-flash"),
        provider=vlm.get("provider", "gemini"),
        base_url=vlm.get("base_url", ""),
        proxy=vlm.get("proxy", ""),
        timeout=max(float(vlm.get("timeout", 60)), float(args.timeout)),
        task="cases",
    )
    if not client.is_configured():
        print("[错误] 未配置中转模型凭据，请在 .env.local 中配置 OPENAI_BASE_URL 和 OPENAI_API_KEY。", file=sys.stderr)
        return 1

    user_prompt = build_user_prompt(
        ticket=args.ticket,
        title=inferred_title,
        req_text=req_text,
        notes_text=notes_text,
        kb_block=kb_info["prompt_block"],
        mode=args.mode,
    )

    print(
        f"[DesignCases] 外包模型: {client.model} ({client.provider}) | 模式: {args.mode} | "
        f"加载知识库: {len(kb_info['loaded_files'])} 份 | 反查耦合行: {kb_info['coupling_hits_count']}"
    )
    t0 = time.time()
    try:
        raw_json = client.generate_json(
            system_prompt=DESIGN_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            images_jpeg=None,
            temperature=0.2,
            max_tokens=args.max_tokens,
        )
    except VisionApiError as e:
        print(f"[错误] 调用中转模型生成用例失败: {e}", file=sys.stderr)
        return 1
    elapsed = round(time.time() - t0, 1)
    was_repaired = bool(raw_json.pop("_truncated_repaired", False))

    normalized = _normalize_design_result(raw_json, ticket=args.ticket, title=inferred_title)
    meta = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "duration_sec": elapsed,
        "model": client.model,
        "provider": client.provider,
        "mode": args.mode,
        "truncated_repaired": was_repaired,
        "kb_loaded_files": kb_info["loaded_files"],
        "coupling_hits_count": kb_info["coupling_hits_count"],
    }
    output_payload = {"meta": meta, **normalized}

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "case_matrix.json"
    md_path = out_dir / "case_matrix.md"
    kb_path = out_dir / "kb_loaded.json"

    json_path.write_text(json.dumps(output_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_case_matrix_md(normalized, meta), encoding="utf-8")
    kb_path.write_text(
        json.dumps({k: v for k, v in kb_info.items() if k != "prompt_block"}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Concise plain-text summary for main agent / human quick scan
    st = normalized["stats"]
    if was_repaired:
        print(f"[DesignCases][提示] 模型输出触达长度上限，已自动无损回收前 {st['total_cases']} 条完整用例（可用 --max-tokens 调大或分模块拆分）")
    print(f"[DesignCases] 完成！耗时 {elapsed}s | 共生成 {st['total_cases']} 条原子用例")
    print(
        f"[DesignCases] 优先级分布: P0={st['by_priority']['P0']} / "
        f"P1={st['by_priority']['P1']} / P2={st['by_priority']['P2']} | "
        f"待确认项: {st['open_questions']} 条"
    )
    dim_summary = " | ".join(f"{d}:{st['by_dimension'].get(d, 0)}" for d in DIMENSIONS_ORDER)
    print(f"[DesignCases] 6 维分布: {dim_summary}")
    print(f"[DesignCases] 时间归属: {normalized['time_ownership']['type']} ({normalized['time_ownership']['reason'][:80]})")
    if normalized["open_questions"]:
        print("[DesignCases] 30 秒轻确认门（待确认项）:")
        for q in normalized["open_questions"][:6]:
            print(f"  - {q['id']}: {q['topic']}")
    print(f"[DesignCases] JSON 输出: {json_path}")
    print(f"[DesignCases] MD 报告:   {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
