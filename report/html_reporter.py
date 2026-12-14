"""Generates a self-contained interactive HTML Final-Review Dashboard.

Designed for Human-on-the-Loop QA: the machine executes autonomously and
the human reviewer only opens this page at the end to triage flagged items.
"""

from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image


SEVERITY_ORDER = {"P0": 0, "P1": 1, "P2": 2}


def _esc(text: Any) -> str:
    return html.escape(str(text or ""), quote=True)


def _resolve_img_src(img_rel: str, base_dir: Path, embed_images: bool, cache: Dict[str, str]) -> str:
    if not img_rel:
        return ""
    if not embed_images:
        return _esc(img_rel)
    if img_rel in cache:
        return cache[img_rel]
    img_path = base_dir / img_rel
    if not img_path.exists():
        return _esc(img_rel)
    img = Image.open(img_path).convert("RGB")
    longest = max(img.size)
    if longest > 1280:
        scale = 1280.0 / longest
        img = img.resize((int(round(img.width * scale)), int(round(img.height * scale))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=82, optimize=True)
    data_uri = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    cache[img_rel] = data_uri
    return data_uri


def _build_memory_svg(samples: List[Dict[str, Any]]) -> str:
    if len(samples) < 2:
        return ""
    vals = [float(s["pss_mb"]) for s in samples]
    vmin = max(0.0, min(vals) * 0.9)
    vmax = max(vals) * 1.08
    if vmax <= vmin:
        vmax = vmin + 10.0

    w, h = 680, 140
    pad_l, pad_r, pad_t, pad_b = 52, 18, 16, 26
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    points = []
    for idx, val in enumerate(vals):
        x = pad_l + (idx / max(1, len(vals) - 1)) * plot_w
        y = pad_t + plot_h - ((val - vmin) / (vmax - vmin)) * plot_h
        points.append(f"{x:.1f},{y:.1f}")

    poly = " ".join(points)
    area = f"{pad_l:.1f},{pad_t + plot_h:.1f} " + poly + f" {pad_l + plot_w:.1f},{pad_t + plot_h:.1f}"
    return f"""
    <div class="panel">
      <div class="panel-title">内存趋势（TOTAL PSS MB）<span class="muted">峰值 {max(vals):.1f} MB · 均值 {sum(vals)/len(vals):.1f} MB · 采样 {len(vals)} 次</span></div>
      <svg viewBox="0 0 {w} {h}" class="mem-svg" role="img" aria-label="Memory Trend">
        <defs>
          <linearGradient id="memGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.35"/>
            <stop offset="100%" stop-color="#38bdf8" stop-opacity="0.02"/>
          </linearGradient>
        </defs>
        <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#334155" />
        <line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" y2="{pad_t + plot_h}" stroke="#334155" />
        <text x="6" y="{pad_t + 10}" fill="#94a3b8" font-size="11">{vmax:.0f}MB</text>
        <text x="6" y="{pad_t + plot_h}" fill="#94a3b8" font-size="11">{vmin:.0f}MB</text>
        <polygon points="{area}" fill="url(#memGrad)" />
        <polyline points="{poly}" fill="none" stroke="#38bdf8" stroke-width="2.5" stroke-linejoin="round" />
      </svg>
    </div>
    """


def _build_perf_summary_panel(perf_samples: List[Dict[str, Any]], hook_logs: List[str]) -> str:
    parts: List[str] = []
    if perf_samples:
        fps_vals = [float(p["est_fps"]) for p in perf_samples if p.get("est_fps") is not None]
        jank_vals = [float(p["janky_pct"]) for p in perf_samples if p.get("janky_pct") is not None]
        temp_vals = [float(p["battery_temp_c"]) for p in perf_samples if p.get("battery_temp_c") is not None]
        if fps_vals or jank_vals or temp_vals:
            avg_fps = f"{sum(fps_vals)/len(fps_vals):.1f}" if fps_vals else "-"
            max_jank = f"{max(jank_vals):.1f}%" if jank_vals else "-"
            max_temp = f"{max(temp_vals):.1f}°C" if temp_vals else "-"
            jank_cls = "c-p1" if (jank_vals and max(jank_vals) >= 15.0) else "c-ok"
            parts.append(
                f"""
                <div class="panel">
                  <div class="panel-title">真机性能红线体检（ADB gfxinfo / battery）</div>
                  <div class="stats" style="margin-bottom:0;">
                    <div class="stat"><div class="stat-val c-ok">{avg_fps}</div><div class="stat-lbl">估算平均 FPS</div></div>
                    <div class="stat"><div class="stat-val {jank_cls}">{max_jank}</div><div class="stat-lbl">峰值卡顿帧率 (Jank)</div></div>
                    <div class="stat"><div class="stat-val">{max_temp}</div><div class="stat-lbl">峰值电池温度</div></div>
                  </div>
                </div>
                """
            )
    if hook_logs:
        li_html = "".join(f"<li>{_esc(x)}</li>" for x in hook_logs)
        parts.append(
            f"""
            <details class="panel">
              <summary style="cursor:pointer;font-weight:600;font-size:14px;">前置/阶段钩子执行记录（{len(hook_logs)} 条）</summary>
              <ul class="repro-list" style="margin-top:8px;">{li_html}</ul>
            </details>
            """
        )
    return "\n".join(parts)


def _build_protocol_panel(protocol_events: List[Dict[str, Any]]) -> str:
    if not protocol_events:
        return ""
    err_cnt = sum(1 for p in protocol_events if p.get("kind") == "error")
    err_tag = f' · <span class="c-p1">{err_cnt} 条接口报错</span>' if err_cnt else " · 0 报错"
    rows: List[str] = []
    for p in protocol_events[:200]:
        kind = str(p.get("kind") or "send")
        cmd = _esc(p.get("cmd") or "")
        code = _esc(p.get("code") or "-")
        badge = '<span class="pill sev-p1">ERR</span>' if kind == "error" else '<span class="pill pill-ok">SEND</span>'
        rows.append(f"<li>{badge} <code>{cmd}</code>" + (f" · code=<b>{code}</b>" if kind == "error" else "") + "</li>")
    extra = f'<li class="muted">... 仅展示前 200 条（共 {len(protocol_events)} 条，完整记录见 summary.json）</li>' if len(protocol_events) > 200 else ""
    return f"""
    <details class="panel" {'open' if err_cnt else ''}>
      <summary style="cursor:pointer;font-weight:600;font-size:14px;">非局内 HTTP 协议轨迹（共 {len(protocol_events)} 条{err_tag}）</summary>
      <ul class="repro-list" style="margin-top:8px;max-height:260px;overflow:auto;">{"".join(rows)}{extra}</ul>
    </details>
    """


def render_html_report(run_data: Dict[str, Any], output_html: Path, embed_images: bool = False) -> Path:
    run_id = run_data.get("run_id", "run")
    base_dir = output_html.parent
    img_cache: Dict[str, str] = {}
    meta = run_data.get("meta", {})
    steps: List[Dict[str, Any]] = run_data.get("steps", [])
    issues: List[Dict[str, Any]] = sorted(
        run_data.get("issues", []),
        key=lambda x: (SEVERITY_ORDER.get(x.get("severity", "P2"), 9), x.get("step", 0)),
    )
    mem_samples: List[Dict[str, Any]] = run_data.get("memory_samples", [])

    p0_cnt = sum(1 for i in issues if i.get("severity") == "P0")
    p1_cnt = sum(1 for i in issues if i.get("severity") == "P1")
    p2_cnt = sum(1 for i in issues if i.get("severity") == "P2")
    unique_screens = []
    for s in steps:
        sn = s.get("screen_name")
        if sn and sn not in unique_screens:
            unique_screens.append(sn)

    status_badge = (
        '<span class="badge badge-danger">发现异常 · 请终审</span>'
        if issues
        else '<span class="badge badge-ok">未发现异常 · 可直接放行</span>'
    )

    issue_cards_html: List[str] = []
    for idx, issue in enumerate(issues):
        sev = _esc(issue.get("severity", "P2"))
        sev_cls = f"sev-{sev.lower()}"
        src = _esc(issue.get("source", "auto"))
        cat = _esc(issue.get("category", "General"))
        title = _esc(issue.get("title", "疑似异常"))
        desc = _esc(issue.get("description", ""))
        step_no = issue.get("step", 0)
        screen = _esc(issue.get("screen_name", ""))
        img_rel = str(issue.get("image_rel") or "")
        img_src = _resolve_img_src(img_rel, base_dir, embed_images, img_cache)
        repro_lines = issue.get("repro_steps") or []
        log_lines = issue.get("log_snippet") or []

        repro_text = "\n".join(f"{n + 1}. {ln}" for n, ln in enumerate(repro_lines))
        bug_copy_payload = (
            f"【{issue.get('severity', 'P2')}】【{issue.get('category', 'General')}】{issue.get('title', '')}\n"
            f"- 设备：{meta.get('device_model', '')} ({meta.get('device_serial', '')})\n"
            f"- 包名：{meta.get('package', '')}\n"
            f"- 界面：{issue.get('screen_name', '')}（第 {step_no} 步）\n"
            f"- 现象：{issue.get('description', '')}\n"
            f"- 复现步骤：\n{repro_text or '（见附件截图）'}\n"
            + (f"- 关键日志：\n" + "\n".join(log_lines[:10]) if log_lines else "")
        )

        img_html = (
            f'<img class="issue-thumb" src="{img_src}" alt="{title}" onclick="openModal(this.src)" />'
            if img_src
            else '<div class="no-img">无截图</div>'
        )
        repro_html = (
            "<ol class='repro-list'>" + "".join(f"<li>{_esc(r)}</li>" for r in repro_lines) + "</ol>"
            if repro_lines
            else "<div class='muted'>单图巡检 / 初始现场</div>"
        )
        log_html = (
            f"<details class='log-box'><summary>查看关联日志切片（{len(log_lines)} 行）</summary><pre>{_esc(chr(10).join(log_lines))}</pre></details>"
            if log_lines
            else ""
        )

        stage_tag = f'<span class="pill pill-cat">{_esc(issue.get("stage"))}</span>' if issue.get("stage") else ""
        b_status = str(issue.get("baseline_status") or "").upper()
        fp_str = str(issue.get("fingerprint") or "")
        if b_status == "KNOWN":
            tk = str(issue.get("known_ticket") or "").strip()
            tk_txt = f" · {tk}" if tk else ""
            base_tag = f'<span class="pill pill-src">已知基线{_esc(tk_txt)}</span>'
        elif b_status == "NEW":
            base_tag = '<span class="pill sev-p0">🔥 本次新增</span>'
        else:
            base_tag = ""
        fp_tag = f'<span class="muted small">fp:{_esc(fp_str)}</span>' if fp_str else ""
        card_html = (
            f"""
            <div class="issue-card {sev_cls}" data-issue-id="issue-{idx}">
              <div class="issue-head">
                <div class="issue-tags">
                  <span class="pill {sev_cls}">{sev}</span>
                  {base_tag}
                  <span class="pill pill-src">{src}</span>
                  <span class="pill pill-cat">{cat}</span>
                  {stage_tag}
                  <span class="muted">Step #{step_no} · {screen}</span>
                  {fp_tag}
                </div>
                <div class="triage-actions">
                  <button class="btn btn-confirm" onclick="setTriage('issue-{idx}', 'confirmed')">✓ 确认提单</button>
                  <button class="btn btn-ignore" onclick="setTriage('issue-{idx}', 'ignored')">✕ 误报忽略</button>
                  <button class="btn btn-copy" data-copy="{_esc(bug_copy_payload)}" onclick="copyBug(this)">📋 复制提单文案</button>
                </div>
              </div>
              <div class="issue-body">
                <div class="issue-media">{img_html}</div>
                <div class="issue-info">
                  <h3>{title}</h3>
                  <p class="desc">{desc}</p>
                  <div class="sub-label">复现轨迹</div>
                  {repro_html}
                  {log_html}
                </div>
              </div>
            </div>
            """
        )
        issue_cards_html.append((b_status == "KNOWN", card_html))

    new_cards = [h for is_known, h in issue_cards_html if not is_known]
    known_cards = [h for is_known, h in issue_cards_html if is_known]
    if new_cards or known_cards:
        parts_iss: List[str] = []
        if new_cards:
            parts_iss.append("\n".join(new_cards))
        else:
            parts_iss.append('<div class="empty-ok">✅ 本次无新增异常！以下全部命中历史已知基线。</div>')
        if known_cards:
            parts_iss.append(
                f'<details class="panel" style="margin-top:12px;">'
                f'<summary style="cursor:pointer;font-weight:600;font-size:14px;">📎 历史已知/挂单基线异常（{len(known_cards)} 条，默认折叠）</summary>'
                f'<div style="margin-top:12px;">' + "\n".join(known_cards) + "</div></details>"
            )
        issues_section = "\n".join(parts_iss)
    else:
        issues_section = '<div class="empty-ok">本次无人巡检未捕获到崩溃、卡死、日志报错或视觉缺陷，可直接抽查下方全流程画面图谱后放行。</div>'

    step_cards_html: List[str] = []
    for s in steps:
        sn = s.get("step", 0)
        img_rel = str(s.get("annotated_rel") or s.get("raw_rel") or "")
        img_src = _resolve_img_src(img_rel, base_dir, embed_images, img_cache)
        screen = _esc(s.get("screen_name") or "未命名")
        action = _esc(s.get("action_summary") or "")
        obs = _esc(s.get("observation") or "")
        diff = s.get("diff_mad")
        mem = s.get("memory_mb")
        err_cnt = int(s.get("issue_count", 0))
        err_badge = f'<span class="pill sev-p1">{err_cnt} 异常</span>' if err_cnt > 0 else '<span class="pill pill-ok">正常</span>'
        meta_bits = []
        if s.get("stage"):
            meta_bits.append(str(s["stage"]))
        if s.get("case_ids"):
            meta_bits.append("用例: " + ", ".join(str(x) for x in s["case_ids"]))
        elif s.get("case_id"):
            meta_bits.append(f"用例: {s['case_id']}")
        elif s.get("step_role"):
            meta_bits.append(f"角色: {s['step_role']}")
        if diff is not None:
            meta_bits.append(f"帧差 {diff}")
        if mem is not None:
            meta_bits.append(f"PSS {mem}MB")
        if s.get("janky_pct") is not None:
            meta_bits.append(f"Jank {s['janky_pct']}%")
        protos = s.get("protocols") or []
        if protos:
            p_cmds: List[str] = []
            for p in protos:
                tag = f"{p.get('cmd', '')}[ERR:{p.get('code', '')}]" if p.get("kind") == "error" else str(p.get("cmd") or "")
                if tag and tag not in p_cmds:
                    p_cmds.append(tag)
            preview = ", ".join(p_cmds[:3]) + (f" 等{len(p_cmds)}个" if len(p_cmds) > 3 else "")
            meta_bits.append(f"协议: {preview}")
        meta_str = " · ".join(meta_bits)

        step_cards_html.append(
            f"""
            <div class="step-card {'step-has-err' if err_cnt > 0 else ''}">
              <div class="step-top">
                <strong>#{sn} {screen}</strong>
                {err_badge}
              </div>
              {'<img class="step-img" src="' + img_src + '" onclick="openModal(this.src)" loading="lazy" />' if img_src else '<div class="no-img">本步无截图</div>'}
              <div class="step-meta">
                <div class="step-act">{action}</div>
                <div class="muted">{obs}</div>
                <div class="muted small">{_esc(meta_str)}</div>
              </div>
            </div>
            """
        )

    mem_svg = _build_memory_svg(mem_samples)
    perf_samples: List[Dict[str, Any]] = run_data.get("perf_samples", [])
    perf_panel = _build_perf_summary_panel(perf_samples, meta.get("hook_logs") or [])
    proto_panel = _build_protocol_panel(run_data.get("protocol_events") or [])

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>QA 无人巡检终审台 · {_esc(run_id)}</title>
<style>
  :root {{
    --bg: #0b1120; --card: #111827; --card2: #1e293b; --border: #273549;
    --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8;
    --p0: #ef4444; --p1: #f59e0b; --p2: #60a5fa; --ok: #22c55e;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: "Segoe UI", "Microsoft YaHei", sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }}
  .wrap {{ max-width: 1360px; margin: 0 auto; padding: 24px 20px 64px; }}
  .header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-start; gap: 16px; border-bottom: 1px solid var(--border); padding-bottom: 18px; margin-bottom: 20px; }}
  .header h1 {{ margin: 0 0 6px; font-size: 22px; }}
  .muted {{ color: var(--muted); font-size: 13px; }}
  .small {{ font-size: 12px; margin-top: 4px; }}
  .badge {{ display: inline-block; padding: 6px 14px; border-radius: 999px; font-weight: 600; font-size: 13px; }}
  .badge-danger {{ background: rgba(239,68,68,.18); color: #fca5a5; border: 1px solid rgba(239,68,68,.45); }}
  .badge-ok {{ background: rgba(34,197,94,.16); color: #86efac; border: 1px solid rgba(34,197,94,.4); }}
  .stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin-bottom: 22px; }}
  .stat {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }}
  .stat-val {{ font-size: 24px; font-weight: 700; }}
  .stat-lbl {{ font-size: 12px; color: var(--muted); margin-top: 2px; }}
  .c-p0 {{ color: #f87171; }} .c-p1 {{ color: #fbbf24; }} .c-p2 {{ color: #60a5fa; }} .c-ok {{ color: #4ade80; }}
  .panel {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px; margin-bottom: 22px; }}
  .panel-title {{ font-size: 15px; font-weight: 600; margin-bottom: 10px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; }}
  .mem-svg {{ width: 100%; max-height: 150px; display: block; }}
  h2 {{ font-size: 18px; margin: 24px 0 12px; display: flex; align-items: center; gap: 10px; }}
  .issue-card {{ background: var(--card); border: 1px solid var(--border); border-left: 4px solid var(--p2); border-radius: 10px; padding: 16px; margin-bottom: 14px; transition: opacity .2s; }}
  .issue-card.sev-p0 {{ border-left-color: var(--p0); }}
  .issue-card.sev-p1 {{ border-left-color: var(--p1); }}
  .issue-card.state-confirmed {{ box-shadow: 0 0 0 1px rgba(239,68,68,.6); }}
  .issue-card.state-ignored {{ opacity: 0.42; }}
  .issue-head {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 12px; }}
  .issue-tags {{ display: flex; align-items: center; flex-wrap: wrap; gap: 6px; }}
  .pill {{ font-size: 11px; font-weight: 700; padding: 2px 8px; border-radius: 6px; background: var(--card2); }}
  .pill.sev-p0 {{ background: rgba(239,68,68,.22); color: #fca5a5; }}
  .pill.sev-p1 {{ background: rgba(245,158,11,.22); color: #fcd34d; }}
  .pill.sev-p2 {{ background: rgba(96,165,250,.22); color: #93c5fd; }}
  .pill-src {{ color: #cbd5e1; }} .pill-cat {{ color: #7dd3fc; }} .pill-ok {{ background: rgba(34,197,94,.16); color: #86efac; }}
  .triage-actions {{ display: flex; gap: 8px; flex-wrap: wrap; }}
  .btn {{ cursor: pointer; border: 1px solid var(--border); background: var(--card2); color: var(--text); padding: 5px 11px; border-radius: 7px; font-size: 12px; }}
  .btn:hover {{ border-color: var(--accent); }}
  .btn-confirm.active {{ background: rgba(239,68,68,.28); border-color: #f87171; color: #fecaca; }}
  .btn-ignore.active {{ background: rgba(148,163,184,.25); border-color: #94a3b8; }}
  .issue-body {{ display: grid; grid-template-columns: 320px 1fr; gap: 16px; }}
  @media (max-width: 820px) {{ .issue-body {{ grid-template-columns: 1fr; }} }}
  .issue-thumb {{ width: 100%; border-radius: 8px; border: 1px solid var(--border); cursor: zoom-in; display: block; }}
  .no-img {{ background: var(--card2); border-radius: 8px; height: 180px; display: flex; align-items: center; justify-content: center; color: var(--muted); }}
  .issue-info h3 {{ margin: 0 0 6px; font-size: 16px; }}
  .desc {{ margin: 0 0 12px; color: #cbd5e1; font-size: 14px; }}
  .sub-label {{ font-size: 12px; font-weight: 600; color: var(--accent); margin-bottom: 4px; }}
  .repro-list {{ margin: 0 0 10px; padding-left: 20px; font-size: 13px; color: #cbd5e1; }}
  .log-box {{ margin-top: 8px; background: #020617; border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; }}
  .log-box summary {{ cursor: pointer; font-size: 12px; color: #fbbf24; }}
  .log-box pre {{ margin: 8px 0 0; font-size: 11px; overflow-x: auto; white-space: pre-wrap; color: #fca5a5; }}
  .empty-ok {{ background: rgba(34,197,94,.08); border: 1px solid rgba(34,197,94,.3); color: #bbf7d0; padding: 18px; border-radius: 10px; }}
  .step-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(290px, 1fr)); gap: 14px; }}
  .step-card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; overflow: hidden; display: flex; flex-direction: column; }}
  .step-card.step-has-err {{ border-color: rgba(245,158,11,.6); }}
  .step-top {{ display: flex; justify-content: space-between; align-items: center; padding: 10px 12px; font-size: 13px; background: rgba(30,41,59,.5); }}
  .step-img {{ width: 100%; aspect-ratio: 16/9; object-fit: contain; background: #020617; cursor: zoom-in; }}
  .step-meta {{ padding: 10px 12px; font-size: 13px; }}
  .step-act {{ font-weight: 600; color: #7dd3fc; margin-bottom: 4px; }}
  .modal {{ display: none; position: fixed; inset: 0; background: rgba(0,0,0,.86); z-index: 999; align-items: center; justify-content: center; padding: 20px; }}
  .modal.open {{ display: flex; }}
  .modal img {{ max-width: 96vw; max-height: 94vh; border-radius: 8px; box-shadow: 0 12px 48px rgba(0,0,0,.7); }}
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <div>
      <h1>🤖 QA 无人巡检终审台</h1>
      <div class="muted">
        任务目标：{_esc(meta.get('goal', ''))} &nbsp;|&nbsp;
        设备：{_esc(meta.get('device_model', ''))} ({_esc(meta.get('device_serial', ''))}) &nbsp;|&nbsp;
        包名：{_esc(meta.get('package', '未指定'))} &nbsp;|&nbsp;
        模型：{_esc(meta.get('model', '仅硬哨兵'))}
      </div>
      <div class="muted">运行时间：{_esc(meta.get('started_at', ''))} · 总耗时 {_esc(meta.get('duration_sec', 0))} 秒</div>
    </div>
    <div>{status_badge}</div>
  </div>

  <div class="stats">
    <div class="stat"><div class="stat-val c-p0">{p0_cnt}</div><div class="stat-lbl">P0 崩溃 / 卡死 / 黑屏</div></div>
    <div class="stat"><div class="stat-val c-p1">{p1_cnt}</div><div class="stat-lbl">P1 报错日志 / 材质 / 明显缺陷</div></div>
    <div class="stat"><div class="stat-val c-p2">{p2_cnt}</div><div class="stat-lbl">P2 视觉 / UI 疑似项</div></div>
    <div class="stat"><div class="stat-val">{len(steps)}</div><div class="stat-lbl">总执行步数</div></div>
    <div class="stat"><div class="stat-val c-ok">{len(unique_screens)}</div><div class="stat-lbl">覆盖界面数</div></div>
  </div>

  {mem_svg}
  {perf_panel}
  {proto_panel}

  <h2>待终审异常队列 <span class="muted">（仅需人工复核以下标红项，点击确认或忽略会自动保存在本地浏览器）</span></h2>
  {issues_section}

  <h2>全流程轨迹图谱（Contact Sheet） <span class="muted">（红圈为 AI 实际点击位置，点击图片可放大）</span></h2>
  <div class="step-grid">
    {"".join(step_cards_html)}
  </div>
</div>

<div id="imgModal" class="modal" onclick="this.classList.remove('open')">
  <img id="modalImg" src="" alt="Preview" />
</div>

<script>
  const RUN_KEY = "qa_triage_" + {json.dumps(run_id)};
  function loadState() {{ try {{ return JSON.parse(localStorage.getItem(RUN_KEY) || "{{}}"); }} catch {{ return {{}}; }} }}
  function saveState(s) {{ localStorage.setItem(RUN_KEY, JSON.stringify(s)); }}
  function applyState() {{
    const s = loadState();
    document.querySelectorAll(".issue-card").forEach(card => {{
      const id = card.dataset.issueId;
      card.classList.remove("state-confirmed", "state-ignored");
      card.querySelectorAll(".btn-confirm,.btn-ignore").forEach(b => b.classList.remove("active"));
      if (s[id] === "confirmed") {{
        card.classList.add("state-confirmed");
        card.querySelector(".btn-confirm")?.classList.add("active");
      }} else if (s[id] === "ignored") {{
        card.classList.add("state-ignored");
        card.querySelector(".btn-ignore")?.classList.add("active");
      }}
    }});
  }}
  function setTriage(id, val) {{
    const s = loadState();
    s[id] = s[id] === val ? "" : val;
    saveState(s);
    applyState();
  }}
  function copyBug(btn) {{
    const text = btn.dataset.copy || "";
    navigator.clipboard.writeText(text).then(() => {{
      const old = btn.textContent;
      btn.textContent = "✓ 已复制";
      setTimeout(() => btn.textContent = old, 1400);
    }});
  }}
  function openModal(src) {{
    document.getElementById("modalImg").src = src;
    document.getElementById("imgModal").classList.add("open");
  }}
  applyState();
</script>
</body>
</html>
"""
    output_html.parent.mkdir(parents=True, exist_ok=True)
    output_html.write_text(html_doc, encoding="utf-8")
    return output_html
