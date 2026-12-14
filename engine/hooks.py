"""Universal precondition/stage hooks with HARD code-level safety guardrails.

Safety is enforced in Python code BEFORE any network or shell execution:
  1. HTTP hooks are blocked unless the target host is explicitly whitelisted in
     `config.json -> safety.allowed_http_hosts`.
  2. Any hook tagged `side_effect: "time_change"` (or touching a time endpoint)
     MUST specify a `server_id` that is explicitly listed in
     `config.json -> safety.allowed_time_change_server_ids` (dedicated time-change server ONLY).
  3. CMD hooks require `--allow-cmd` AND non-empty `safety.allowed_cmd_prefixes`.
  4. `safety.require_confirm` (default True) prints the exact target & payload and requires
     typing `y` before executing any `http` or `cmd` hook.
  5. Secrets (cookies, tokens, DB passwords) are NEVER stored in rule files; use ${ENV_VAR}.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional


class HookError(RuntimeError):
    """Raised when a stage hook fails or is blocked by a safety guardrail."""


class SafetyBlockedError(HookError):
    """Raised when a hook violates hard safety guardrails (before any side effect occurs)."""


_ENV_PAT = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_TIME_HINT_PAT = re.compile(r"settime|changetime|time_change|servertime|modifytime|时间", re.I)
_DB_HINT_PAT = re.compile(r"db_write|sql|mysql|mongo|redis|update|delete|改库|创号", re.I)


def _extract_target_uid(hook: Dict[str, Any]) -> str:
    for key in ("target_uid", "uid", "player_id", "playerId"):
        val = hook.get(key)
        if val is not None and str(val).strip() != "":
            return str(val).strip()
    body = hook.get("json")
    if isinstance(body, dict):
        for key in ("target_uid", "uid", "player_id", "playerId"):
            val = body.get(key)
            if val is not None and str(val).strip() != "":
                return str(val).strip()
    cmd = str(hook.get("command") or "")
    m = re.search(r"(?:--uid|--player-id|--target-uid)[=\s]+([A-Za-z0-9_-]+)", cmd)
    return m.group(1).strip() if m else ""


def _is_db_write_hook(hook: Dict[str, Any]) -> bool:
    if str(hook.get("side_effect") or "").strip().lower() in ("db_write", "account_time"):
        return True
    blob = " ".join([str(hook.get("name") or ""), str(hook.get("command") or "")])
    return bool(_DB_HINT_PAT.search(blob))


def resolve_env_placeholders(obj: Any) -> Any:
    """Recursively expand ${ENV_VAR} placeholders without mutating original config."""
    if isinstance(obj, str):
        def _repl(m: re.Match[str]) -> str:
            var = m.group(1)
            val = os.environ.get(var)
            if val is None:
                raise HookError(f"缺少环境变量 ${{{var}}}，请先在终端设置后再运行该 Hook。")
            return val
        return _ENV_PAT.sub(_repl, obj)
    if isinstance(obj, dict):
        return {k: resolve_env_placeholders(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [resolve_env_placeholders(v) for v in obj]
    return obj


def _extract_server_id(hook: Dict[str, Any]) -> str:
    """Extract target server ID from hook metadata, JSON body, or query params."""
    for key in ("server_id", "serverId", "target_server", "env_id"):
        val = hook.get(key)
        if val is not None and str(val).strip() != "":
            return str(val).strip()
    body = hook.get("json")
    if isinstance(body, dict):
        for key in ("server_id", "serverId", "srvId", "zoneId"):
            val = body.get(key)
            if val is not None and str(val).strip() != "":
                return str(val).strip()
    url = str(hook.get("url") or "")
    if "?" in url:
        qs = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        for key in ("server_id", "serverId", "srvId", "zoneId"):
            if qs.get(key):
                return str(qs[key][0]).strip()
    return ""


def _is_time_change_hook(hook: Dict[str, Any]) -> bool:
    if str(hook.get("side_effect") or "").strip().lower() == "time_change":
        return True
    blob = " ".join(
        [
            str(hook.get("name") or ""),
            str(hook.get("url") or ""),
            str(hook.get("command") or ""),
        ]
    )
    return bool(_TIME_HINT_PAT.search(blob))


def validate_hook_safety(
    hook: Dict[str, Any],
    safety_cfg: Optional[Dict[str, Any]],
    allow_cmd: bool = False,
) -> None:
    """Hard pre-flight guardrail check. Raises SafetyBlockedError before ANY side effect."""
    safety = safety_cfg or {}
    htype = str(hook.get("type") or "").strip().lower()
    name = str(hook.get("name") or htype)

    if htype == "pause":
        return

    if htype == "ui_recipe":
        recipe_ref = str(hook.get("recipe") or "").strip()
        if not recipe_ref:
            raise HookError(f"UI 配方 Hook '{name}' 缺少 recipe 路径。")
        return

    if htype == "http":
        url = str(hook.get("url") or "").strip()
        if not url:
            raise SafetyBlockedError(f"安全拦截：HTTP Hook '{name}' 缺少 url。")
        parsed = urllib.parse.urlsplit(url)
        host = (parsed.hostname or "").lower()
        allowed_hosts = [str(h).strip().lower() for h in (safety.get("allowed_http_hosts") or []) if str(h).strip()]
        if not allowed_hosts:
            raise SafetyBlockedError(
                f"安全拦截：config.json 未配置 safety.allowed_http_hosts，已禁止执行 HTTP Hook '{name}' ({host})。"
            )
        if host not in allowed_hosts:
            raise SafetyBlockedError(
                f"安全拦截：目标主机 '{host}' 不在白名单 allowed_http_hosts={allowed_hosts} 内，已硬拦截，未发送任何请求！"
            )

        if _is_time_change_hook(hook):
            allowed_srvs = [
                str(s).strip()
                for s in (safety.get("allowed_time_change_server_ids") or [])
                if str(s).strip()
            ]
            target_srv = _extract_server_id(hook)
            if not allowed_srvs:
                raise SafetyBlockedError(
                    f"安全拦截：改时间 Hook '{name}' 触发保护——config.json 未配置改时服白名单 safety.allowed_time_change_server_ids，禁止自动改时间！"
                )
            if not target_srv:
                raise SafetyBlockedError(
                    f"安全拦截：改时间 Hook '{name}' 未明确声明目标 server_id，拒绝盲目改时间！"
                )
            if target_srv not in allowed_srvs:
                raise SafetyBlockedError(
                    f"安全拦截：目标服 '{target_srv}' 不是允许改时的「改时服」(白名单仅允许 {allowed_srvs})，已硬拦截，未发送任何请求！"
                )
        return

    if htype == "cmd":
        if not allow_cmd:
            raise SafetyBlockedError(
                f"安全拦截：规则包含本地命令 Hook '{name}'。如确认仅操作测试环境，启动时必须显式加 --allow-cmd。"
            )
        command = str(hook.get("command") or "").strip()
        allowed_prefixes = [str(p).strip() for p in (safety.get("allowed_cmd_prefixes") or []) if str(p).strip()]
        if not allowed_prefixes:
            raise SafetyBlockedError(
                f"安全拦截：config.json/project.json 未配置 safety.allowed_cmd_prefixes 白名单，禁止执行命令 Hook '{name}'。"
            )
        if not any(command.startswith(pref) for pref in allowed_prefixes):
            raise SafetyBlockedError(
                f"安全拦截：命令 '{command}' 不匹配白名单前缀 allowed_cmd_prefixes={allowed_prefixes}，已硬拦截！"
            )
        if _is_db_write_hook(hook):
            allowed_uids = [str(u).strip() for u in (safety.get("allowed_test_uids") or []) if str(u).strip()]
            target_uid = _extract_target_uid(hook)
            if not allowed_uids:
                raise SafetyBlockedError(
                    f"安全拦截：改库/改账号数据 Hook '{name}' 触发保护——config.json/project.json 未配置测试账号白名单 safety.allowed_test_uids，禁止执行！"
                )
            if not target_uid:
                raise SafetyBlockedError(
                    f"安全拦截：改库 Hook '{name}' 未明确声明目标账号 target_uid / --uid，拒绝无目标改库！"
                )
            if target_uid not in allowed_uids:
                raise SafetyBlockedError(
                    f"安全拦截：目标账号 '{target_uid}' 不在专属测试号白名单 allowed_test_uids={allowed_uids} 内，已硬拦截，未执行任何改库操作！"
                )
        return

    raise HookError(f"未知 Hook 类型 '{htype}'（仅支持 pause / ui_recipe / http / cmd）。")


def run_hooks(
    hooks: List[Dict[str, Any]],
    stage_name: str,
    phase: str = "before",
    safety_cfg: Optional[Dict[str, Any]] = None,
    allow_cmd: bool = False,
    non_interactive: bool = False,
    project: Optional[Any] = None,
    driver: Optional[Any] = None,
    popup_healer: Optional[Any] = None,
) -> List[str]:
    """Execute a list of hooks under hard safety guardrails and return audit logs.

    When `project` (engine.project.Project) is given, CMD hooks may use `{framework}` / `{project}` /
    `{recipes}` / `{rules}` placeholders and run with cwd = project dir. Whitelist prefixes are
    validated against the *unexpanded* template so they stay machine-independent.
    """
    safety = safety_cfg or {}
    require_confirm = bool(safety.get("require_confirm", True))
    logs: List[str] = []

    for idx, raw_hook in enumerate(hooks or [], start=1):
        if raw_hook.get("enabled", True) is False:
            logs.append(f"[{phase}#{idx}] 跳过已禁用 Hook: {raw_hook.get('name', raw_hook.get('type'))}")
            continue

        htype = str(raw_hook.get("type", "")).strip().lower()
        name = str(raw_hook.get("name") or f"{phase}_hook_{idx}")

        if htype == "pause":
            msg = str(
                raw_hook.get("message")
                or f"阶段 [{stage_name}] 暂停，请完成外部前置操作（例如在改时服的 Manager 网页改时间）后按回车继续..."
            )
            print(f"\n[Checkpoint · {stage_name}] {msg}")
            if non_interactive:
                logs.append(f"[pause] {name}: 非交互模式跳过暂停")
            else:
                input("  >>> 操作完成后请按 Enter 继续（Ctrl+C 取消）: ")
                logs.append(f"[pause] {name}: 人工确认完成并继续")
            continue

        # Run hard safety validation BEFORE resolving secrets or making any external call
        validate_hook_safety(raw_hook, safety_cfg=safety, allow_cmd=allow_cmd)

        if htype == "ui_recipe":
            from engine.project import resolve_recipe_path
            from engine.recovery import RecoveryError, execute_ui_recipe

            recipe_ref = str(raw_hook.get("recipe") or "").strip()
            recipe_path = resolve_recipe_path(recipe_ref, project)
            if driver is None:
                raise HookError(f"UI 配方 Hook '{name}' 需要真机 driver 才能执行。")
            try:
                d_icons = list(project.dismiss_icons) if project is not None else []
                d_texts = list(project.dismiss_texts) if project is not None else []
                b_kws = list(project.blocking_keywords) if project is not None else []
                _, note = execute_ui_recipe(
                    driver,
                    recipe_path,
                    popup_healer=popup_healer,
                    dismiss_icons=d_icons,
                    dismiss_texts=d_texts,
                    blocking_keywords=b_kws,
                )
            except RecoveryError as exc:
                raise HookError(f"UI 配方 Hook '{name}' 执行失败: {exc}") from exc
            print(f"  [UI Recipe] {name}: {note}")
            logs.append(f"[ui_recipe] {name}: {note}")
            continue

        if htype == "http":
            url = str(raw_hook.get("url") or "").strip()
            method = str(raw_hook.get("method") or "POST").upper()
            target_srv = _extract_server_id(raw_hook) or "未指定"
            if require_confirm:
                if non_interactive:
                    raise SafetyBlockedError(
                        f"安全拦截：safety.require_confirm=true 时，非交互模式禁止自动执行副作用 HTTP Hook '{name}'。"
                    )
                print(f"\n[安全确认 · HTTP Hook] {name}")
                print(f"  目标请求: {method} {url}")
                print(f"  目标服ID: {target_srv} | 参数: {json.dumps(raw_hook.get('json') or raw_hook.get('body'), ensure_ascii=False)}")
                ans = input("  >>> 确认目标为允许的测试/改时服并继续？(输入 y 回车放行，其他取消): ").strip().lower()
                if ans != "y":
                    raise SafetyBlockedError(f"用户取消执行 HTTP Hook '{name}'。")

            hook = resolve_env_placeholders(raw_hook)
            headers = dict(hook.get("headers") or {})
            body_obj = hook.get("json")
            raw_body = hook.get("body")
            data = None
            if body_obj is not None:
                data = json.dumps(body_obj).encode("utf-8")
                headers.setdefault("Content-Type", "application/json")
            elif raw_body is not None:
                data = str(raw_body).encode("utf-8")

            timeout = float(hook.get("timeout", 15))
            req = urllib.request.Request(url, data=data, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    status = resp.status
                    resp_preview = resp.read().decode("utf-8", "replace")[:200]
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", "replace")[:300]
                raise HookError(f"HTTP Hook '{name}' 返回错误 HTTP {e.code}: {detail}") from e
            except Exception as e:
                raise HookError(f"HTTP Hook '{name}' 请求失败: {e}") from e

            expect_status = int(hook.get("expect_status", 200))
            if status != expect_status:
                raise HookError(f"HTTP Hook '{name}' 期望状态码 {expect_status}，实际 {status}: {resp_preview}")
            print(f"  [HTTP Hook] {name} -> HTTP {status} OK (server={target_srv})")
            logs.append(f"[http] {name} (server={target_srv}): {method} {url} -> {status}")

        elif htype == "cmd":
            command = str(raw_hook.get("command") or "").strip()
            expanded_cmd = project.expand(command) if project is not None else command
            if require_confirm:
                if non_interactive:
                    raise SafetyBlockedError(
                        f"安全拦截：safety.require_confirm=true 时，非交互模式禁止自动执行 CMD Hook '{name}'。"
                    )
                print(f"\n[安全确认 · CMD Hook] {name}")
                print(f"  将执行命令: {expanded_cmd}")
                ans = input("  >>> 确认仅操作测试库/测试环境并继续？(输入 y 回车放行，其他取消): ").strip().lower()
                if ans != "y":
                    raise SafetyBlockedError(f"用户取消执行 CMD Hook '{name}'。")

            hook = resolve_env_placeholders(raw_hook)
            timeout = float(hook.get("timeout", 30))
            print(f"  [CMD Hook] 执行 {name}")
            proc = subprocess.run(
                project.expand(str(hook.get("command") or "").strip()) if project is not None else str(hook.get("command") or "").strip(),
                shell=True,
                capture_output=True,
                timeout=timeout,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=str(project.dir) if project is not None else None,
            )
            if proc.returncode != 0:
                raise HookError(
                    f"CMD Hook '{name}' 执行失败 (code={proc.returncode}): {(proc.stderr or proc.stdout).strip()[:400]}"
                )
            out_preview = (proc.stdout or "").strip()[:160]
            logs.append(f"[cmd] {name}: OK {out_preview}")

    return logs
