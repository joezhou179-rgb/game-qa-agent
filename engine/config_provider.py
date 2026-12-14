"""Generic Excel config-table reader for Config-Driven Black-Box Assertions.

Zero game-specific paths or table names: reads `config_dir` from the active project pack
(`project.json` -> `config_dir` or env `QA_CONFIG_DIR`) so playbooks can assert live
on-screen UI values directly against the latest Excel config truth without hardcoding numbers.

Example `from_config` check block in a Playbook `assert_screen`:
  {
    "type": "text_exists",
    "from_config": {
      "table": "B_宝石基金.xlsx",
      "sheet": "DiamondFund",
      "key_field": "id",
      "key_value": 1,
      "field": "DiamondReward",
      "format": "{value}"
    }
  }
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


class ConfigAssertionError(RuntimeError):
    """Raised when a `from_config` specification cannot be resolved from Excel."""


_SHEET_CACHE: Dict[Tuple[str, str], Tuple[List[str], List[Tuple[Any, ...]]]] = {}


def clear_config_cache() -> None:
    _SHEET_CACHE.clear()


def resolve_config_dir(explicit_dir: Optional[Path] = None, project: Any = None) -> Optional[Path]:
    if explicit_dir is not None:
        return Path(explicit_dir)
    env_dir = os.environ.get("QA_CONFIG_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    if project is not None and getattr(project, "config_dir", None):
        return Path(project.config_dir)
    return None


def _load_sheet_rows(excel_path: Path, sheet_name: str) -> Tuple[List[str], List[Tuple[Any, ...]]]:
    cache_key = (str(excel_path.resolve()), sheet_name)
    if cache_key in _SHEET_CACHE:
        return _SHEET_CACHE[cache_key]
    try:
        import openpyxl  # type: ignore
    except ImportError as exc:
        raise ConfigAssertionError("缺少 openpyxl 依赖，无法执行配置驱动断言（请运行 pip install openpyxl）。") from exc

    if not excel_path.exists():
        raise ConfigAssertionError(f"配置表文件不存在: {excel_path}")

    wb = openpyxl.load_workbook(excel_path, read_only=True, data_only=True)
    try:
        if sheet_name not in wb.sheetnames:
            raise ConfigAssertionError(f"表 {excel_path.name} 中不存在 Sheet '{sheet_name}'，可用: {wb.sheetnames}")
        ws = wb[sheet_name]
        rows = list(ws.iter_rows(values_only=True))
    finally:
        wb.close()

    if not rows:
        raise ConfigAssertionError(f"表 {excel_path.name}!{sheet_name} 为空")

    # Find header row:
    #   1. Explicit Luban `##var` / `##name` row in first 6 rows
    #   2. Luban shorthand `##` row 0 (`('##', 'id', 'TargetCount', ...)`)
    #   3. Standard Excel first non-comment row
    header_row_idx = 0
    found_explicit = False
    for idx, r in enumerate(rows[:6]):
        first_cell = str(r[0] or "").strip() if r else ""
        if first_cell.lower() in ("##var", "##name"):
            header_row_idx = idx
            found_explicit = True
            break
    if not found_explicit:
        first0 = str(rows[0][0] or "").strip() if rows[0] else ""
        if first0 == "##" and len(rows[0]) > 1 and any(str(c or "").strip() for c in rows[0][1:]):
            header_row_idx = 0
        else:
            for idx, r in enumerate(rows[:6]):
                first_cell = str(r[0] or "").strip() if r else ""
                if not first_cell.startswith("##"):
                    header_row_idx = idx
                    break

    raw_header = rows[header_row_idx]
    headers = [str(x).strip() if x is not None else "" for x in raw_header]
    data_rows: List[Tuple[Any, ...]] = []
    for r in rows[header_row_idx + 1 :]:
        first_cell = str(r[0] or "").strip() if r else ""
        if first_cell.startswith("##"):
            continue
        data_rows.append(r)

    _SHEET_CACHE[cache_key] = (headers, data_rows)
    return headers, data_rows


def validate_from_config_spec(spec: Any, path: str, errors: List[str]) -> None:
    if not isinstance(spec, dict) or not spec:
        errors.append(f"{path}.from_config: 必须是非空对象")
        return
    for req in ("table", "sheet", "field"):
        if not isinstance(spec.get(req), str) or not spec[req].strip():
            errors.append(f"{path}.from_config.{req}: 必须提供非空字符串")
    has_kv = spec.get("key_value") not in (None, "")
    has_shorthand = isinstance(spec.get("key"), str) and "=" in spec["key"]
    if not (has_kv or has_shorthand):
        errors.append(f"{path}.from_config: 必须提供 key_value（或 key='id=1' 简写）")


def _parse_key_spec(spec: Dict[str, Any]) -> Tuple[str, str]:
    if isinstance(spec.get("key"), str) and "=" in spec["key"]:
        kf, kv = spec["key"].split("=", 1)
        return kf.strip(), kv.strip()
    kf = str(spec.get("key_field") or "id").strip()
    kv = str(spec.get("key_value")).strip()
    return kf, kv


def _format_config_value(raw_val: Any, spec: Dict[str, Any]) -> str:
    val = raw_val
    if val is None:
        return ""
    scale = spec.get("scale")
    if scale is not None:
        try:
            num = float(val) * float(scale)
            val = int(num) if num.is_integer() else round(num, 4)
        except (TypeError, ValueError):
            pass
    elif isinstance(val, float) and val.is_integer():
        val = int(val)
    fmt = str(spec.get("format") or "{value}")
    return fmt.format(value=val)


def resolve_config_expected(
    spec: Dict[str, Any],
    *,
    config_dir: Optional[Path] = None,
    project: Any = None,
) -> Tuple[str, str]:
    """Read live expected text from Excel config table. Returns (expected_text, trace_description)."""
    cdir = resolve_config_dir(explicit_dir=config_dir, project=project)
    if cdir is None:
        raise ConfigAssertionError(
            "未配置 config_dir，无法解析 from_config 断言。请在 project.json 添加 config_dir 或设置 QA_CONFIG_DIR。"
        )
    table = str(spec["table"]).strip()
    sheet = str(spec["sheet"]).strip()
    field = str(spec["field"]).strip()
    key_field, key_value = _parse_key_spec(spec)

    excel_path = Path(table) if Path(table).is_absolute() else (cdir / table)
    headers, data_rows = _load_sheet_rows(excel_path, sheet)

    if key_field not in headers:
        raise ConfigAssertionError(f"{table}!{sheet} 缺少主键列 '{key_field}'，可用列: {[h for h in headers if h][:20]}")
    if field not in headers:
        raise ConfigAssertionError(f"{table}!{sheet} 缺少目标字段列 '{field}'，可用列: {[h for h in headers if h][:20]}")

    k_idx = headers.index(key_field)
    f_idx = headers.index(field)

    for r in data_rows:
        if k_idx >= len(r):
            continue
        cell = r[k_idx]
        if cell is None:
            continue
        cell_str = str(int(cell)) if (isinstance(cell, float) and cell.is_integer()) else str(cell).strip()
        if cell_str == key_value:
            raw_val = r[f_idx] if f_idx < len(r) else None
            expected_text = _format_config_value(raw_val, spec)
            trace = f"配置真值 {table}!{sheet}[{key_field}={key_value}].{field}={expected_text}"
            return expected_text, trace

    raise ConfigAssertionError(f"{table}!{sheet} 未找到 {key_field}={key_value} 的配置行")
