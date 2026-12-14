"""Static QA project-pack linter (turns recurring QA mistakes into code gates).

Checks a project pack (`--project <dir>` or default from `config.json`) WITHOUT touching ADB:
  1. `project.json` health & security:
     - No plaintext API keys / DB passwords leaked into `project.json`
     - `package` non-empty, `home_anchor` valid, `safety.allowed_test_uids` configured when DB hosts set
  2. Icon asset integrity:
     - Every `dismiss_icons` entry and every `icon` referenced by UI recipes / playbooks exists in `icons_dir`
  3. UI recipes (`recipes/ui/*.json`):
     - Passes `validate_ui_recipe` (zero absolute coordinates, safe navigation actions only)
  4. Playbooks (`rules/*.json`):
     - Passes `validate_playbook_assertions` (Schema 2.0 zero-coord & negative-assertion anchor checks)
  5. Optional `--run-tests`: executes all framework `scripts/test_*.py` unit tests in one command.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.assertions import AssertionSchemaError, validate_playbook_assertions
from engine.project import Project, add_project_arg, load_settings
from engine.recovery import validate_ui_recipe


_SECRET_KEY_RE = re.compile(r"(api[_-]?key|password|passwd|secret|token)", re.I)
_SECRET_VAL_RE = re.compile(r"^(sk-[A-Za-z0-9]{12,}|AIza[0-9A-Za-z_-]{20,})$")


def _collect_icons_in_obj(obj: Any, out: Set[str]) -> None:
    if isinstance(obj, dict):
        ic = obj.get("icon")
        if isinstance(ic, str) and ic.strip():
            out.add(ic.strip())
        for v in obj.values():
            _collect_icons_in_obj(v, out)
    elif isinstance(obj, list):
        for item in obj:
            _collect_icons_in_obj(item, out)


def _scan_secrets(obj: Any, path: str, errors: List[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            sub = f"{path}.{k}" if path else str(k)
            if isinstance(v, str) and v.strip():
                if _SECRET_KEY_RE.search(str(k)) or _SECRET_VAL_RE.match(v.strip()):
                    errors.append(f"[SECRET] 疑似明文凭据写入 {sub}，请移至 .env.local")
            else:
                _scan_secrets(v, sub, errors)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _scan_secrets(item, f"{path}[{idx}]", errors)


def _icon_exists(icons_dir: Path, name: str) -> bool:
    cand = icons_dir / name
    if cand.is_file():
        return True
    for ext in (".png", ".jpg", ".jpeg", ".webp"):
        if (icons_dir / f"{name}{ext}").is_file():
            return True
    return False


def lint_project(project: Project) -> Tuple[List[str], List[str], Dict[str, Any]]:
    """Run all static checks on `project`. Returns (errors, warnings, stats)."""
    errors: List[str] = []
    warnings: List[str] = []

    # 1. project.json checks & secret scan
    _scan_secrets(project.raw, "project.json", errors)
    if not project.package:
        warnings.append("project.json 未填写 package（启动时将依赖前台自动识别）")
    safety = project.raw.get("safety") if isinstance(project.raw.get("safety"), dict) else {}
    if safety.get("allowed_db_hosts") and not safety.get("allowed_test_uids"):
        errors.append("project.json 配置了 allowed_db_hosts 但未配置 allowed_test_uids 白名单测试号")

    # 2. Check dismiss_icons exist
    missing_dismiss = [ic for ic in project.dismiss_icons if not _icon_exists(project.icons_dir, ic)]
    if missing_dismiss:
        warnings.append(f"project.json dismiss_icons 缺失图标文件 ({project.icons_dir}): {missing_dismiss}")

    # 3. Validate UI recipes (`recipes/ui/*.json`)
    ui_dir = project.recipes_dir / "ui"
    ui_recipe_files = sorted(ui_dir.glob("*.json")) if ui_dir.is_dir() else []
    referenced_icons: Dict[str, Set[str]] = {}
    for rp in ui_recipe_files:
        try:
            data = json.loads(rp.read_text(encoding="utf-8-sig"))
            validate_ui_recipe(data, path_label=rp.name)
            icons: Set[str] = set()
            _collect_icons_in_obj(data, icons)
            referenced_icons[f"recipes/ui/{rp.name}"] = icons
        except (json.JSONDecodeError, AssertionSchemaError) as exc:
            errors.append(f"[UI配方] {rp.name}: {exc}")

    # 4. Validate playbooks (`rules/*.json`)
    rule_files = sorted(project.rules_dir.glob("*.json")) if project.rules_dir.is_dir() else []
    v2_count = 0
    v1_count = 0
    for rf in rule_files:
        try:
            data = json.loads(rf.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError as exc:
            errors.append(f"[规则JSON] {rf.name}: 解析失败 ({exc})")
            continue
        if not isinstance(data, dict) or "stages" not in data:
            continue
        try:
            res = validate_playbook_assertions(data)
            if str(res.get("schema_version")) == "2.0":
                v2_count += 1
            else:
                v1_count += 1
            for w in res.get("warnings") or []:
                warnings.append(f"[{rf.name}] {w}")
            icons = set()
            _collect_icons_in_obj(data, icons)
            referenced_icons[f"rules/{rf.name}"] = icons
        except AssertionSchemaError as exc:
            errors.append(f"[规则校验] {rf.name}: {exc}")

    # 5. Cross-check all referenced icons exist in icons_dir
    for src_label, ic_set in referenced_icons.items():
        missing = sorted(ic for ic in ic_set if not _icon_exists(project.icons_dir, ic))
        if missing:
            errors.append(f"[缺图标] {src_label} 引用了不存在的图标: {missing}")

    stats = {
        "project": project.name,
        "ui_recipes_checked": len(ui_recipe_files),
        "playbooks_v2": v2_count,
        "playbooks_legacy": v1_count,
        "errors": len(errors),
        "warnings": len(warnings),
    }
    return errors, warnings, stats


def main() -> int:
    ap = argparse.ArgumentParser(description="项目包静态体检（零真机依赖：校验安全红线/配方/规则/图标引用）")
    ap.add_argument("--config", default=str(ROOT / "config.json"), help="框架配置文件路径")
    add_project_arg(ap)
    ap.add_argument("--run-tests", action="store_true", help="同时运行框架全部 scripts/test_*.py 单元测试")
    args = ap.parse_args()

    _, project = load_settings(Path(args.config), cli_project=args.project, required=True)
    assert project is not None
    errors, warnings, stats = lint_project(project)

    print(
        f"[Lint] 项目包: {stats['project']} | UI配方: {stats['ui_recipes_checked']} | "
        f"Playbook(v2/旧): {stats['playbooks_v2']}/{stats['playbooks_legacy']} | "
        f"ERROR: {stats['errors']} | WARN: {stats['warnings']}"
    )
    for w in warnings:
        print(f"  [WARN]  {w}")
    for e in errors:
        print(f"  [ERROR] {e}")

    test_rc = 0
    if args.run_tests:
        print("\n[Lint] 运行框架全量单元测试...")
        for tf in sorted((ROOT / "scripts").glob("test_*.py")):
            proc = subprocess.run([sys.executable, str(tf)], capture_output=False)
            if proc.returncode != 0:
                print(f"  [FAIL] {tf.name} (exit={proc.returncode})")
                test_rc = proc.returncode
                break

    if errors or test_rc != 0:
        return 1
    print("\n[Lint] 静态体检全部通过！")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
