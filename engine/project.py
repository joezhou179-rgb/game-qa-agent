"""Project-pack loader: keeps the framework free of any game/company-specific paths.

The framework (device/ brain/ engine/ report/ hooks/safe_db_hook.py) is generic. Everything that
belongs to one game lives in a separate *project pack* directory that contains `project.json`:

    <project_dir>/
      project.json        package, kb_dir, safety whitelists, logcat ignore words, default goal ...
      rules/              playbooks (+ checklist)
      recipes/            safe_db_hook recipes
      assets/icons/       icon templates cropped from this game
      runs/               run outputs (gitignored)

Project selection priority:  --project <dir>  >  env QA_PROJECT_DIR  >  config.json "project_dir".
Relative paths in config.json are resolved against the framework root; relative paths inside
project.json are resolved against the project dir.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

FRAMEWORK_ROOT = Path(__file__).resolve().parent.parent
PROJECT_FILE = "project.json"


class ProjectError(ValueError):
    """Raised when the project pack is missing or malformed."""


@dataclass
class Project:
    dir: Path
    name: str
    package: str
    kb_dir: Optional[Path]
    rules_dir: Path
    recipes_dir: Path
    icons_dir: Path
    runs_dir: Path
    checklist: Optional[Path]
    config_dir: Optional[Path] = None
    baseline_file: Optional[Path] = None
    dismiss_icons: List[str] = field(default_factory=list)
    dismiss_texts: List[str] = field(default_factory=list)
    mutating_dismiss_texts: List[str] = field(default_factory=list)
    forbidden_heal_keywords: List[str] = field(default_factory=list)
    blocking_keywords: List[str] = field(default_factory=list)
    home_anchor: Optional[Dict[str, Any]] = None
    raw: Dict[str, Any] = field(default_factory=dict)

    def placeholders(self) -> Dict[str, str]:
        return {
            "{framework}": str(FRAMEWORK_ROOT),
            "{project}": str(self.dir),
            "{recipes}": str(self.recipes_dir),
            "{rules}": str(self.rules_dir),
        }

    def expand(self, text: str) -> str:
        """Replace `{framework}` / `{project}` / `{recipes}` / `{rules}` placeholders."""
        out = str(text)
        for k, v in self.placeholders().items():
            out = out.replace(k, v)
        return out

    def summary(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "dir": str(self.dir),
            "package": self.package,
            "kb_dir": str(self.kb_dir) if self.kb_dir else "",
            "config_dir": str(self.config_dir) if self.config_dir else "",
            "baseline_file": str(self.baseline_file),
            "rules_dir": str(self.rules_dir),
            "recipes_dir": str(self.recipes_dir),
            "icons_dir": str(self.icons_dir),
            "runs_dir": str(self.runs_dir),
            "checklist": str(self.checklist) if self.checklist else "",
            "has_home_anchor": bool(self.home_anchor),
        }


def _read_json(path: Path) -> Dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as e:
        raise ProjectError(f"JSON 解析失败: {path} ({e})") from e
    if not isinstance(data, dict):
        raise ProjectError(f"配置文件顶层必须是对象: {path}")
    return data


def load_env_file(path: Path) -> None:
    """Load KEY=VALUE lines without overriding variables that are already set."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def load_base_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load framework-local config.json (falls back to config.example.json)."""
    path = Path(config_path) if config_path else FRAMEWORK_ROOT / "config.json"
    if path.exists():
        return _read_json(path)
    example = FRAMEWORK_ROOT / "config.example.json"
    if example.exists():
        return _read_json(example)
    return {}


def resolve_project_dir(cfg: Dict[str, Any], cli_project: str = "") -> Optional[Path]:
    raw = (cli_project or "").strip() or os.environ.get("QA_PROJECT_DIR", "").strip() or str(cfg.get("project_dir") or "").strip()
    if not raw:
        return None
    p = Path(os.path.expandvars(os.path.expanduser(raw)))
    if not p.is_absolute():
        p = (FRAMEWORK_ROOT / p) if not cli_project else (Path.cwd() / p)
    return p.resolve()


def _rel(base: Path, value: Any, default: str = "") -> Optional[Path]:
    s = str(value if value not in (None, "") else default).strip()
    if not s:
        return None
    p = Path(os.path.expandvars(os.path.expanduser(s)))
    return (p if p.is_absolute() else base / p).resolve()


def load_project(project_dir: Path) -> Project:
    pj = project_dir / PROJECT_FILE
    if not project_dir.is_dir():
        raise ProjectError(f"项目包目录不存在: {project_dir}")
    if not pj.exists():
        raise ProjectError(f"项目包缺少 {PROJECT_FILE}: {pj}")
    raw = _read_json(pj)
    return Project(
        dir=project_dir,
        name=str(raw.get("name") or project_dir.name),
        package=str(raw.get("package") or "").strip(),
        kb_dir=_rel(project_dir, raw.get("kb_dir")),
        config_dir=_rel(project_dir, raw.get("config_dir")),
        baseline_file=_rel(project_dir, raw.get("baseline_file"), "rules/known_issues_baseline.json") or (project_dir / "rules" / "known_issues_baseline.json"),
        rules_dir=_rel(project_dir, raw.get("rules_dir"), "rules"),
        recipes_dir=_rel(project_dir, raw.get("recipes_dir"), "recipes"),
        icons_dir=_rel(project_dir, raw.get("icons_dir"), "assets/icons"),
        runs_dir=_rel(project_dir, raw.get("runs_dir"), "runs"),
        checklist=_rel(project_dir, raw.get("checklist")),
        dismiss_icons=[str(x) for x in (raw.get("dismiss_icons") or [])],
        dismiss_texts=[str(x) for x in (raw.get("dismiss_texts") or [])],
        mutating_dismiss_texts=[str(x) for x in (raw.get("mutating_dismiss_texts") or [])],
        forbidden_heal_keywords=[str(x) for x in (raw.get("forbidden_heal_keywords") or [])],
        blocking_keywords=[str(x) for x in (raw.get("blocking_keywords") or [])],
        home_anchor=raw.get("home_anchor") if isinstance(raw.get("home_anchor"), dict) else None,
        raw=raw,
    )


def _merge_project_into_cfg(cfg: Dict[str, Any], project: Project) -> Dict[str, Any]:
    merged = dict(cfg)
    raw = project.raw

    # Per-key override for nested sections that are project-specific.
    for section in ("safety", "logcat", "som"):
        if isinstance(raw.get(section), dict):
            base = dict(merged.get(section) or {})
            base.update(raw[section])
            merged[section] = base

    for key in ("default_goal", "vision_mode", "max_steps", "action_wait_sec", "stall_diff_threshold"):
        if key in raw:
            merged[key] = raw[key]

    adb = dict(merged.get("adb") or {})
    if not str(adb.get("package") or "").strip() and project.package:
        adb["package"] = project.package
    merged["adb"] = adb
    return merged


def load_settings(
    config_path: Optional[Path] = None,
    cli_project: str = "",
    required: bool = True,
) -> Tuple[Dict[str, Any], Optional[Project]]:
    """Load framework config + project pack, merge them, and activate project-level resources.

    Returns (cfg, project). `cfg["_project"]` also references the Project for downstream code.
    """
    cfg = load_base_config(config_path)
    pdir = resolve_project_dir(cfg, cli_project)
    if pdir is None:
        if required:
            raise ProjectError(
                "未指定项目包。请任选其一：命令行 --project <目录> / 环境变量 QA_PROJECT_DIR / "
                "config.json 中填写 \"project_dir\"。"
            )
        return cfg, None

    project = load_project(pdir)
    cfg = _merge_project_into_cfg(cfg, project)
    cfg["_project"] = project

    # Project .env.local takes precedence over framework .env.local; neither overrides existing OS env vars.
    load_env_file(project.dir / ".env.local")
    load_env_file(FRAMEWORK_ROOT / ".env.local")

    from brain.icon_matcher import set_icon_dir

    set_icon_dir(project.icons_dir)
    return cfg, project


def get_runs_dir(cfg: Dict[str, Any]) -> Path:
    project: Optional[Project] = cfg.get("_project")
    return project.runs_dir if project else FRAMEWORK_ROOT / "runs"


def resolve_rule_path(rule: str, project: Optional[Project]) -> Path:
    """Accept an explicit path, or a short name looked up in the project's rules dir."""
    p = Path(rule)
    if p.exists():
        return p.resolve()
    if project is not None:
        for cand in (project.rules_dir / rule, project.rules_dir / f"{rule}.json", project.dir / rule):
            if cand.exists():
                return cand.resolve()
    raise FileNotFoundError(f"找不到规则文件: {rule}" + (f"（已查找 {project.rules_dir}）" if project else ""))


def resolve_recipe_path(recipe: str, project: Optional[Project]) -> Path:
    """Accept an explicit path, or a short name looked up in the project's recipes dir."""
    p = Path(recipe)
    if p.exists():
        return p.resolve()
    if project is not None:
        for cand in (project.recipes_dir / recipe, project.recipes_dir / f"{recipe}.json", project.dir / recipe):
            if cand.exists():
                return cand.resolve()
    raise FileNotFoundError(f"找不到配方文件: {recipe}" + (f"（已查找 {project.recipes_dir}）" if project else ""))


def add_project_arg(parser: Any) -> None:
    parser.add_argument(
        "--project",
        default="",
        help="项目包目录（含 project.json）。优先级：--project > 环境变量 QA_PROJECT_DIR > config.json project_dir",
    )
