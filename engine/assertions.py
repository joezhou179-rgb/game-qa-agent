"""Anchor-driven, coordinate-free UI assertion protocol & atomic evaluator.

Core guarantees (enforced in code, never left to manual discipline):
  1. Every assertion step is organized by:
       ticket (需求单号) + case_id (用例编号) + anchor (界面锚点) + checks (断言列表)
  2. Zero absolute coordinates in assertions (`x`, `y`, `x2`, `y2`, `region`, `bbox`,
     `coords` are rejected by static schema validation). Spatial checks use semantic
     relations relative to anchors (`above`, `below`, `left_of`, `right_of`, `same_row`,
     `near`). In `schema_version: "2.0"` playbooks, navigation steps are also checked
     against absolute coordinates unless explicitly opted out.
  3. Negative assertions (`text_not_exists`, `icon_not_exists`) MUST declare an `anchor`,
     MUST confirm the anchor exists on the SAME frame before evaluating non-existence,
     and MUST capture & persist that frame as evidence (ignoring `capture: false`).
     If the anchor is missing, the step is marked `BLOCKED (ANCHOR_MISSING)` and never
     falsely passes as `PASS`.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from PIL import Image

from brain.icon_matcher import IconMatch, find_icon
from brain.local_ocr import TextMatch, _extract_white_text_image, get_ocr_engine
from engine.config_provider import ConfigAssertionError, resolve_config_expected, validate_from_config_spec


SCHEMA_VERSION_CURRENT = "2.0"
FORBIDDEN_COORD_KEYS = frozenset({"x", "y", "x2", "y2", "region", "bbox", "coords"})
FORBIDDEN_V2_ACTIONS = frozenset({"tap", "tap_sequence"})
VALID_CHECK_TYPES = frozenset({"text_exists", "text_not_exists", "icon_exists", "icon_not_exists"})
NEGATIVE_CHECK_TYPES = frozenset({"text_not_exists", "icon_not_exists"})
VALID_RELATIONS = frozenset({"above", "below", "left_of", "right_of", "same_row", "near"})
VALID_STEP_ROLES = frozenset({"setup", "teardown", "nav"})


def normalize_step_case_ids(step: Dict[str, Any]) -> List[str]:
    """Extract normalized, deduplicated list of case_ids from a step (`case_ids` and/or `case_id`)."""
    out: List[str] = []
    seen: set[str] = set()
    raw_list = step.get("case_ids")
    if isinstance(raw_list, list):
        for item in raw_list:
            cid = str(item or "").strip()
            if cid and cid not in seen:
                seen.add(cid)
                out.append(cid)
    single = str(step.get("case_id") or "").strip()
    if single and single not in seen:
        seen.add(single)
        out.append(single)
    return out


class AssertionSchemaError(ValueError):
    """Raised when a playbook violates assertion protocol or zero-coordinate rules."""

    def __init__(self, errors: Sequence[str]) -> None:
        self.errors = list(errors)
        msg = "断言协议校验失败：\n  - " + "\n  - ".join(self.errors)
        super().__init__(msg)


@dataclass
class AnchorHit:
    spec: str
    kind: str  # "text" | "regex" | "icon"
    matched: str
    cx: int
    cy: int
    alias: str = ""
    score: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "spec": self.spec,
            "kind": self.kind,
            "matched": self.matched,
            "cx": self.cx,
            "cy": self.cy,
        }
        if self.alias:
            d["alias"] = self.alias
        if self.score is not None:
            d["score"] = round(self.score, 3)
        return d


@dataclass
class CheckEvaluation:
    check_type: str
    target: str
    passed: Optional[bool]  # None when skipped due to ANCHOR_MISSING
    status: str  # "PASS" | "FAIL" | "SKIPPED_ANCHOR_MISSING"
    detail: str
    relation: Optional[str] = None
    relative_to: Optional[str] = None
    matched: Optional[str] = None
    severity: str = "P1"
    desc: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.check_type,
            "target": self.target,
            "status": self.status,
            "passed": self.passed,
            "detail": self.detail,
            "relative_to": self.relative_to,
            "relation": self.relation,
            "matched": self.matched,
            "severity": self.severity,
            "desc": self.desc,
        }


@dataclass
class ScreenAssertionResult:
    ticket: str
    case_id: str
    screen: str
    status: str  # "PASS" | "FAIL" | "BLOCKED"
    reason_code: str  # "OK" | "CHECK_FAILED" | "ANCHOR_MISSING"
    has_negative_check: bool
    forced_screenshot: bool
    screenshot_rel: str
    anchor_matched: bool
    anchor_hits: List[AnchorHit] = field(default_factory=list)
    anchor_missing: List[str] = field(default_factory=list)
    checks: List[CheckEvaluation] = field(default_factory=list)
    vlm_checks: List[str] = field(default_factory=list)
    issues: List[Dict[str, Any]] = field(default_factory=list)
    ocr_preview: List[str] = field(default_factory=list)
    elapsed_sec: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ticket": self.ticket,
            "case_id": self.case_id,
            "screen": self.screen,
            "status": self.status,
            "reason_code": self.reason_code,
            "has_negative_check": self.has_negative_check,
            "forced_screenshot": self.forced_screenshot,
            "screenshot_rel": self.screenshot_rel,
            "anchor_matched": self.anchor_matched,
            "anchor_hits": [h.to_dict() for h in self.anchor_hits],
            "anchor_missing": list(self.anchor_missing),
            "checks": [c.to_dict() for c in self.checks],
            "vlm_checks": list(self.vlm_checks),
            "ocr_preview": list(self.ocr_preview),
            "elapsed_sec": round(self.elapsed_sec, 2),
        }

    def action_summary(self) -> str:
        passed_cnt = sum(1 for c in self.checks if c.status == "PASS")
        total_cnt = len(self.checks)
        tag = f"[{self.ticket}/{self.case_id}]" if self.ticket else f"[{self.case_id}]"
        if self.status == "BLOCKED":
            return f"ASSERT_SCREEN {tag} -> BLOCKED (锚点缺失: {', '.join(self.anchor_missing)})"
        return f"ASSERT_SCREEN {tag} -> {self.status} ({passed_cnt}/{total_cnt} 通过)"


# ---------------------------------------------------------------------------
# Static Schema Validation
# ---------------------------------------------------------------------------


def _find_forbidden_coords(obj: Any, path: str, errors: List[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in FORBIDDEN_COORD_KEYS:
                errors.append(f"{path}.{k}: 禁止写入绝对坐标或像素区域（请改用锚点或相对关系）")
            else:
                _find_forbidden_coords(v, f"{path}.{k}", errors)
    elif isinstance(obj, list):
        for idx, elem in enumerate(obj):
            _find_forbidden_coords(elem, f"{path}[{idx}]", errors)


def _describe_atom(atom: Dict[str, Any]) -> str:
    if atom.get("text"):
        return f"text:{atom['text']}"
    if atom.get("text_any"):
        return f"text_any:{'/'.join(str(x) for x in atom['text_any'])}"
    if atom.get("regex"):
        return f"regex:{atom['regex']}"
    if atom.get("icon"):
        return f"icon:{atom['icon']}"
    return "unknown"


def _validate_atom(atom: Any, path: str, errors: List[str]) -> None:
    if not isinstance(atom, dict):
        errors.append(f"{path}: 必须是对象")
        return
    _find_forbidden_coords(atom, path, errors)
    has_text = isinstance(atom.get("text"), str) and bool(atom["text"].strip())
    has_text_any = isinstance(atom.get("text_any"), list) and any(
        isinstance(x, str) and x.strip() for x in atom["text_any"]
    )
    has_regex = isinstance(atom.get("regex"), str) and bool(atom["regex"].strip())
    has_icon = isinstance(atom.get("icon"), str) and bool(atom["icon"].strip())
    if not (has_text or has_text_any or has_regex or has_icon):
        errors.append(f"{path}: 必须提供非空的 text / text_any / regex / icon 之一")
    if has_regex:
        try:
            re.compile(atom["regex"])
        except re.error as exc:
            errors.append(f"{path}.regex: 正则表达式无效 ({exc})")


def _normalize_anchor_spec(anchor: Any) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], float]:
    """Normalize shorthand or composite anchor into (all_of, any_of, timeout)."""
    if not isinstance(anchor, dict):
        return [], [], 4.0
    timeout = float(anchor.get("timeout", 4.0))
    all_of = list(anchor.get("all_of") or [])
    any_of = list(anchor.get("any_of") or [])
    if not all_of and not any_of:
        # Shorthand single anchor atom
        atom = {k: v for k, v in anchor.items() if k != "timeout"}
        if atom:
            all_of = [atom]
    return all_of, any_of, timeout


def validate_anchor_spec(anchor: Any, path: str, errors: List[str]) -> None:
    """Validate an anchor block (`all_of` / `any_of` / single atom) and reject absolute coordinates."""
    if not isinstance(anchor, dict) or not anchor:
        errors.append(f"{path}: 缺少界面锚点（必须是非空对象）")
        return
    _find_forbidden_coords(anchor, path, errors)
    all_of, any_of, _ = _normalize_anchor_spec(anchor)
    if not all_of and not any_of:
        errors.append(f"{path}: 至少声明一条有效锚点（all_of / any_of / text / text_any / regex / icon）")
        return
    for idx, atom in enumerate(all_of):
        _validate_atom(atom, f"{path}.all_of[{idx}]", errors)
    for idx, atom in enumerate(any_of):
        _validate_atom(atom, f"{path}.any_of[{idx}]", errors)


def evaluate_anchor_on_image(
    img: Image.Image,
    anchor: Dict[str, Any],
    *,
    ocr_engine: Any = None,
    icon_finder: Callable[..., Optional[IconMatch]] = find_icon,
) -> Tuple[bool, List[AnchorHit], List[str], List[str]]:
    """Single-frame anchor check returning (matched, hits, missing, ocr_preview)."""
    ocr = ocr_engine if ocr_engine is not None else get_ocr_engine()
    fc = _FrameCache(img, ocr)
    ok, hits, missing = _evaluate_anchor_on_frame(fc, anchor, icon_finder)
    return ok, hits, missing, fc.preview_lines(limit=10)


def step_has_negative_check(step: Dict[str, Any]) -> bool:
    for ck in step.get("checks") or []:
        if isinstance(ck, dict) and str(ck.get("type") or "").strip().lower() in NEGATIVE_CHECK_TYPES:
            return True
    return False


def validate_assert_screen_step(
    step: Dict[str, Any],
    *,
    default_ticket: str,
    path: str,
    errors: List[str],
    warnings: List[str],
) -> Tuple[str, int]:
    """Validate a single `assert_screen` step. Returns (case_id, negative_check_count)."""
    _find_forbidden_coords(step, path, errors)

    ticket = str(step.get("ticket") or default_ticket or "").strip()
    if not ticket:
        errors.append(f"{path}.ticket: 缺少需求单号（请在规则顶层或当前断言步填写 ticket，如 TICKET-1001）")

    case_ids = normalize_step_case_ids(step)
    case_id = case_ids[0] if case_ids else ""
    if not case_id:
        errors.append(f"{path}.case_ids: 缺少用例编号（请填写非空 case_ids 列表或 case_id，如 ['TC-12365-01']）")

    anchor = step.get("anchor")
    if not isinstance(anchor, dict) or not anchor:
        errors.append(f"{path}.anchor: 缺少界面锚点（所有断言必须绑定界面锚点）")
    else:
        validate_anchor_spec(anchor, f"{path}.anchor", errors)

    checks = step.get("checks")
    neg_count = 0
    if not isinstance(checks, list) or not checks:
        errors.append(f"{path}.checks: 至少声明一条断言")
    else:
        for idx, ck in enumerate(checks):
            cpath = f"{path}.checks[{idx}]"
            if not isinstance(ck, dict):
                errors.append(f"{cpath}: 必须是对象")
                continue
            _find_forbidden_coords(ck, cpath, errors)
            ctype = str(ck.get("type") or "").strip().lower()
            if ctype not in VALID_CHECK_TYPES:
                errors.append(f"{cpath}.type: 不支持的断言类型 {ctype!r}，允许值: {sorted(VALID_CHECK_TYPES)}")
                continue
            if ctype in NEGATIVE_CHECK_TYPES:
                neg_count += 1
            if ctype in ("text_exists", "text_not_exists"):
                has_t = isinstance(ck.get("text"), str) and bool(ck["text"].strip())
                has_ta = isinstance(ck.get("text_any"), list) and any(
                    isinstance(x, str) and x.strip() for x in ck["text_any"]
                )
                has_re = isinstance(ck.get("regex"), str) and bool(ck["regex"].strip())
                has_cfg = isinstance(ck.get("from_config"), dict) and bool(ck["from_config"])
                if has_cfg:
                    validate_from_config_spec(ck["from_config"], cpath, errors)
                if not (has_t or has_ta or has_re or has_cfg):
                    errors.append(f"{cpath}: {ctype} 必须提供 text / text_any / regex / from_config")
                if has_re:
                    try:
                        re.compile(ck["regex"])
                    except re.error as exc:
                        errors.append(f"{cpath}.regex: 正则表达式无效 ({exc})")
            elif ctype in ("icon_exists", "icon_not_exists"):
                if not (isinstance(ck.get("icon"), str) and ck["icon"].strip()):
                    errors.append(f"{cpath}: {ctype} 必须提供 icon 名称")

            rel_to = ck.get("relative_to")
            rel = ck.get("relation")
            if rel_to and not rel:
                errors.append(f"{cpath}.relation: 指定了 relative_to 时必须同时填写 relation ({sorted(VALID_RELATIONS)})")
            elif rel and not rel_to:
                errors.append(f"{cpath}.relative_to: 指定了 relation 时必须同时填写 relative_to（锚点文字或 alias）")
            elif rel and str(rel).strip().lower() not in VALID_RELATIONS:
                errors.append(f"{cpath}.relation: 不支持的相对关系 {rel!r}，允许值: {sorted(VALID_RELATIONS)}")

    if neg_count > 0 and step.get("capture") is False:
        warnings.append(
            f"{path} ({case_id or '未命名'}): 含「不存在」断言但写了 capture=false；运行时引擎将强制覆写为 capture=true 落盘证据截图"
        )

    return case_id, neg_count


def validate_playbook_assertions(playbook: Dict[str, Any]) -> Dict[str, Any]:
    """Validate an entire playbook against assertion & v2.0 zero-coordinate rules."""
    errors: List[str] = []
    warnings: List[str] = []
    schema_version = str(playbook.get("schema_version") or "1.0").strip()
    default_ticket = str(playbook.get("ticket") or "").strip()
    is_v2 = schema_version.startswith("2.")
    allow_legacy_coords = bool(playbook.get("allow_legacy_coords", False))

    if is_v2 and not default_ticket:
        errors.append("playbook.ticket: schema_version 2.0 必须在顶层填写需求单号 ticket（如 TICKET-1001）")

    assertion_step_count = 0
    negative_check_count = 0
    stages_with_entry_anchor = 0
    ui_recipe_hooks = 0
    case_ids: List[str] = []
    seen_case_ids: set[str] = set()
    all_step_case_ids: List[str] = []
    seen_step_case_ids: set[str] = set()

    for s_idx, stage in enumerate(playbook.get("stages") or []):
        st_id = str(stage.get("id") or f"stage_{s_idx + 1}")
        if stage.get("entry_anchor") is not None:
            validate_anchor_spec(stage.get("entry_anchor"), f"stages[{st_id}].entry_anchor", errors)
            stages_with_entry_anchor += 1
        for hk in (stage.get("before_hooks") or []) + (stage.get("after_hooks") or []):
            if isinstance(hk, dict) and str(hk.get("type") or "").strip().lower() == "ui_recipe":
                ui_recipe_hooks += 1
        for idx, step in enumerate(stage.get("steps") or []):
            if not isinstance(step, dict):
                continue
            spath = f"stages[{st_id}].steps[{idx}]"
            action = str(step.get("action") or "").strip().lower()
            step_cids = normalize_step_case_ids(step)
            for cid in step_cids:
                if cid not in seen_step_case_ids:
                    seen_step_case_ids.add(cid)
                    all_step_case_ids.append(cid)

            if action == "assert_screen":
                assertion_step_count += 1
                cid, neg_cnt = validate_assert_screen_step(
                    step,
                    default_ticket=default_ticket,
                    path=spath,
                    errors=errors,
                    warnings=warnings,
                )
                negative_check_count += neg_cnt
                for c_item in step_cids:
                    if c_item in seen_case_ids:
                        warnings.append(f"{spath}: 用例编号 {c_item!r} 在断言步中重复出现")
                    seen_case_ids.add(c_item)
                    case_ids.append(c_item)
                continue

            if is_v2:
                has_case_field = ("case_ids" in step) or ("case_id" in step)
                if not has_case_field:
                    errors.append(
                        f"{spath}.case_ids: schema_version 2.0 每个步骤都必须显式携带 case_ids"
                        "（若为纯前置/清理导航步，请显式写 case_ids: [] 且声明 step_role: 'setup'|'teardown'|'nav'）"
                    )
                elif "case_ids" in step and not isinstance(step["case_ids"], list):
                    errors.append(f"{spath}.case_ids: 必须是字符串列表")
                elif not step_cids:
                    role = str(step.get("step_role") or "").strip().lower()
                    if role not in VALID_STEP_ROLES:
                        errors.append(
                            f"{spath}.case_ids: case_ids 为空时必须声明合法 step_role ({sorted(VALID_STEP_ROLES)})"
                        )

            if is_v2 and not allow_legacy_coords:
                if action in FORBIDDEN_V2_ACTIONS:
                    errors.append(
                        f"{spath}.action: schema_version 2.0 禁止绝对坐标点击动作 {action!r}（请改用 tap_text / tap_icon / back）"
                    )
                _find_forbidden_coords(step, spath, errors)

            if action == "assert_text" and step.get("should_exist") is False:
                warnings.append(
                    f"{spath}: 旧版 assert_text(should_exist=false) 缺少界面锚点与强截图守卫，建议迁移至 action='assert_screen'"
                )

    if errors:
        raise AssertionSchemaError(errors)

    return {
        "schema_version": schema_version,
        "ticket": default_ticket,
        "zero_coord_enforced": bool(is_v2 and not allow_legacy_coords),
        "case_ids_enforced": is_v2,
        "stages_with_entry_anchor": stages_with_entry_anchor,
        "ui_recipe_hooks": ui_recipe_hooks,
        "assertion_step_count": assertion_step_count,
        "negative_check_count": negative_check_count,
        "case_ids": case_ids,
        "step_case_ids": all_step_case_ids,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Same-Frame Atomic Evaluator
# ---------------------------------------------------------------------------


class _FrameCache:
    """Lazy per-frame OCR cache so anchor + all checks evaluate on ONE exact frame."""

    def __init__(self, img: Image.Image, ocr_engine: Any) -> None:
        self.img = img.convert("RGB")
        self.ocr = ocr_engine
        self._raw: Optional[dict] = None
        self._wt_img: Optional[Image.Image] = None
        self._wt_raw: Optional[dict] = None
        self._lines: Optional[List[TextMatch]] = None
        self._wt_lines: Optional[List[TextMatch]] = None

    def raw(self) -> dict:
        if self._raw is None:
            self._raw = self.ocr.recognize_raw(self.img)
        return self._raw

    def wt_raw(self) -> Tuple[Image.Image, dict]:
        if self._wt_raw is None:
            self._wt_img = _extract_white_text_image(self.img, threshold=205)
            self._wt_raw = self.ocr.recognize_raw(self._wt_img)
        assert self._wt_img is not None
        return self._wt_img, self._wt_raw

    def lines(self) -> List[TextMatch]:
        if self._lines is None:
            self._lines = self._extract_lines_from_raw(self.raw())
        return self._lines

    def wt_lines(self) -> List[TextMatch]:
        if self._wt_lines is None:
            _, wr = self.wt_raw()
            self._wt_lines = self._extract_lines_from_raw(wr)
        return self._wt_lines

    def _extract_lines_from_raw(self, data: dict) -> List[TextMatch]:
        w = max(1, int(data.get("width") or 1))
        h = max(1, int(data.get("height") or 1))
        scale = float(data.get("scale") or 1.0)
        out: List[TextMatch] = []
        for ln in data.get("lines") or []:
            words = ln.get("words") or []
            if not words:
                continue
            bx1 = min(float(wd["x"]) for wd in words)
            by1 = min(float(wd["y"]) for wd in words)
            bx2 = max(float(wd["x"]) + float(wd["w"]) for wd in words)
            by2 = max(float(wd["y"]) + float(wd["h"]) for wd in words)
            raw_t = str(ln.get("t") or "")
            compact_t = re.sub(r"\s+", "", raw_t)
            out.append(self.ocr._make_match(compact_t, raw_t, bx1, by1, bx2, by2, w, h, scale))
        return out

    def find_text_matches(self, query: str, *, exact: bool = False, allow_white_fallback: bool = True) -> List[TextMatch]:
        matches = self.ocr.find_all_matches(self.img, query, exact=exact, region=None, _precomputed_raw=self.raw())
        if not matches and allow_white_fallback:
            wt_img, wt_raw = self.wt_raw()
            matches = self.ocr.find_all_matches(wt_img, query, exact=exact, region=None, _precomputed_raw=wt_raw)
        return matches

    def find_regex_matches(self, pattern: str, *, allow_white_fallback: bool = True) -> List[TextMatch]:
        rx = re.compile(pattern)
        hits = [ln for ln in self.lines() if rx.search(ln.text) or rx.search(ln.line_text)]
        if not hits and allow_white_fallback:
            hits = [ln for ln in self.wt_lines() if rx.search(ln.text) or rx.search(ln.line_text)]
        return hits

    def preview_lines(self, limit: int = 12) -> List[str]:
        return [f"({ln.cx},{ln.cy}) {ln.line_text}" for ln in self.lines()[:limit]]


def _check_relation(candidate_cx: int, candidate_cy: int, ref_cx: int, ref_cy: int, relation: str) -> bool:
    rel = relation.strip().lower()
    if rel == "above":
        return candidate_cy < ref_cy
    if rel == "below":
        return candidate_cy > ref_cy
    if rel == "left_of":
        return candidate_cx < ref_cx
    if rel == "right_of":
        return candidate_cx > ref_cx
    if rel == "same_row":
        return abs(candidate_cy - ref_cy) <= 65
    if rel == "near":
        return math.hypot(candidate_cx - ref_cx, candidate_cy - ref_cy) <= 260
    return False


def _match_atom_on_frame(
    frame: _FrameCache,
    atom: Dict[str, Any],
    icon_finder: Callable[..., Optional[IconMatch]],
) -> Optional[AnchorHit]:
    alias = str(atom.get("alias") or "").strip()
    exact = bool(atom.get("exact", False))

    if atom.get("text"):
        q = str(atom["text"])
        ms = frame.find_text_matches(q, exact=exact)
        if ms:
            m = ms[0]
            return AnchorHit(spec=f"text:{q}", kind="text", matched=m.line_text, cx=m.cx, cy=m.cy, alias=alias)
        return None

    if atom.get("text_any"):
        cands = [str(x) for x in atom["text_any"] if str(x).strip()]
        for q in cands:
            ms = frame.find_text_matches(q, exact=exact)
            if ms:
                m = ms[0]
                return AnchorHit(
                    spec=f"text_any:{'/'.join(cands)}",
                    kind="text",
                    matched=m.line_text,
                    cx=m.cx,
                    cy=m.cy,
                    alias=alias,
                )
        return None

    if atom.get("regex"):
        pat = str(atom["regex"])
        ms = frame.find_regex_matches(pat)
        if ms:
            m = ms[0]
            return AnchorHit(spec=f"regex:{pat}", kind="regex", matched=m.line_text, cx=m.cx, cy=m.cy, alias=alias)
        return None

    if atom.get("icon"):
        iname = str(atom["icon"])
        thr = float(atom.get("threshold", 0.78))
        im = icon_finder(frame.img, iname, threshold=thr, region=None)
        if im is not None:
            return AnchorHit(
                spec=f"icon:{iname}",
                kind="icon",
                matched=im.icon_name,
                cx=im.cx,
                cy=im.cy,
                alias=alias,
                score=im.score,
            )
        return None

    return None


def _evaluate_anchor_on_frame(
    frame: _FrameCache,
    anchor: Dict[str, Any],
    icon_finder: Callable[..., Optional[IconMatch]],
) -> Tuple[bool, List[AnchorHit], List[str]]:
    all_of, any_of, _ = _normalize_anchor_spec(anchor)
    hits: List[AnchorHit] = []
    missing: List[str] = []

    for atom in all_of:
        h = _match_atom_on_frame(frame, atom, icon_finder)
        if h is not None:
            hits.append(h)
        else:
            missing.append(_describe_atom(atom))

    if any_of:
        any_hit: Optional[AnchorHit] = None
        for atom in any_of:
            h = _match_atom_on_frame(frame, atom, icon_finder)
            if h is not None:
                any_hit = h
                break
        if any_hit is not None:
            hits.append(any_hit)
        else:
            missing.append("any_of(" + " | ".join(_describe_atom(a) for a in any_of) + ")")

    return (len(missing) == 0 and len(hits) > 0), hits, missing


def _resolve_reference_point(
    ref_name: str,
    anchor_hits: List[AnchorHit],
    frame: _FrameCache,
) -> Optional[Tuple[int, int, str]]:
    """Resolve `relative_to` by anchor alias, anchor text/spec, or live OCR text on the same frame."""
    key = ref_name.strip()
    for h in anchor_hits:
        if h.alias and h.alias == key:
            return h.cx, h.cy, f"anchor[{h.alias}]"
    for h in anchor_hits:
        if key in h.spec or key in h.matched:
            return h.cx, h.cy, f"anchor[{h.matched}]"
    ms = frame.find_text_matches(key, exact=False)
    if ms:
        return ms[0].cx, ms[0].cy, f"text[{ms[0].line_text}]"
    return None


def _build_anchor_roi(ref_cx: int, ref_cy: int, relation: str) -> Tuple[int, int, int, int]:
    """Compute a safe normalized (0..1000) ROI around an anchor for 2x local zoom OCR retry."""
    rel = relation.strip().lower()
    if rel == "same_row":
        return (0, max(0, ref_cy - 85), 1000, min(1000, ref_cy + 85))
    if rel == "below":
        return (max(0, ref_cx - 240), max(0, ref_cy - 10), min(1000, ref_cx + 240), min(1000, ref_cy + 300))
    if rel == "above":
        return (max(0, ref_cx - 240), max(0, ref_cy - 300), min(1000, ref_cx + 240), min(1000, ref_cy + 10))
    if rel == "right_of":
        return (max(0, ref_cx - 10), max(0, ref_cy - 110), min(1000, ref_cx + 420), min(1000, ref_cy + 110))
    if rel == "left_of":
        return (max(0, ref_cx - 420), max(0, ref_cy - 110), min(1000, ref_cx + 10), min(1000, ref_cy + 110))
    return (max(0, ref_cx - 240), max(0, ref_cy - 180), min(1000, ref_cx + 240), min(1000, ref_cy + 180))


def _collect_text_candidates(
    frame: _FrameCache,
    ck: Dict[str, Any],
    *,
    resolved_text: Optional[str] = None,
    ref_pt: Optional[Tuple[int, int, str]] = None,
    relation: Optional[str] = None,
) -> Tuple[str, List[TextMatch]]:
    exact = bool(ck.get("exact", False))
    if resolved_text is not None:
        q = resolved_text
        hits = frame.find_text_matches(q, exact=exact)
        if not hits and ref_pt is not None and relation and hasattr(frame.ocr, "find_text"):
            roi = _build_anchor_roi(ref_pt[0], ref_pt[1], relation)
            zoomed = frame.ocr.find_text(frame.img, q, exact=exact, region=roi, fallback_white_text=False)
            if zoomed is not None:
                hits = [zoomed]
        return q, hits
    if ck.get("text"):
        q = str(ck["text"])
        hits = frame.find_text_matches(q, exact=exact)
        if not hits and ref_pt is not None and relation and hasattr(frame.ocr, "find_text"):
            roi = _build_anchor_roi(ref_pt[0], ref_pt[1], relation)
            zoomed = frame.ocr.find_text(frame.img, q, exact=exact, region=roi, fallback_white_text=False)
            if zoomed is not None:
                hits = [zoomed]
        return q, hits
    if ck.get("text_any"):
        cands = [str(x) for x in ck["text_any"] if str(x).strip()]
        all_hits: List[TextMatch] = []
        for q in cands:
            all_hits.extend(frame.find_text_matches(q, exact=exact))
        if not all_hits and ref_pt is not None and relation and hasattr(frame.ocr, "find_text"):
            roi = _build_anchor_roi(ref_pt[0], ref_pt[1], relation)
            for q in cands:
                zoomed = frame.ocr.find_text(frame.img, q, exact=exact, region=roi, fallback_white_text=False)
                if zoomed is not None:
                    all_hits.append(zoomed)
                    break
        return " / ".join(cands), all_hits
    if ck.get("regex"):
        pat = str(ck["regex"])
        return f"/{pat}/", frame.find_regex_matches(pat)
    return "", []


def evaluate_screen_assertion(
    driver: Any,
    step: Dict[str, Any],
    *,
    ticket: str,
    save_image_path: Path,
    screenshot_rel: str,
    ocr_engine: Any = None,
    icon_finder: Callable[..., Optional[IconMatch]] = find_icon,
    config_dir: Optional[Path] = None,
    project: Any = None,
) -> Tuple[ScreenAssertionResult, Image.Image]:
    """Atomically evaluate `assert_screen` on a single captured frame and persist evidence image."""
    t0 = time.time()
    errors: List[str] = []
    warnings: List[str] = []
    case_id, neg_cnt = validate_assert_screen_step(
        step, default_ticket=ticket, path="assert_screen", errors=errors, warnings=warnings
    )
    if errors:
        raise AssertionSchemaError(errors)

    effective_ticket = str(step.get("ticket") or ticket).strip()
    screen_name = str(step.get("screen") or case_id)
    anchor = step["anchor"]
    _, _, timeout = _normalize_anchor_spec(anchor)
    poll = float(step.get("poll", 0.5))
    has_negative = neg_cnt > 0
    vlm_checks = [str(x).strip() for x in (step.get("vlm_checks") or []) if str(x).strip()]
    ocr = ocr_engine if ocr_engine is not None else get_ocr_engine()

    # Step 1: Wait until anchor appears (or timeout); lock the exact frame used for judgment.
    deadline = time.time() + max(0.0, timeout)
    first = True
    locked_frame: Optional[_FrameCache] = None
    anchor_ok = False
    anchor_hits: List[AnchorHit] = []
    anchor_missing: List[str] = []

    while True:
        img = driver.screencap(max_age_sec=0.35 if first else 0.0)
        first = False
        fc = _FrameCache(img, ocr)
        ok, hits, missing = _evaluate_anchor_on_frame(fc, anchor, icon_finder)
        locked_frame = fc
        anchor_ok, anchor_hits, anchor_missing = ok, hits, missing
        if ok or time.time() >= deadline:
            break
        time.sleep(poll)

    # Upgrade to lossless ADB Raw frame for final small-text assertion & evidence when scrcpy is active.
    if locked_frame is not None and (
        locked_frame.img.info.get("capture_source") == "scrcpy"
        or locked_frame.img.info.get("physical_size")
    ):
        try:
            hd_img = driver.screencap(max_age_sec=0.0, full_res=True)
            hd_fc = _FrameCache(hd_img, ocr)
            hd_ok, hd_hits, hd_missing = _evaluate_anchor_on_frame(hd_fc, anchor, icon_finder)
            locked_frame = hd_fc
            anchor_ok, anchor_hits, anchor_missing = hd_ok, hd_hits, hd_missing
        except TypeError:
            pass

    assert locked_frame is not None

    # Step 2: ALWAYS persist the exact judgment frame (forced especially for negative assertions & blocked states).
    save_image_path.parent.mkdir(parents=True, exist_ok=True)
    locked_frame.img.save(save_image_path)
    forced_screenshot = bool(has_negative or step.get("capture") is False)
    ocr_preview = locked_frame.preview_lines(limit=12)

    # Step 3: Guard against false-positive negative assertions when anchor is missing!
    if not anchor_ok:
        skipped_evals: List[CheckEvaluation] = []
        for ck in step.get("checks") or []:
            ctype = str(ck.get("type") or "").strip().lower()
            target_label = (
                str(ck.get("text") or "")
                or (" / ".join(str(x) for x in (ck.get("text_any") or [])))
                or (f"/{ck['regex']}/" if ck.get("regex") else "")
                or str(ck.get("icon") or "")
            )
            skipped_evals.append(
                CheckEvaluation(
                    check_type=ctype,
                    target=target_label,
                    passed=None,
                    status="SKIPPED_ANCHOR_MISSING",
                    detail="界面锚点未命中，跳过断言（禁止假过）",
                    relative_to=ck.get("relative_to"),
                    relation=ck.get("relation"),
                    severity=str(ck.get("severity") or "P1"),
                    desc=str(ck.get("desc") or ""),
                )
            )

        block_issue = {
            "severity": str(step.get("severity") or "P1"),
            "source": "screen_assertion",
            "category": "AnchorNotFound",
            "ticket": effective_ticket,
            "case_id": case_id,
            "title": f"[{case_id}] 界面锚点未命中，阻塞断言: {', '.join(anchor_missing)}",
            "description": (
                f"预期进入界面 [{screen_name}]，但未检测到锚点 {anchor_missing}。"
                f"已强制保留现场截图，拒绝将后续断言（含不存在断言）误判为 PASS。"
                f" 当前屏显摘要: {'; '.join(ocr_preview[:6])}"
            ),
            "confidence": "high",
        }
        res = ScreenAssertionResult(
            ticket=effective_ticket,
            case_id=case_id,
            screen=screen_name,
            status="BLOCKED",
            reason_code="ANCHOR_MISSING",
            has_negative_check=has_negative,
            forced_screenshot=forced_screenshot,
            screenshot_rel=screenshot_rel,
            anchor_matched=False,
            anchor_hits=anchor_hits,
            anchor_missing=anchor_missing,
            checks=skipped_evals,
            vlm_checks=vlm_checks,
            issues=[block_issue],
            ocr_preview=ocr_preview,
            elapsed_sec=time.time() - t0,
        )
        return res, locked_frame.img

    # Step 4: Evaluate all checks atomically on the SAME locked frame.
    evals: List[CheckEvaluation] = []
    issues: List[Dict[str, Any]] = []

    for ck in step.get("checks") or []:
        ctype = str(ck["type"]).strip().lower()
        sev = str(ck.get("severity") or step.get("severity") or "P1")
        desc = str(ck.get("desc") or "")
        rel_to = str(ck.get("relative_to") or "").strip() or None
        relation = str(ck.get("relation") or "").strip().lower() or None

        ref_pt: Optional[Tuple[int, int, str]] = None
        if rel_to:
            ref_pt = _resolve_reference_point(rel_to, anchor_hits, locked_frame)

        if ctype in ("text_exists", "text_not_exists"):
            cfg_trace = ""
            resolved_cfg_text: Optional[str] = None
            cfg_err = ""
            if isinstance(ck.get("from_config"), dict) and ck["from_config"]:
                try:
                    resolved_cfg_text, cfg_trace = resolve_config_expected(
                        ck["from_config"],
                        config_dir=config_dir,
                        project=project,
                    )
                except ConfigAssertionError as exc:
                    cfg_err = str(exc)

            if cfg_err:
                target_label = f"from_config:{ck['from_config'].get('table', '')}!{ck['from_config'].get('sheet', '')}"
                passed = False
                detail = f"配置驱动断言解析失败：{cfg_err}"
                matched_str = None
                candidates = []
                matched_hits = []
            else:
                target_label, candidates = _collect_text_candidates(
                    locked_frame,
                    ck,
                    resolved_text=resolved_cfg_text,
                    ref_pt=ref_pt,
                    relation=relation,
                )
                if rel_to and relation:
                    if ref_pt is None:
                        matched_hits = []
                        ref_missing_note = f"相对参考锚点 '{rel_to}' 未在当前帧命中"
                    else:
                        matched_hits = [m for m in candidates if _check_relation(m.cx, m.cy, ref_pt[0], ref_pt[1], relation)]
                        ref_missing_note = ""
                else:
                    matched_hits = candidates
                    ref_missing_note = ""

                cfg_suffix = f" [{cfg_trace}]" if cfg_trace else ""
                if ctype == "text_exists":
                    if rel_to and ref_pt is None:
                        passed = False
                        detail = f"失败：{ref_missing_note}{cfg_suffix}"
                        matched_str = None
                    elif matched_hits:
                        m0 = matched_hits[0]
                        passed = True
                        rel_note = f"（满足 {relation} {ref_pt[2]}）" if (rel_to and ref_pt) else ""
                        detail = f"命中 '{m0.line_text}' @({m0.cx},{m0.cy}){rel_note}{cfg_suffix}"
                        matched_str = m0.line_text
                    else:
                        passed = False
                        if candidates and rel_to and ref_pt:
                            detail = f"虽找到 '{candidates[0].line_text}' @({candidates[0].cx},{candidates[0].cy})，但不满足 {relation} {ref_pt[2]} @({ref_pt[0]},{ref_pt[1]}){cfg_suffix}"
                        else:
                            detail = f"未在当前界面找到文字 '{target_label}'{cfg_suffix}"
                        matched_str = None
                else:  # text_not_exists
                    if rel_to and ref_pt is None:
                        passed = False
                        detail = f"失败：{ref_missing_note}，无法安全验证相对区域不存在{cfg_suffix}"
                        matched_str = None
                    elif not matched_hits:
                        passed = True
                        rel_note = f"在 {ref_pt[2]} 的 {relation} 方向" if (rel_to and ref_pt) else "全屏"
                        detail = f"锚点已确认，{rel_note}未检测到 '{target_label}'（已强制截图）{cfg_suffix}"
                        matched_str = None
                    else:
                        m0 = matched_hits[0]
                        passed = False
                        detail = f"预期不存在 '{target_label}'，但检测到 '{m0.line_text}' @({m0.cx},{m0.cy}){cfg_suffix}"
                        matched_str = None

        else:  # icon_exists / icon_not_exists
            iname = str(ck["icon"])
            thr = float(ck.get("threshold", 0.78))
            target_label = f"icon:{iname}"
            im = icon_finder(locked_frame.img, iname, threshold=thr, region=None)
            icon_hit: Optional[IconMatch] = im
            if icon_hit is not None and rel_to and relation:
                if ref_pt is None or not _check_relation(icon_hit.cx, icon_hit.cy, ref_pt[0], ref_pt[1], relation):
                    icon_hit = None

            if ctype == "icon_exists":
                if rel_to and ref_pt is None:
                    passed = False
                    detail = f"失败：相对参考锚点 '{rel_to}' 未命中"
                    matched_str = None
                elif icon_hit is not None:
                    passed = True
                    detail = f"命中图标 '{iname}' (score={icon_hit.score:.2f}) @({icon_hit.cx},{icon_hit.cy})"
                    matched_str = iname
                else:
                    passed = False
                    detail = f"未找到图标 '{iname}' (threshold={thr})"
                    matched_str = None
            else:  # icon_not_exists
                if rel_to and ref_pt is None:
                    passed = False
                    detail = f"失败：相对参考锚点 '{rel_to}' 未命中，无法安全验证图标不存在"
                    matched_str = None
                elif icon_hit is None:
                    passed = True
                    detail = f"锚点已确认，未检测到图标 '{iname}'（已强制截图）"
                    matched_str = None
                else:
                    passed = False
                    detail = f"预期不存在图标 '{iname}'，但命中 (score={icon_hit.score:.2f}) @({icon_hit.cx},{icon_hit.cy})"
                    matched_str = iname

        ev = CheckEvaluation(
            check_type=ctype,
            target=target_label,
            passed=passed,
            status="PASS" if passed else "FAIL",
            detail=detail,
            relation=relation,
            relative_to=rel_to,
            matched=matched_str,
            severity=sev,
            desc=desc,
        )
        evals.append(ev)
        if not passed:
            issues.append(
                {
                    "severity": sev,
                    "source": "screen_assertion",
                    "category": "ScreenAssertionFailed",
                    "ticket": effective_ticket,
                    "case_id": case_id,
                    "title": f"[{case_id}] 断言失败 ({ctype}): {desc or target_label}",
                    "description": f"界面 [{screen_name}]（锚点已命中）执行 {ctype} 失败：{detail}",
                    "confidence": "high",
                }
            )

    overall_status = "PASS" if all(e.passed for e in evals) else "FAIL"
    res = ScreenAssertionResult(
        ticket=effective_ticket,
        case_id=case_id,
        screen=screen_name,
        status=overall_status,
        reason_code="OK" if overall_status == "PASS" else "CHECK_FAILED",
        has_negative_check=has_negative,
        forced_screenshot=forced_screenshot,
        screenshot_rel=screenshot_rel,
        anchor_matched=True,
        anchor_hits=anchor_hits,
        anchor_missing=[],
        checks=evals,
        vlm_checks=vlm_checks,
        issues=issues,
        ocr_preview=ocr_preview,
        elapsed_sec=time.time() - t0,
    )
    return res, locked_frame.img
