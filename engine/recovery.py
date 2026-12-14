"""Lightweight execution stability primitives (intentionally simple, zero over-engineering).

Three concrete guarantees:
  1. Stage-entry anchor confirmation (`wait_for_anchor`): reuse engine/assertions.py
     anchor syntax so every stage confirms the expected screen before clicking anything.
  2. UI precondition recipes (`execute_ui_recipe`): reusable zero-coordinate navigation
     recipes under `<project>/recipes/ui/*.json` executed by stage `before_hooks`.
     Skips immediately if already on `target_anchor`.
  3. Bounded 3-level fallback recovery (`recover_to_target`):
       L1 Dismiss unexpected popups (max 2 attempts; ALWAYS screenshots & records P2)
       L2 Press back to known screen (`home_anchor`, max 3 backs) -> re-run UI recipe
       L3 Restart App (bounded by RecoveryBudget) -> wait `home_anchor` -> re-run UI recipe
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

from PIL import Image

from brain.icon_matcher import (
    IconMatch,
    find_any_icon,
    find_icon,
    tap_icon as img_tap_icon,
    wait_icon as img_wait_icon,
)
from brain.local_ocr import get_ocr_engine, tap_text as ocr_tap_text, wait_text as ocr_wait_text
from engine.assertions import (
    AnchorHit,
    AssertionSchemaError,
    FORBIDDEN_V2_ACTIONS,
    _find_forbidden_coords,
    _normalize_anchor_spec,
    evaluate_anchor_on_image,
    validate_anchor_spec,
)


ALLOWED_UI_RECIPE_ACTIONS = frozenset({"tap_text", "tap_icon", "wait_text", "wait_icon", "back", "wait"})

# Universal high-risk payment / spend / gacha / destructive keywords that auto self-heal MUST NEVER click.
DEFAULT_FORBIDDEN_HEAL_KEYWORDS: Tuple[str, ...] = (
    "购买",
    "立即购买",
    "充值",
    "支付",
    "微信支付",
    "支付宝",
    "确认消耗",
    "确认购买",
    "直购",
    "元购",
    "抽1次",
    "抽5次",
    "抽10次",
    "十连",
    "开启1次",
    "开启5次",
    "开启10次",
    "删除账号",
    "注销",
    "解散",
    "解绑",
    "¥",
    "￥",
    "$",
)

# Dismiss texts that mutate account state (e.g. claiming rewards / sign-in) so reports flag baseline drift.
DEFAULT_MUTATING_DISMISS_KEYWORDS: Tuple[str, ...] = (
    "领取",
    "全部领取",
    "签到",
    "立即领取",
    "免费领",
    "收下",
)


def classify_dismiss_action(
    text: str,
    mutating_keywords: Sequence[str] = (),
) -> str:
    """Classify a popup dismiss label as 'state_mutating' or 'safe_close'."""
    norm = str(text or "").replace(" ", "").lower()
    if not norm:
        return "safe_close"
    kws = list(DEFAULT_MUTATING_DISMISS_KEYWORDS) + [str(k).strip() for k in (mutating_keywords or ()) if str(k).strip()]
    for kw in kws:
        if kw and kw.replace(" ", "").lower() in norm:
            return "state_mutating"
    return "safe_close"


def check_tap_safety_on_raw_ocr(
    raw_ocr: Optional[Dict[str, Any]],
    norm_x: float,
    norm_y: float,
    *,
    forbidden_keywords: Sequence[str] = (),
    target_label: str = "",
    radius_x: int = 110,
    radius_y: int = 65,
) -> Optional[str]:
    """Hard safety gate for L2-B VLM self-heal taps.

    Inspects both `target_label` and all OCR lines whose bounding box lies near `(norm_x, norm_y)`
    (0..1000 normalized coords). Returns a human-readable block reason if any payment/spend/destructive
    keyword is hit, otherwise None (safe to tap).
    """
    kws = [
        str(k).strip()
        for k in list(DEFAULT_FORBIDDEN_HEAL_KEYWORDS) + list(forbidden_keywords or ())
        if str(k).strip()
    ]
    if not kws:
        return None

    def _hit_kw(text: str) -> Optional[str]:
        compact = str(text or "").replace(" ", "").lower()
        for kw in kws:
            if kw.replace(" ", "").lower() in compact:
                return kw
        return None

    lbl_hit = _hit_kw(target_label)
    if lbl_hit:
        return f"目标标签「{target_label}」命中高危词「{lbl_hit}」"

    if not isinstance(raw_ocr, dict):
        return None
    w = max(1.0, float(raw_ocr.get("width") or 1.0))
    h = max(1.0, float(raw_ocr.get("height") or 1.0))
    tx = float(norm_x)
    ty = float(norm_y)
    for ln in raw_ocr.get("lines") or []:
        if not isinstance(ln, dict):
            continue
        txt = str(ln.get("t") or "").strip()
        kw = _hit_kw(txt)
        if not kw:
            continue
        words = ln.get("words") or []
        if not words:
            continue
        bx1 = min(float(wd.get("x", 0)) for wd in words) * 1000.0 / w
        by1 = min(float(wd.get("y", 0)) for wd in words) * 1000.0 / h
        bx2 = max(float(wd.get("x", 0)) + float(wd.get("w", 0)) for wd in words) * 1000.0 / w
        by2 = max(float(wd.get("y", 0)) + float(wd.get("h", 0)) for wd in words) * 1000.0 / h
        if (bx1 - radius_x) <= tx <= (bx2 + radius_x) and (by1 - radius_y) <= ty <= (by2 + radius_y):
            return f"落点({int(tx)},{int(ty)})附近文案「{txt[:30]}」命中高危词「{kw}」"
    return None


class RecoveryError(RuntimeError):
    """Raised when a UI recipe or recovery step fails."""


@dataclass
class RecoveryBudget:
    """Hard circuit-breaker so L3 app restart never enters an infinite loop."""

    max_total_restarts: int = 2
    max_stage_restarts: int = 1
    total_restarts: int = 0
    stage_restarts: Dict[str, int] = field(default_factory=dict)

    def can_restart(self, stage_id: str) -> bool:
        if self.total_restarts >= self.max_total_restarts:
            return False
        if self.stage_restarts.get(stage_id, 0) >= self.max_stage_restarts:
            return False
        return True

    def consume_restart(self, stage_id: str) -> None:
        self.total_restarts += 1
        self.stage_restarts[stage_id] = self.stage_restarts.get(stage_id, 0) + 1


@dataclass
class RecoveryResult:
    recovered: bool
    level: str  # "ALREADY_OK" | "L1_POPUP" | "L2_BACK_HOME" | "L3_RESTART_APP" | "BLOCKED_TUTORIAL" | "EXHAUSTED"
    detail: str
    actions: List[str] = field(default_factory=list)
    last_img: Optional[Image.Image] = None
    missing_anchors: List[str] = field(default_factory=list)
    blocking_keyword: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "recovered": self.recovered,
            "level": self.level,
            "detail": self.detail,
            "actions": list(self.actions),
            "missing_anchors": list(self.missing_anchors),
            "blocking_keyword": self.blocking_keyword,
        }


def _frame_mad(img_a: Optional[Image.Image], img_b: Optional[Image.Image]) -> float:
    """Mean absolute pixel difference on a tiny 64x36 grayscale thumbnail (~1ms, zero extra deps)."""
    if img_a is None or img_b is None:
        return 255.0
    a = img_a.convert("L").resize((64, 36)).tobytes()
    b = img_b.convert("L").resize((64, 36)).tobytes()
    return sum(abs(x - y) for x, y in zip(a, b)) / float(len(a) or 1)


def compute_frame_dhash(img: Optional[Image.Image], hash_size: int = 8) -> str:
    """Fast perceptual difference hash (~1ms, pure Pillow) for black-box screen state tracking."""
    if img is None:
        return ""
    small = img.convert("L").resize((hash_size + 1, hash_size))
    px = list(small.getdata())
    bits = 0
    for row in range(hash_size):
        row_start = row * (hash_size + 1)
        for col in range(hash_size):
            bits = (bits << 1) | (1 if px[row_start + col] > px[row_start + col + 1] else 0)
    return f"{bits:0{hash_size * hash_size // 4}x}"


def build_blackbox_screen_signature(
    *,
    screen_name: str = "",
    package: str = "",
    img: Optional[Image.Image] = None,
    ocr_texts: Sequence[str] = (),
) -> str:
    """Build a compact pure-black-box screen state signature (zero Unity/internal hooks)."""
    parts: List[str] = []
    if package:
        parts.append(f"pkg:{package.strip().lower()}")
    if screen_name:
        parts.append(f"scr:{screen_name.strip().lower()}")
    cleaned = sorted({str(t).strip().lower() for t in (ocr_texts or ()) if len(str(t).strip()) >= 2})[:12]
    if cleaned:
        digest = hashlib.md5("|".join(cleaned).encode("utf-8")).hexdigest()[:10]
        parts.append(f"txt:{digest}")
    elif img is not None:
        parts.append(f"dh:{compute_frame_dhash(img)}")
    return "|".join(parts) or "unknown"


DEFAULT_LEGIT_WAIT_KEYWORDS: Tuple[str, ...] = (
    "加载中",
    "下载中",
    "更新中",
    "正在连接",
    "资源加载",
    "loading",
    "downloading",
    "connecting",
)


@dataclass
class StuckVerdict:
    is_stuck: bool
    kind: str  # "OK" | "LEGIT_WAIT" | "SAME_SCREEN_STUCK" | "OSCILLATION_LOOP"
    detail: str
    unique_states: int = 0
    window_size: int = 0
    elapsed_sec: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_stuck": self.is_stuck,
            "kind": self.kind,
            "detail": self.detail,
            "unique_states": self.unique_states,
            "window_size": self.window_size,
            "elapsed_sec": round(self.elapsed_sec, 1),
        }


class StuckOscillationDetector:
    """Pure black-box stuck & low-cardinality oscillation detector (`A -> B -> A -> B`).

    Distinguishes:
      - Legitimate loading/download screens (grace period up to `max_legit_wait_sec`, default 45s)
      - Same-screen freeze (`same_limit` consecutive identical signatures)
      - Low-cardinality loop (`window_size` steps cycling within <= `max_unique_in_window` states)
    """

    def __init__(
        self,
        *,
        same_limit: int = 4,
        window_size: int = 6,
        max_unique_in_window: int = 3,
        max_legit_wait_sec: float = 45.0,
        legit_wait_keywords: Sequence[str] = DEFAULT_LEGIT_WAIT_KEYWORDS,
    ):
        self.same_limit = max(2, int(same_limit))
        self.window_size = max(4, int(window_size))
        self.max_unique_in_window = max(2, int(max_unique_in_window))
        self.max_legit_wait_sec = max(5.0, float(max_legit_wait_sec))
        self.legit_wait_keywords = tuple(str(k).strip().lower() for k in legit_wait_keywords if str(k).strip())
        self._history: Deque[Tuple[float, str]] = deque(maxlen=max(self.window_size, self.same_limit) + 2)
        self._same_since_ts: Optional[float] = None
        self._same_count: int = 0
        self._last_sig: str = ""

    def reset(self) -> None:
        self._history.clear()
        self._same_since_ts = None
        self._same_count = 0
        self._last_sig = ""

    def _has_legit_wait_signal(self, ocr_texts: Sequence[str], screen_name: str) -> bool:
        blob = (screen_name + " " + " ".join(str(t) for t in (ocr_texts or ()))).lower()
        return any(kw in blob for kw in self.legit_wait_keywords)

    def observe(
        self,
        signature: str,
        *,
        now: Optional[float] = None,
        ocr_texts: Sequence[str] = (),
        screen_name: str = "",
    ) -> StuckVerdict:
        ts = time.time() if now is None else float(now)
        sig = (signature or "unknown").strip()
        self._history.append((ts, sig))

        if sig == self._last_sig:
            self._same_count += 1
            if self._same_since_ts is None:
                self._same_since_ts = ts
        else:
            self._last_sig = sig
            self._same_count = 1
            self._same_since_ts = ts

        same_elapsed = max(0.0, ts - (self._same_since_ts or ts))
        recent = list(self._history)[-self.window_size :]
        uniq = len({s for _, s in recent})

        # 1. Consecutive identical state
        if self._same_count >= self.same_limit:
            if self._has_legit_wait_signal(ocr_texts, screen_name) and same_elapsed < self.max_legit_wait_sec:
                return StuckVerdict(
                    is_stuck=False,
                    kind="LEGIT_WAIT",
                    detail=f"检测到加载/下载态且等待 {same_elapsed:.1f}s < {self.max_legit_wait_sec:.0f}s，放行不误判卡死",
                    unique_states=uniq,
                    window_size=len(recent),
                    elapsed_sec=same_elapsed,
                )
            return StuckVerdict(
                is_stuck=True,
                kind="SAME_SCREEN_STUCK",
                detail=f"连续 {self._same_count} 步停留在同一状态（耗时 {same_elapsed:.1f}s），疑似卡死或无响应",
                unique_states=uniq,
                window_size=len(recent),
                elapsed_sec=same_elapsed,
            )

        # 2. Low-cardinality oscillation (e.g. A -> B -> A -> B -> A -> B)
        if len(recent) >= self.window_size and uniq <= self.max_unique_in_window:
            window_elapsed = max(0.0, recent[-1][0] - recent[0][0])
            return StuckVerdict(
                is_stuck=True,
                kind="OSCILLATION_LOOP",
                detail=f"最近 {len(recent)} 步仅在 {uniq} 个界面状态间反复震荡（低基数死循环），触发熔断",
                unique_states=uniq,
                window_size=len(recent),
                elapsed_sec=window_elapsed,
            )

        return StuckVerdict(
            is_stuck=False,
            kind="OK",
            detail="状态正常推进",
            unique_states=uniq,
            window_size=len(recent),
            elapsed_sec=same_elapsed,
        )


def detect_blocking_tutorial_from_raw(
    raw_ocr: Optional[Dict[str, Any]],
    blocking_keywords: Sequence[str],
) -> Optional[str]:
    """Check precomputed OCR result for forced-tutorial / blocking-overlay keywords."""
    keywords = [str(k).strip() for k in (blocking_keywords or ()) if str(k).strip()]
    if not keywords or not isinstance(raw_ocr, dict):
        return None
    full_text = "".join(
        str(line.get("t") or "") for line in (raw_ocr.get("lines") or []) if isinstance(line, dict)
    ).replace(" ", "")
    low = full_text.lower()
    for kw in keywords:
        if kw.replace(" ", "").lower() in low:
            return kw
    return None


def detect_blocking_tutorial(
    img: Image.Image,
    blocking_keywords: Sequence[str],
    *,
    ocr_engine: Any = None,
) -> Optional[str]:
    """Check if the current frame contains any forced-tutorial / blocking-overlay keyword."""
    keywords = [str(k).strip() for k in (blocking_keywords or ()) if str(k).strip()]
    if not keywords:
        return None
    ocr = ocr_engine or get_ocr_engine()
    raw = ocr.recognize_raw(img)
    return detect_blocking_tutorial_from_raw(raw, keywords)


def dismiss_popup_on_frame(
    driver: Any,
    img: Image.Image,
    *,
    dismiss_texts: Sequence[str] = (),
    dismiss_icons: Sequence[str] = (),
    blocking_keywords: Sequence[str] = (),
    ocr_engine: Any = None,
    raw_ocr: Optional[Dict[str, Any]] = None,
    icon_threshold: float = 0.78,
    wait_after: float = 0.45,
    icon_finder: Optional[Callable[..., Optional[IconMatch]]] = None,
) -> Optional[Tuple[str, Tuple[int, int]]]:
    """Single-frame popup dismissal: 0 extra screencaps, 0 redundant OCR/resizes.

    Checks in order on the provided `img`:
      1. Forced-tutorial guard (`blocking_keywords`) -> abort immediately (return None)
      2. Known dismiss texts (`dismiss_texts`) on `raw_ocr`
      3. Known dismiss icons (`dismiss_icons`) in one shared-buffer `find_any_icon` pass
    """
    texts = [str(t).strip() for t in (dismiss_texts or ()) if str(t).strip()]
    icons = [str(i).strip() for i in (dismiss_icons or ()) if str(i).strip()]
    need_ocr = bool(blocking_keywords or texts)

    ocr = None
    raw = raw_ocr
    if need_ocr:
        ocr = ocr_engine or get_ocr_engine()
        if raw is None:
            raw = ocr.recognize_raw(img)

    if blocking_keywords and detect_blocking_tutorial_from_raw(raw, blocking_keywords):
        return None

    if texts and ocr is not None:
        for txt in texts:
            m = ocr.find_text(img, txt, _precomputed_raw=raw, fallback_white_text=False)
            if m is not None:
                driver.tap_norm(m.cx, m.cy)
                if wait_after > 0:
                    time.sleep(wait_after)
                return f"文案「{txt}」", (m.cx, m.cy)

    if icons:
        hit: Optional[IconMatch] = None
        if icon_finder is not None:
            for ic in icons:
                try:
                    hit = icon_finder(img, ic, threshold=icon_threshold)
                except FileNotFoundError:
                    hit = None
                if hit is not None:
                    break
        else:
            hit = find_any_icon(img, icons, threshold=icon_threshold, ignore_missing=True)
        if hit is not None:
            driver.tap_norm(hit.cx, hit.cy)
            if wait_after > 0:
                time.sleep(wait_after)
            return f"图标「{hit.icon_name}」", (hit.cx, hit.cy)

    return None


def validate_ui_recipe(recipe: Dict[str, Any], path_label: str = "ui_recipe") -> Dict[str, Any]:
    """Validate a UI navigation recipe: zero absolute coordinates, safe UI-only actions."""
    errors: List[str] = []
    if not isinstance(recipe, dict):
        raise AssertionSchemaError([f"{path_label}: 配方顶层必须是 JSON 对象"])

    if recipe.get("target_anchor") is not None:
        validate_anchor_spec(recipe["target_anchor"], f"{path_label}.target_anchor", errors)
    if recipe.get("home_anchor") is not None:
        validate_anchor_spec(recipe["home_anchor"], f"{path_label}.home_anchor", errors)

    steps = recipe.get("steps")
    if not isinstance(steps, list) or not steps:
        errors.append(f"{path_label}.steps: 至少包含 1 个导航步骤")
    else:
        for idx, st in enumerate(steps):
            sp = f"{path_label}.steps[{idx}]"
            if not isinstance(st, dict):
                errors.append(f"{sp}: 必须是对象")
                continue
            action = str(st.get("action") or "").strip().lower()
            if action in FORBIDDEN_V2_ACTIONS or action not in ALLOWED_UI_RECIPE_ACTIONS:
                errors.append(
                    f"{sp}.action: UI 配方仅允许无坐标导航动作 {sorted(ALLOWED_UI_RECIPE_ACTIONS)}，禁止 {action!r}"
                )
            _find_forbidden_coords(st, sp, errors)

    if errors:
        raise AssertionSchemaError(errors)

    return {
        "name": str(recipe.get("name") or path_label),
        "step_count": len(steps or []),
        "has_target_anchor": bool(recipe.get("target_anchor")),
    }


def load_and_validate_ui_recipe(recipe_path: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    if not recipe_path.exists():
        raise FileNotFoundError(f"UI 前置配方不存在: {recipe_path}")
    data = json.loads(recipe_path.read_text(encoding="utf-8-sig"))
    meta = validate_ui_recipe(data, path_label=recipe_path.name)
    return data, meta


def wait_for_anchor(
    driver: Any,
    anchor: Dict[str, Any],
    *,
    timeout: Optional[float] = None,
    poll: float = 0.5,
    ocr_engine: Any = None,
    icon_finder: Callable[..., Optional[IconMatch]] = find_icon,
) -> Tuple[bool, List[AnchorHit], List[str], Image.Image, List[str]]:
    """Wait until `anchor` matches on a live frame (or timeout)."""
    _, _, default_timeout = _normalize_anchor_spec(anchor)
    eff_timeout = default_timeout if timeout is None else max(0.0, float(timeout))
    deadline = time.time() + eff_timeout
    first = True
    while True:
        img = driver.screencap(max_age_sec=0.35 if first else 0.0)
        first = False
        ok, hits, missing, preview = evaluate_anchor_on_image(
            img, anchor, ocr_engine=ocr_engine, icon_finder=icon_finder
        )
        if ok or time.time() >= deadline:
            return ok, hits, missing, img, preview
        time.sleep(poll)


def execute_ui_recipe(
    driver: Any,
    recipe_path: Path,
    *,
    popup_healer: Optional[Callable[[str], Optional[str]]] = None,
    dismiss_icons: Sequence[str] = (),
    dismiss_texts: Sequence[str] = (),
    blocking_keywords: Sequence[str] = (),
    fast_clear_popups: Optional[bool] = None,
    max_pre_clears: int = 3,
    ocr_engine: Any = None,
    icon_finder: Callable[..., Optional[IconMatch]] = find_icon,
    tap_text_fn: Callable[..., Any] = ocr_tap_text,
    wait_text_fn: Callable[..., Any] = ocr_wait_text,
    tap_icon_fn: Callable[..., Any] = img_tap_icon,
    wait_icon_fn: Callable[..., Any] = img_wait_icon,
) -> Tuple[bool, str]:
    """Execute a zero-coordinate UI precondition recipe.

    When `fast_clear_popups` is active (default True unless disabled in recipe JSON) and
    `dismiss_icons`/`dismiss_texts` are provided, if step 1's target is obscured on the
    initial frame, known popups are dismissed immediately on that same frame instead of
    waiting for step 1's full 5s timeout first.

    Returns (already_at_target, log_summary).
    """
    recipe, _ = load_and_validate_ui_recipe(recipe_path)
    rname = str(recipe.get("name") or recipe_path.stem)
    target_anchor = recipe.get("target_anchor")
    first_frame: Optional[Image.Image] = None

    # Fast-path: if already on target screen, skip immediately (0 extra clicks)
    if isinstance(target_anchor, dict) and target_anchor:
        ok, _, _, first_frame, _ = wait_for_anchor(
            driver, target_anchor, timeout=0.0, ocr_engine=ocr_engine, icon_finder=icon_finder
        )
        if ok:
            return True, f"已在目标界面，跳过配方 '{rname}'"

    executed: List[str] = []
    steps = recipe.get("steps") or []
    use_fast_clear = (
        bool(recipe.get("fast_clear_popups", True))
        if fast_clear_popups is None
        else bool(fast_clear_popups)
    )
    if use_fast_clear and steps and (dismiss_icons or dismiss_texts):
        step1 = steps[0]
        s1_act = str(step1.get("action") or "").strip().lower()
        s1_text = str(step1.get("text") or "").strip() if s1_act == "tap_text" else ""
        s1_icon = str(step1.get("icon") or "").strip() if s1_act == "tap_icon" else ""
        if s1_text or s1_icon:
            ocr = ocr_engine or get_ocr_engine()
            custom_icon_finder = None if icon_finder is find_icon else icon_finder
            frame = first_frame
            for _ in range(max(0, max_pre_clears)):
                if frame is None:
                    frame = driver.screencap(max_age_sec=0.35)
                raw_ocr = ocr.recognize_raw(frame)
                if detect_blocking_tutorial_from_raw(raw_ocr, blocking_keywords):
                    break
                if s1_text and ocr.find_text(frame, s1_text, _precomputed_raw=raw_ocr, fallback_white_text=False) is not None:
                    break
                if s1_icon:
                    try:
                        if icon_finder(frame, s1_icon, threshold=float(step1.get("threshold", 0.78))) is not None:
                            break
                    except FileNotFoundError:
                        pass
                cleared = dismiss_popup_on_frame(
                    driver,
                    frame,
                    dismiss_texts=dismiss_texts,
                    dismiss_icons=dismiss_icons,
                    blocking_keywords=blocking_keywords,
                    ocr_engine=ocr,
                    raw_ocr=raw_ocr,
                    icon_finder=custom_icon_finder,
                )
                if not cleared:
                    break
                label, pos = cleared
                executed.append(f"fast_clear({label}@{pos[0]},{pos[1]})")
                frame = None

    for idx, st in enumerate(steps, start=1):
        action = str(st.get("action") or "").strip().lower()
        wait_sec = float(st.get("wait", 1.0))
        timeout_sec = float(st.get("timeout", 5.0))

        if action == "tap_text":
            txt = str(st.get("text") or "")
            near = st.get("near")
            try:
                tap_text_fn(
                    driver,
                    txt,
                    timeout=timeout_sec,
                    wait_after=wait_sec,
                    near=str(near) if near else None,
                    exact=bool(st.get("exact", False)),
                )
            except LookupError:
                if popup_healer is not None and popup_healer(txt):
                    try:
                        tap_text_fn(
                            driver,
                            txt,
                            timeout=timeout_sec,
                            wait_after=wait_sec,
                            near=str(near) if near else None,
                            exact=bool(st.get("exact", False)),
                        )
                    except LookupError:
                        raise RecoveryError(f"UI 配方 '{rname}' 第 {idx} 步关弹窗重试后仍未找到文字 '{txt}'")
                else:
                    raise RecoveryError(f"UI 配方 '{rname}' 第 {idx} 步未找到文字 '{txt}'")
            executed.append(f"tap_text('{txt}')")

        elif action == "tap_icon":
            icon = str(st.get("icon") or "")
            thr = float(st.get("threshold", 0.78))
            try:
                tap_icon_fn(driver, icon, timeout=timeout_sec, wait_after=wait_sec, threshold=thr)
            except LookupError:
                if popup_healer is not None and popup_healer(f"图标:{icon}"):
                    try:
                        tap_icon_fn(driver, icon, timeout=timeout_sec, wait_after=wait_sec, threshold=thr)
                    except LookupError:
                        raise RecoveryError(f"UI 配方 '{rname}' 第 {idx} 步关弹窗重试后仍未找到图标 '{icon}'")
                else:
                    raise RecoveryError(f"UI 配方 '{rname}' 第 {idx} 步未找到图标 '{icon}'")
            executed.append(f"tap_icon('{icon}')")

        elif action == "wait_text":
            txt = str(st.get("text") or "")
            m = wait_text_fn(driver, txt, timeout=timeout_sec)
            if m is None:
                raise RecoveryError(f"UI 配方 '{rname}' 第 {idx} 步等待文字超时 '{txt}'")
            if wait_sec > 0:
                time.sleep(wait_sec)
            executed.append(f"wait_text('{txt}')")

        elif action == "wait_icon":
            icon = str(st.get("icon") or "")
            m = wait_icon_fn(driver, icon, timeout=timeout_sec, threshold=float(st.get("threshold", 0.78)))
            if m is None:
                raise RecoveryError(f"UI 配方 '{rname}' 第 {idx} 步等待图标超时 '{icon}'")
            if wait_sec > 0:
                time.sleep(wait_sec)
            executed.append(f"wait_icon('{icon}')")

        elif action == "back":
            driver.press_back()
            if wait_sec > 0:
                time.sleep(wait_sec)
            executed.append("back")

        elif action == "wait":
            if wait_sec > 0:
                time.sleep(wait_sec)
            executed.append(f"wait({wait_sec}s)")

    if isinstance(target_anchor, dict) and target_anchor:
        ok, _, missing, _, _ = wait_for_anchor(
            driver, target_anchor, ocr_engine=ocr_engine, icon_finder=icon_finder
        )
        if not ok:
            raise RecoveryError(f"UI 配方 '{rname}' 执行完毕但未命中目标锚点: {missing}")

    return False, f"执行配方 '{rname}' 完成 ({' -> '.join(executed)})"


def _run_recipe_chain(
    driver: Any,
    recipe_paths: Sequence[Path],
    *,
    popup_healer: Optional[Callable[[str], Optional[str]]] = None,
    ocr_engine: Any = None,
    icon_finder: Callable[..., Optional[IconMatch]] = find_icon,
    tap_text_fn: Callable[..., Any] = ocr_tap_text,
    wait_text_fn: Callable[..., Any] = ocr_wait_text,
    tap_icon_fn: Callable[..., Any] = img_tap_icon,
    wait_icon_fn: Callable[..., Any] = img_wait_icon,
) -> List[str]:
    notes: List[str] = []
    for rp in recipe_paths:
        _, note = execute_ui_recipe(
            driver,
            rp,
            popup_healer=popup_healer,
            ocr_engine=ocr_engine,
            icon_finder=icon_finder,
            tap_text_fn=tap_text_fn,
            wait_text_fn=wait_text_fn,
            tap_icon_fn=tap_icon_fn,
            wait_icon_fn=wait_icon_fn,
        )
        notes.append(note)
    return notes


def recover_to_target(
    driver: Any,
    *,
    stage_id: str,
    target_desc: str,
    target_anchor: Optional[Dict[str, Any]] = None,
    home_anchor: Optional[Dict[str, Any]] = None,
    package: str = "",
    entry_recipes: Sequence[Path] = (),
    budget: Optional[RecoveryBudget] = None,
    popup_healer: Optional[Callable[[str], Optional[str]]] = None,
    blocking_keywords: Sequence[str] = (),
    max_popup_attempts: int = 2,
    max_back_attempts: int = 3,
    back_wait_sec: float = 0.8,
    restart_wait_sec: float = 5.0,
    stuck_mad_threshold: float = 1.5,
    ocr_engine: Any = None,
    icon_finder: Callable[..., Optional[IconMatch]] = find_icon,
    tap_text_fn: Callable[..., Any] = ocr_tap_text,
    wait_text_fn: Callable[..., Any] = ocr_wait_text,
    tap_icon_fn: Callable[..., Any] = img_tap_icon,
    wait_icon_fn: Callable[..., Any] = img_wait_icon,
) -> RecoveryResult:
    """Bounded 3-level fallback recovery with forced-tutorial fail-fast:
      L1: Dismiss unexpected popups (calls `popup_healer` which captures screenshot + logs P2)
      Fail-Fast: If forced-tutorial keywords remain after L1 (or during L2/L3), stop immediately as
                 `BLOCKED_TUTORIAL` instead of blindly clicking or pointlessly restarting the App.
      L2: Back to known screen (`home_anchor` or `target_anchor`) -> re-run `entry_recipes`
          (short-circuits remaining BACKs if 2 consecutive BACKs leave the frame unchanged)
      L3: Restart App (guarded by `RecoveryBudget`) -> wait `home_anchor` -> re-run `entry_recipes`
    """
    actions: List[str] = []
    eff_budget = budget if budget is not None else RecoveryBudget()
    last_img: Optional[Image.Image] = None
    last_missing: List[str] = []

    def _check_target(timeout_sec: float = 0.0) -> bool:
        nonlocal last_img, last_missing
        if not target_anchor:
            return False
        ok, _, missing, img, _ = wait_for_anchor(
            driver, target_anchor, timeout=timeout_sec, ocr_engine=ocr_engine, icon_finder=icon_finder
        )
        last_img = img
        last_missing = missing
        return ok

    def _check_home(timeout_sec: float = 0.0) -> bool:
        nonlocal last_img
        if not home_anchor:
            return False
        ok, _, _, img, _ = wait_for_anchor(
            driver, home_anchor, timeout=timeout_sec, ocr_engine=ocr_engine, icon_finder=icon_finder
        )
        last_img = img
        return ok

    def _check_blocking_tutorial(img: Optional[Image.Image], phase: str) -> Optional[RecoveryResult]:
        nonlocal last_img
        if not blocking_keywords:
            return None
        frame = img if img is not None else driver.screencap(max_age_sec=0.0)
        last_img = frame
        hit = detect_blocking_tutorial(frame, blocking_keywords, ocr_engine=ocr_engine)
        if not hit:
            return None
        actions.append(f"{phase}_BLOCKED_TUTORIAL: 命中强引导特征「{hit}」，快速失败")
        return RecoveryResult(
            recovered=False,
            level="BLOCKED_TUTORIAL",
            detail=f"检测到强引导/遮罩阻塞（命中「{hit}」），已停止重试与重启，请清理账号引导或还原测试快照",
            actions=actions,
            last_img=frame,
            missing_anchors=last_missing,
            blocking_keyword=hit,
        )

    # L1: Dismiss popups (up to max_popup_attempts)
    if popup_healer is not None:
        for i in range(max(0, max_popup_attempts)):
            note = popup_healer(target_desc)
            if not note:
                break
            actions.append(f"L1#{i + 1}: {note}")
            if target_anchor:
                if _check_target(timeout_sec=0.5):
                    return RecoveryResult(
                        recovered=True,
                        level="L1_POPUP",
                        detail=f"L1 关弹窗后命中目标锚点 ({note})",
                        actions=actions,
                        last_img=last_img,
                    )
            else:
                # Caller has no explicit target_anchor (step-level tap failure): let caller retry tap after dismissing popup
                return RecoveryResult(
                    recovered=True,
                    level="L1_POPUP",
                    detail=f"L1 关弹窗完成，交由调用方重试 ({note})",
                    actions=actions,
                    last_img=last_img,
                )

    # Fail-fast before L2/L3 if a forced tutorial / blocking overlay is on screen
    tut_res = _check_blocking_tutorial(last_img, "L1")
    if tut_res is not None:
        return tut_res

    # L2: Return to known screen via BACK, then re-enter via entry_recipes
    unchanged_backs = 0
    for i in range(max(0, max_back_attempts)):
        before_back_img = last_img if last_img is not None else driver.screencap(max_age_sec=0.3)
        driver.press_back()
        if back_wait_sec > 0:
            time.sleep(back_wait_sec)
        actions.append(f"L2#{i + 1}: BACK")

        if target_anchor and _check_target(timeout_sec=0.0):
            return RecoveryResult(
                recovered=True,
                level="L2_BACK_HOME",
                detail=f"L2 返回第 {i + 1} 次直接回到目标锚点",
                actions=actions,
                last_img=last_img,
            )

        if home_anchor and _check_home(timeout_sec=0.0):
            actions.append(f"L2#{i + 1}: 命中已知主城锚点")
            if entry_recipes:
                try:
                    r_notes = _run_recipe_chain(
                        driver,
                        entry_recipes,
                        popup_healer=popup_healer,
                        ocr_engine=ocr_engine,
                        icon_finder=icon_finder,
                        tap_text_fn=tap_text_fn,
                        wait_text_fn=wait_text_fn,
                        tap_icon_fn=tap_icon_fn,
                        wait_icon_fn=wait_icon_fn,
                    )
                    actions.extend(f"L2_REENTER: {n}" for n in r_notes)
                except RecoveryError as exc:
                    actions.append(f"L2_REENTER_FAIL: {exc}")
                    break
            if not target_anchor or _check_target(timeout_sec=1.0):
                return RecoveryResult(
                    recovered=True,
                    level="L2_BACK_HOME",
                    detail="L2 退回已知界面并重进配方成功",
                    actions=actions,
                    last_img=last_img,
                )
            break

        after_back_img = last_img if last_img is not None else driver.screencap(max_age_sec=0.0)
        last_img = after_back_img
        tut_l2 = _check_blocking_tutorial(after_back_img, f"L2#{i + 1}")
        if tut_l2 is not None:
            return tut_l2
        if _frame_mad(before_back_img, after_back_img) < stuck_mad_threshold:
            unchanged_backs += 1
            if unchanged_backs >= 2 and i + 1 < max_back_attempts:
                actions.append(f"L2_STUCK: 连续 {unchanged_backs} 次 BACK 画面无变化，提前结束 L2")
                break
        else:
            unchanged_backs = 0

    # L3: Restart App (bounded by circuit breaker)
    if package and eff_budget.can_restart(stage_id):
        eff_budget.consume_restart(stage_id)
        driver.restart_app(package, wait_sec=max(0.0, restart_wait_sec))
        actions.append(f"L3: 重启 App ({package})")

        # Dismiss any launch popup once before checking home_anchor
        if home_anchor and not _check_home(timeout_sec=1.0) and popup_healer is not None:
            for j in range(max(0, max_popup_attempts)):
                pnote = popup_healer("启动后主城")
                if not pnote:
                    break
                actions.append(f"L3_POPUP#{j + 1}: {pnote}")
                if _check_home(timeout_sec=0.5):
                    break

        home_ok = True if not home_anchor else _check_home(timeout_sec=2.0)
        if not home_ok:
            tut_l3 = _check_blocking_tutorial(last_img, "L3")
            if tut_l3 is not None:
                return tut_l3
        if home_ok:
            if entry_recipes:
                try:
                    r_notes = _run_recipe_chain(
                        driver,
                        entry_recipes,
                        popup_healer=popup_healer,
                        ocr_engine=ocr_engine,
                        icon_finder=icon_finder,
                        tap_text_fn=tap_text_fn,
                        wait_text_fn=wait_text_fn,
                        tap_icon_fn=tap_icon_fn,
                        wait_icon_fn=wait_icon_fn,
                    )
                    actions.extend(f"L3_REENTER: {n}" for n in r_notes)
                except RecoveryError as exc:
                    actions.append(f"L3_REENTER_FAIL: {exc}")
                    return RecoveryResult(
                        recovered=False,
                        level="EXHAUSTED",
                        detail=f"L3 重启 App 后重进配方失败: {exc}",
                        actions=actions,
                        last_img=last_img,
                        missing_anchors=last_missing,
                    )
            if not target_anchor or _check_target(timeout_sec=1.5):
                return RecoveryResult(
                    recovered=True,
                    level="L3_RESTART_APP",
                    detail="L3 重启 App 回到已知界面并重进成功",
                    actions=actions,
                    last_img=last_img,
                )
        else:
            actions.append("L3_HOME_MISSING: 重启后未命中主城锚点")
    elif package:
        actions.append(
            f"L3_SKIPPED: 已达重启熔断上限 (stage={eff_budget.stage_restarts.get(stage_id, 0)}/{eff_budget.max_stage_restarts}, "
            f"total={eff_budget.total_restarts}/{eff_budget.max_total_restarts})"
        )

    if last_img is None:
        last_img = driver.screencap(max_age_sec=0.0)
    return RecoveryResult(
        recovered=False,
        level="EXHAUSTED",
        detail=f"三级回退均未恢复至目标「{target_desc}」",
        actions=actions,
        last_img=last_img,
        missing_anchors=last_missing,
    )
