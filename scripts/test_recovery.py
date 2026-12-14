"""Offline unit tests for Step 6 execution stability (`engine/recovery.py` + hooks + stage entry).

Verifies:
  1. UI precondition recipe (`ui_recipe`):
     - Rejects absolute coordinates or tap action in recipe JSON
     - Fast-skips (0 clicks) when device is already on `target_anchor`
     - Executes zero-coordinate nav steps when starting from home screen and confirms `target_anchor`
  2. 3-level fallback recovery (`recover_to_target`):
     - L1: Dismisses unexpected popup (records P2 issue) and hits `target_anchor` without BACK/restart
     - L2: Presses BACK to reach `home_anchor`, re-runs `entry_recipes`, hits `target_anchor` without restart
     - L3: Restarts App when L1 & L2 fail, waits `home_anchor`, re-runs `entry_recipes`, hits `target_anchor`
     - Circuit breaker: Refuses additional restarts once `RecoveryBudget` is exhausted and returns `EXHAUSTED`
  3. Stage `entry_anchor` schema validation rejects absolute coordinates.
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from brain.icon_matcher import IconMatch, find_any_icon
from brain.local_ocr import TextMatch
from engine.assertions import AssertionSchemaError, validate_playbook_assertions
from engine.recovery import (
    RecoveryBudget,
    dismiss_popup_on_frame,
    execute_ui_recipe,
    recover_to_target,
    validate_ui_recipe,
)


class _StateDriver:
    """Simulated multi-screen mobile device for deterministic recovery testing."""

    def __init__(self, initial_state: str, back_map: Dict[str, str]) -> None:
        self.state = initial_state
        self.back_map = dict(back_map)
        self.backs = 0
        self.restarts: List[str] = []
        self.tapped_texts: List[str] = []
        self.tapped_coords: List[Tuple[int, int]] = []
        self.tap_transitions: Dict[Tuple[str, int, int], str] = {}

    def screencap(self, max_age_sec: float = 0.0) -> Image.Image:
        return Image.new("RGB", (320, 180), color=(25, 35, 45))

    def tap_norm(self, x: int, y: int) -> Tuple[int, int]:
        pt = (int(x), int(y))
        self.tapped_coords.append(pt)
        key = (self.state, pt[0], pt[1])
        if key in self.tap_transitions:
            self.state = self.tap_transitions[key]
        return pt

    def press_back(self) -> None:
        self.backs += 1
        self.state = self.back_map.get(self.state, self.state)

    def restart_app(self, package: str, wait_sec: float = 0.0) -> None:
        self.restarts.append(package)
        self.state = "HOME"


class _StateOcr:
    """Returns screen text corresponding to driver's current simulated state."""

    def __init__(self, driver: _StateDriver, screens: Dict[str, List[Tuple[str, int, int]]]) -> None:
        self.driver = driver
        self.screens = screens

    def _items(self) -> List[Tuple[str, int, int]]:
        return self.screens.get(self.driver.state, [])

    def recognize_raw(self, _img) -> dict:
        lines = [
            {"t": txt, "words": [{"t": txt, "x": max(0, cx - 20), "y": max(0, cy - 10), "w": 40, "h": 20}]}
            for txt, cx, cy in self._items()
        ]
        return {"width": 1000, "height": 1000, "scale": 1.0, "angle": 0.0, "lines": lines}

    def _make_match(self, compact_t, raw_t, bx1, by1, bx2, by2, w, h, scale) -> TextMatch:
        x1, y1, x2, y2 = int(bx1), int(by1), int(bx2), int(by2)
        return TextMatch(
            text=compact_t,
            line_text=raw_t,
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            cx=(x1 + x2) // 2,
            cy=(y1 + y2) // 2,
            px_box=(x1, y1, x2, y2),
        )

    def find_all_matches(self, _img, query: str, *, exact: bool = False, region=None, _precomputed_raw=None):
        q = re.sub(r"\s+", "", query).lower()
        out = []
        for txt, cx, cy in self._items():
            norm = re.sub(r"\s+", "", txt).lower()
            if (norm == q) if exact else (q in norm):
                out.append(self._make_match(norm, txt, cx - 20, cy - 10, cx + 20, cy + 10, 1000, 1000, 1.0))
        return out

    def find_text(self, img, query: str, *, exact: bool = False, region=None, _precomputed_raw=None, **_kwargs):
        matches = self.find_all_matches(img, query, exact=exact, region=region, _precomputed_raw=_precomputed_raw)
        return matches[0] if matches else None


def _make_state_tap(driver: _StateDriver, transitions: Dict[Tuple[str, str], str]):
    def _tap_text(drv, query: str, **_kwargs):
        key = (drv.state, query)
        if key not in transitions:
            raise LookupError(f"Not found: {query} on {drv.state}")
        drv.tapped_texts.append(query)
        drv.state = transitions[key]
        return TextMatch(query, query, 100, 100, 140, 120, 120, 110, (100, 100, 140, 120))

    return _tap_text


def test_ui_recipe_validation_and_execution() -> None:
    # 1) Recipe with absolute coordinates MUST be rejected
    try:
        validate_ui_recipe({"name": "bad", "steps": [{"action": "tap", "x": 100, "y": 200}]})
        raise AssertionError("Expected AssertionSchemaError for tap in ui_recipe")
    except AssertionSchemaError as exc:
        assert "禁止" in str(exc)

    # 2) Stage entry_anchor with region MUST be rejected
    try:
        validate_playbook_assertions(
            {
                "schema_version": "2.0",
                "ticket": "DEMO-6",
                "stages": [
                    {
                        "id": "s1",
                        "entry_anchor": {"text": "图鉴", "region": [0, 0, 100, 100]},
                        "steps": [{"action": "back", "case_ids": [], "step_role": "teardown"}],
                    }
                ],
            }
        )
        raise AssertionError("Expected AssertionSchemaError for region in entry_anchor")
    except AssertionSchemaError as exc:
        assert "绝对坐标" in str(exc)

    screens = {
        "HOME": [("主城大厅", 100, 100), ("系统入口", 300, 300)],
        "TARGET": [("目标页标题", 200, 100), ("常规", 800, 800)],
    }
    recipe_obj = {
        "name": "进入目标页",
        "target_anchor": {"text": "目标页标题", "timeout": 0.0},
        "steps": [{"action": "tap_text", "text": "系统入口", "wait": 0.0}],
    }
    with tempfile.TemporaryDirectory() as td:
        rp = Path(td) / "enter_target.json"
        rp.write_text(json.dumps(recipe_obj, ensure_ascii=False), encoding="utf-8")

        # Case A: Already on TARGET -> 0 clicks, skipped!
        drv_a = _StateDriver("TARGET", {})
        already, note_a = execute_ui_recipe(
            drv_a,
            rp,
            ocr_engine=_StateOcr(drv_a, screens),
            tap_text_fn=_make_state_tap(drv_a, {("HOME", "系统入口"): "TARGET"}),
        )
        assert already is True and drv_a.tapped_texts == [] and "跳过" in note_a

        # Case B: Starting on HOME -> taps once and arrives at TARGET
        drv_b = _StateDriver("HOME", {})
        already_b, note_b = execute_ui_recipe(
            drv_b,
            rp,
            ocr_engine=_StateOcr(drv_b, screens),
            tap_text_fn=_make_state_tap(drv_b, {("HOME", "系统入口"): "TARGET"}),
        )
        assert already_b is False and drv_b.tapped_texts == ["系统入口"] and drv_b.state == "TARGET"

    print("[PASS] test_ui_recipe_validation_and_execution")


def test_three_level_recovery_order_and_circuit_breaker() -> None:
    screens = {
        "POPUP_ON_TARGET": [("知道了", 500, 700), ("广告弹窗", 500, 300)],
        "SUB_PAGE": [("某二级误入页", 400, 200)],
        "STUCK_CRASH": [("黑屏卡死", 500, 500)],
        "HOME": [("主城大厅", 100, 100), ("系统入口", 300, 300)],
        "TARGET": [("目标页标题", 200, 100), ("常规", 800, 800)],
    }
    target_anchor = {"text": "目标页标题", "timeout": 0.0}
    home_anchor = {"text": "主城大厅", "timeout": 0.0}

    with tempfile.TemporaryDirectory() as td:
        rp = Path(td) / "enter_target.json"
        rp.write_text(
            json.dumps(
                {
                    "name": "进入目标页",
                    "target_anchor": target_anchor,
                    "steps": [{"action": "tap_text", "text": "系统入口", "wait": 0.0}],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        # Level 1: Popup dismissal recovers immediately without BACK or restart
        drv1 = _StateDriver("POPUP_ON_TARGET", {"POPUP_ON_TARGET": "HOME"})
        p2_logged: List[str] = []

        def _healer1(_desc: str):
            if drv1.state == "POPUP_ON_TARGET":
                p2_logged.append("P2_POPUP")
                drv1.state = "TARGET"
                return "L2-A 弹窗自愈：点击「知道了」"
            return None

        r1 = recover_to_target(
            drv1,
            stage_id="st1",
            target_desc="目标页",
            target_anchor=target_anchor,
            home_anchor=home_anchor,
            package="com.demo.game",
            entry_recipes=[rp],
            popup_healer=_healer1,
            back_wait_sec=0.0,
            restart_wait_sec=0.0,
            ocr_engine=_StateOcr(drv1, screens),
            tap_text_fn=_make_state_tap(drv1, {("HOME", "系统入口"): "TARGET"}),
        )
        assert r1.recovered is True and r1.level == "L1_POPUP"
        assert p2_logged == ["P2_POPUP"] and drv1.backs == 0 and drv1.restarts == []

        # Level 2: No popup -> BACK to HOME -> re-run ui_recipe -> hits TARGET without restart
        drv2 = _StateDriver("SUB_PAGE", {"SUB_PAGE": "HOME"})
        r2 = recover_to_target(
            drv2,
            stage_id="st1",
            target_desc="目标页",
            target_anchor=target_anchor,
            home_anchor=home_anchor,
            package="com.demo.game",
            entry_recipes=[rp],
            popup_healer=lambda _d: None,
            back_wait_sec=0.0,
            restart_wait_sec=0.0,
            ocr_engine=_StateOcr(drv2, screens),
            tap_text_fn=_make_state_tap(drv2, {("HOME", "系统入口"): "TARGET"}),
        )
        assert r2.recovered is True and r2.level == "L2_BACK_HOME"
        assert drv2.backs == 1 and drv2.tapped_texts == ["系统入口"] and drv2.restarts == []

        # Level 3: Stuck screen where BACK does nothing -> Restart App -> HOME -> re-run ui_recipe -> TARGET
        budget = RecoveryBudget(max_total_restarts=2, max_stage_restarts=1)
        drv3 = _StateDriver("STUCK_CRASH", {"STUCK_CRASH": "STUCK_CRASH"})
        r3 = recover_to_target(
            drv3,
            stage_id="st1",
            target_desc="目标页",
            target_anchor=target_anchor,
            home_anchor=home_anchor,
            package="com.demo.game",
            entry_recipes=[rp],
            budget=budget,
            popup_healer=lambda _d: None,
            back_wait_sec=0.0,
            restart_wait_sec=0.0,
            ocr_engine=_StateOcr(drv3, screens),
            tap_text_fn=_make_state_tap(drv3, {("HOME", "系统入口"): "TARGET"}),
        )
        assert r3.recovered is True and r3.level == "L3_RESTART_APP"
        assert drv3.backs == 2 and any("L2_STUCK" in a for a in r3.actions)
        assert drv3.restarts == ["com.demo.game"] and drv3.state == "TARGET"

        # Circuit breaker: same stage `st1` already used its 1 restart -> MUST NOT restart again!
        drv4 = _StateDriver("STUCK_CRASH", {"STUCK_CRASH": "STUCK_CRASH"})
        r4 = recover_to_target(
            drv4,
            stage_id="st1",
            target_desc="目标页",
            target_anchor=target_anchor,
            home_anchor=home_anchor,
            package="com.demo.game",
            entry_recipes=[rp],
            budget=budget,
            popup_healer=lambda _d: None,
            back_wait_sec=0.0,
            restart_wait_sec=0.0,
            ocr_engine=_StateOcr(drv4, screens),
            tap_text_fn=_make_state_tap(drv4, {("HOME", "系统入口"): "TARGET"}),
        )
        assert r4.recovered is False and r4.level == "EXHAUSTED"
        assert drv4.restarts == [], "Circuit breaker failed to block second restart in same stage!"
        assert any("L3_SKIPPED" in a for a in r4.actions)

    print("[PASS] test_three_level_recovery_order_and_circuit_breaker")


def test_forced_tutorial_fail_fast() -> None:
    screens = {
        "FORCED_TUTORIAL": [("水族馆大赛", 500, 300), ("选择对手", 500, 700)],
        "HOME": [("主城大厅", 100, 100), ("系统入口", 300, 300)],
        "TARGET": [("目标页标题", 200, 100)],
    }
    target_anchor = {"text": "目标页标题", "timeout": 0.0}
    home_anchor = {"text": "主城大厅", "timeout": 0.0}

    drv = _StateDriver("FORCED_TUTORIAL", {"FORCED_TUTORIAL": "FORCED_TUTORIAL"})
    res = recover_to_target(
        drv,
        stage_id="st1",
        target_desc="目标页",
        target_anchor=target_anchor,
        home_anchor=home_anchor,
        package="com.demo.game",
        popup_healer=lambda _d: None,
        blocking_keywords=["新手引导", "水族馆大赛"],
        back_wait_sec=0.0,
        restart_wait_sec=0.0,
        ocr_engine=_StateOcr(drv, screens),
    )
    assert res.recovered is False
    assert res.level == "BLOCKED_TUTORIAL"
    assert res.blocking_keyword == "水族馆大赛"
    assert drv.backs == 0, f"Forced tutorial should fail fast before BACK, got backs={drv.backs}"
    assert drv.restarts == [], f"Forced tutorial should fail fast before restart, got restarts={drv.restarts}"
    assert res.last_img is not None
    print("[PASS] test_forced_tutorial_fail_fast")


def test_single_frame_popup_clear_and_ui_recipe_fast_clear() -> None:
    screens = {
        "LOBBY_POPUP": [("广告拍脸", 500, 300), ("知道了", 500, 720)],
        "TUTORIAL_POPUP": [("新手引导", 500, 200), ("知道了", 500, 720)],
        "HOME": [("主城大厅", 100, 100), ("系统入口", 300, 300)],
        "TARGET": [("目标页标题", 200, 100)],
    }

    # 1) dismiss_popup_on_frame clears known dismiss_text in 1 pass
    drv1 = _StateDriver("LOBBY_POPUP", {})
    drv1.tap_transitions[("LOBBY_POPUP", 500, 720)] = "HOME"
    ocr1 = _StateOcr(drv1, screens)
    img1 = drv1.screencap()
    hit1 = dismiss_popup_on_frame(
        drv1,
        img1,
        dismiss_texts=["知道了"],
        blocking_keywords=["新手引导"],
        ocr_engine=ocr1,
        wait_after=0.0,
    )
    assert hit1 is not None and hit1[0] == "文案「知道了」" and hit1[1] == (500, 720)
    assert drv1.state == "HOME"

    # 2) blocking_keywords guard stops dismiss_popup_on_frame from tapping even if dismiss_text exists
    drv2 = _StateDriver("TUTORIAL_POPUP", {})
    ocr2 = _StateOcr(drv2, screens)
    hit2 = dismiss_popup_on_frame(
        drv2,
        drv2.screencap(),
        dismiss_texts=["知道了"],
        blocking_keywords=["新手引导"],
        ocr_engine=ocr2,
        wait_after=0.0,
    )
    assert hit2 is None and drv2.tapped_coords == []

    # 3) execute_ui_recipe frame-0 fast pre-clear dismisses lobby popup BEFORE step 1 timeout
    recipe_obj = {
        "name": "进入目标页",
        "target_anchor": {"text": "目标页标题", "timeout": 0.0},
        "steps": [{"action": "tap_text", "text": "系统入口", "wait": 0.0}],
    }
    with tempfile.TemporaryDirectory() as td:
        rp = Path(td) / "enter_target.json"
        rp.write_text(json.dumps(recipe_obj, ensure_ascii=False), encoding="utf-8")

        drv3 = _StateDriver("LOBBY_POPUP", {})
        drv3.tap_transitions[("LOBBY_POPUP", 500, 720)] = "HOME"
        healer_called = []
        already, note = execute_ui_recipe(
            drv3,
            rp,
            popup_healer=lambda d: healer_called.append(d) or None,
            dismiss_texts=["知道了"],
            blocking_keywords=["新手引导"],
            ocr_engine=_StateOcr(drv3, screens),
            tap_text_fn=_make_state_tap(drv3, {("HOME", "系统入口"): "TARGET"}),
        )
        assert already is False and drv3.state == "TARGET"
        assert healer_called == [], f"Expected fast pre-clear without slow healer fallback, got {healer_called}"
        assert "fast_clear" in note and "tap_text('系统入口')" in note

    # 4) find_any_icon handles downscaled scrcpy frames via img.info['physical_size']
    from PIL import ImageDraw

    full = Image.new("RGB", (2400, 1080), color=(20, 40, 80))
    draw = ImageDraw.Draw(full)
    draw.rectangle([1940, 90, 2036, 150], fill=(180, 255, 60))
    draw.rectangle([1965, 112, 2015, 128], fill=(30, 35, 50))
    with tempfile.TemporaryDirectory() as td:
        tpl_path = Path(td) / "demo_close.png"
        full.crop((1940, 90, 2036, 150)).save(tpl_path)

        scaled = full.resize((1280, 576), Image.Resampling.BILINEAR)
        scaled.info["physical_size"] = (2400, 1080)
        m = find_any_icon(scaled, ["missing_icon", "demo_close"], threshold=0.80, icon_dir=Path(td))
        assert m is not None and m.icon_name == "demo_close", f"Expected demo_close on scaled frame, got {m}"
        assert abs(m.cx - 828) <= 8 and abs(m.cy - 111) <= 8, f"Unexpected scaled coords: {m}"

    print("[PASS] test_single_frame_popup_clear_and_ui_recipe_fast_clear")


if __name__ == "__main__":
    test_ui_recipe_validation_and_execution()
    test_three_level_recovery_order_and_circuit_breaker()
    test_forced_tutorial_fail_fast()
    test_single_frame_popup_clear_and_ui_recipe_fast_clear()
    print("\nALL RECOVERY STABILITY TESTS PASSED!")
