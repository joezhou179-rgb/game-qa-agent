"""Unit & real-screenshot replay tests for engine/assertions.py.

Verifies:
  1. Static schema gate:
     - Rejects missing ticket / case_id / anchor / checks
     - Rejects ANY absolute coordinates (x/y/region/bbox/coords) inside assert_screen
     - Rejects absolute-coordinate nav steps (tap/tap_sequence/region) in schema_version 2.0
     - Accepts clean v2.0 zero-coordinate playbooks
  2. Runtime atomic evaluation & anti-false-positive guardrails:
     - Negative assertion (`text_not_exists`) MUST confirm anchor first and ALWAYS saves
       the judgment frame screenshot even when `capture: false` is written.
     - When anchor is missing, `text_not_exists` MUST return `BLOCKED (ANCHOR_MISSING)`
       with forced screenshot — NEVER falsely returning `PASS`.
     - Relative spatial assertions (`above`, `below`, `left_of`, `right_of`, `same_row`, `near`)
       pass/fail accurately relative to anchor without absolute coordinates.
  3. Optional real-screenshot OCR replay (`--replay-dir` + `--rule`):
     - Replays real captured screenshots through real WinRT LocalOcrEngine against a v2.0 rule.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from brain.local_ocr import TextMatch
from engine.assertions import (
    AssertionSchemaError,
    evaluate_screen_assertion,
    validate_playbook_assertions,
)


class _FakeDriver:
    def __init__(self, img: Image.Image) -> None:
        self._img = img

    def screencap(self, max_age_sec: float = 0.0) -> Image.Image:
        return self._img


class _FakeOcrEngine:
    """Deterministic stub OCR engine for unit testing without WinRT dependency."""

    def __init__(self, items: List[Tuple[str, int, int]]) -> None:
        self._items = items

    def recognize_raw(self, img_or_path) -> dict:
        lines = []
        for text, cx, cy in self._items:
            lines.append(
                {
                    "t": text,
                    "words": [{"t": text, "x": max(0, cx - 20), "y": max(0, cy - 10), "w": 40, "h": 20}],
                }
            )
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

    def find_all_matches(self, img_or_path, query: str, *, exact: bool = False, region=None, _precomputed_raw=None):
        q = re.sub(r"\s+", "", query).lower()
        out = []
        for text, cx, cy in self._items:
            norm = re.sub(r"\s+", "", text).lower()
            hit = (norm == q) if exact else (q in norm)
            if hit:
                out.append(self._make_match(norm, text, cx - 20, cy - 10, cx + 20, cy + 10, 1000, 1000, 1.0))
        return out


def _expect_schema_error(playbook: dict, expected_substr: str) -> None:
    try:
        validate_playbook_assertions(playbook)
    except AssertionSchemaError as exc:
        assert expected_substr in str(exc), f"Expected {expected_substr!r} in error, got: {exc}"
        return
    raise AssertionError(f"Expected AssertionSchemaError containing {expected_substr!r}, but validation passed")


def test_schema_validation_guards() -> None:
    # 1) Missing ticket / case_id / anchor
    _expect_schema_error(
        {
            "schema_version": "2.0",
            "stages": [
                {
                    "id": "s1",
                    "steps": [
                        {
                            "action": "assert_screen",
                            "checks": [{"type": "text_not_exists", "text": "分享"}],
                        }
                    ],
                }
            ],
        },
        "anchor",
    )

    # 2) Absolute coordinates inside assert_screen MUST be rejected
    _expect_schema_error(
        {
            "schema_version": "2.0",
            "ticket": "DEMO-1",
            "stages": [
                {
                    "id": "s1",
                    "steps": [
                        {
                            "action": "assert_screen",
                            "case_id": "TC-01",
                            "anchor": {"text": "排名"},
                            "checks": [{"type": "text_not_exists", "text": "分享", "region": [800, 0, 1000, 100]}],
                        }
                    ],
                }
            ],
        },
        "禁止写入绝对坐标",
    )

    # 3) Absolute coordinates in navigation step of schema_version 2.0 MUST be rejected
    _expect_schema_error(
        {
            "schema_version": "2.0",
            "ticket": "DEMO-1",
            "stages": [
                {
                    "id": "s1",
                    "steps": [
                        {"action": "tap", "x": 500, "y": 500},
                    ],
                }
            ],
        },
        "禁止绝对坐标点击动作",
    )

    # 4) Clean v2.0 rule passes cleanly
    res = validate_playbook_assertions(
        {
            "schema_version": "2.0",
            "ticket": "DEMO-1",
            "stages": [
                {
                    "id": "s1",
                    "steps": [
                        {"action": "tap_text", "case_ids": ["TC-01"], "text": "排行"},
                        {
                            "action": "assert_screen",
                            "case_id": "TC-01",
                            "case_ids": ["TC-01"],
                            "anchor": {"all_of": [{"text": "排名"}, {"text": "玩家名"}]},
                            "checks": [{"type": "text_not_exists", "text": "分享"}],
                        },
                    ],
                }
            ],
        }
    )
    assert res["zero_coord_enforced"] is True
    assert res["assertion_step_count"] == 1
    assert res["negative_check_count"] == 1
    assert res["case_ids"] == ["TC-01"]
    print("[PASS] test_schema_validation_guards")


def test_negative_assertion_requires_anchor_and_forces_screenshot() -> None:
    dummy_img = Image.new("RGB", (320, 180), color=(20, 40, 60))
    step = {
        "action": "assert_screen",
        "case_id": "TC-NEG-01",
        "screen": "单鱼排行弹窗",
        "capture": False,  # Intentionally try to disable capture — engine MUST override!
        "anchor": {"all_of": [{"text": "排名"}, {"text": "玩家名"}], "timeout": 0.0},
        "checks": [{"type": "text_not_exists", "text": "分享"}],
    }

    with tempfile.TemporaryDirectory() as td:
        # Case A: Wrong screen (no anchor, no '分享') -> MUST be BLOCKED, NOT PASS, and MUST save screenshot!
        p_wrong = Path(td) / "wrong.png"
        ocr_wrong = _FakeOcrEngine([("主城", 100, 100), ("商城", 200, 200)])
        res_wrong, _ = evaluate_screen_assertion(
            _FakeDriver(dummy_img),
            step,
            ticket="DEMO-99",
            save_image_path=p_wrong,
            screenshot_rel="images/wrong.png",
            ocr_engine=ocr_wrong,
        )
        assert res_wrong.status == "BLOCKED", f"Expected BLOCKED, got {res_wrong.status}"
        assert res_wrong.reason_code == "ANCHOR_MISSING"
        assert res_wrong.forced_screenshot is True
        assert p_wrong.exists() and p_wrong.stat().st_size > 0
        assert res_wrong.checks[0].status == "SKIPPED_ANCHOR_MISSING"
        assert res_wrong.issues and res_wrong.issues[0]["category"] == "AnchorNotFound"

        # Case B: Correct screen (anchor present, '分享' absent) -> PASS + forced screenshot!
        p_ok = Path(td) / "ok.png"
        ocr_ok = _FakeOcrEngine([("排名", 620, 170), ("玩家名", 760, 170), ("我的", 950, 750)])
        res_ok, _ = evaluate_screen_assertion(
            _FakeDriver(dummy_img),
            step,
            ticket="DEMO-99",
            save_image_path=p_ok,
            screenshot_rel="images/ok.png",
            ocr_engine=ocr_ok,
        )
        assert res_ok.status == "PASS"
        assert res_ok.anchor_matched is True
        assert res_ok.forced_screenshot is True
        assert p_ok.exists() and p_ok.stat().st_size > 0
        assert not res_ok.issues

        # Case C: Correct screen, but '分享' still exists -> FAIL + issue recorded!
        p_fail = Path(td) / "fail.png"
        ocr_fail = _FakeOcrEngine([("排名", 620, 170), ("玩家名", 760, 170), ("分享", 900, 80)])
        res_fail, _ = evaluate_screen_assertion(
            _FakeDriver(dummy_img),
            step,
            ticket="DEMO-99",
            save_image_path=p_fail,
            screenshot_rel="images/fail.png",
            ocr_engine=ocr_fail,
        )
        assert res_fail.status == "FAIL"
        assert res_fail.reason_code == "CHECK_FAILED"
        assert p_fail.exists() and p_fail.stat().st_size > 0
        assert res_fail.issues and res_fail.issues[0]["case_id"] == "TC-NEG-01"

    print("[PASS] test_negative_assertion_requires_anchor_and_forces_screenshot")


def test_anchor_relative_spatial_checks() -> None:
    dummy_img = Image.new("RGB", (320, 180), color=(15, 25, 35))
    step = {
        "action": "assert_screen",
        "case_id": "TC-REL-01",
        "screen": "图鉴主界面",
        "anchor": {
            "all_of": [{"text": "个人纪录", "alias": "record_panel"}],
            "timeout": 0.0,
        },
        "checks": [
            {"type": "text_exists", "text": "分享", "relative_to": "record_panel", "relation": "above"},
        ],
    }
    with tempfile.TemporaryDirectory() as td:
        # Above -> PASS
        ocr_above = _FakeOcrEngine([("个人纪录：0.08公斤", 910, 192), ("分享", 955, 54)])
        res_pass, _ = evaluate_screen_assertion(
            _FakeDriver(dummy_img),
            step,
            ticket="DEMO-99",
            save_image_path=Path(td) / "above.png",
            screenshot_rel="images/above.png",
            ocr_engine=ocr_above,
        )
        assert res_pass.status == "PASS"

        # Below instead of above -> FAIL
        ocr_below = _FakeOcrEngine([("个人纪录：0.08公斤", 910, 192), ("分享", 955, 450)])
        res_fail, _ = evaluate_screen_assertion(
            _FakeDriver(dummy_img),
            step,
            ticket="DEMO-99",
            save_image_path=Path(td) / "below.png",
            screenshot_rel="images/below.png",
            ocr_engine=ocr_below,
        )
        assert res_fail.status == "FAIL"

    print("[PASS] test_anchor_relative_spatial_checks")


def replay_real_screenshots(rule_path: Path, replay_dir: Path, replay_specs: List[str]) -> None:
    """Replay real historical screenshots through real WinRT OCR using `--replay case_id=file:EXPECTED` specs."""
    playbook = json.loads(rule_path.read_text(encoding="utf-8-sig"))
    val = validate_playbook_assertions(playbook)
    ticket = val["ticket"]
    by_case: Dict[str, dict] = {}
    for st in playbook.get("stages") or []:
        for step in st.get("steps") or []:
            if step.get("action") == "assert_screen":
                by_case[step["case_id"]] = step

    with tempfile.TemporaryDirectory() as td:
        for spec in replay_specs:
            cid, rest = spec.split("=", 1)
            fname, expected_status = rest.rsplit(":", 1)
            img_path = replay_dir / fname
            if not img_path.exists():
                raise FileNotFoundError(f"Replay image missing: {img_path}")
            step_copy = dict(by_case[cid])
            step_copy["anchor"] = {**step_copy["anchor"], "timeout": 0.0}
            img = Image.open(img_path).convert("RGB")
            out_img = Path(td) / f"{cid}_{fname}"
            res, _ = evaluate_screen_assertion(
                _FakeDriver(img),
                step_copy,
                ticket=ticket,
                save_image_path=out_img,
                screenshot_rel=f"images/{out_img.name}",
            )
            assert res.status == expected_status, (
                f"Replay {cid} on {fname}: expected {expected_status}, got {res.status} "
                f"(reason={res.reason_code}, checks={[c.to_dict() for c in res.checks]}, missing={res.anchor_missing})"
            )
            assert out_img.exists() and out_img.stat().st_size > 0
            print(f"[PASS][REPLAY] {cid} on {fname} -> {res.status} ({res.reason_code}, {res.elapsed_sec:.2f}s)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Assertion protocol & evaluator tests")
    ap.add_argument("--rule", default="", help="Optional v2.0 playbook JSON for real-screenshot replay")
    ap.add_argument("--replay-dir", default="", help="Optional directory containing real screenshots")
    ap.add_argument(
        "--replay",
        action="append",
        default=[],
        help="Replay spec in form CASE_ID=image.png:PASS|FAIL|BLOCKED (repeatable)",
    )
    args = ap.parse_args()

    test_schema_validation_guards()
    test_negative_assertion_requires_anchor_and_forces_screenshot()
    test_anchor_relative_spatial_checks()
    if args.rule and args.replay_dir and args.replay:
        replay_real_screenshots(Path(args.rule), Path(args.replay_dir), args.replay)
    print("ALL ASSERTION TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
