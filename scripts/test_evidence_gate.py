"""Regression tests for Step 5: PASS-requires-evidence gate, code-computed coverage,
per-step case_ids validation, and non-silent P2 self-heal popup logging with screenshot.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import build_report as br
from brain.local_ocr import TextMatch
from engine.assertions import AssertionSchemaError, validate_playbook_assertions
from engine.playbook_runner import _try_self_heal_popup


def test_v2_requires_case_ids_on_every_step() -> None:
    # 1) Missing case_ids on navigation step -> MUST fail validation
    bad_missing = {
        "schema_version": "2.0",
        "ticket": "DEMO-5",
        "stages": [
            {
                "id": "s1",
                "steps": [
                    {"action": "tap_text", "text": "打开"},
                ],
            }
        ],
    }
    try:
        validate_playbook_assertions(bad_missing)
        raise AssertionError("Expected AssertionSchemaError for missing case_ids")
    except AssertionSchemaError as exc:
        assert "case_ids" in str(exc)

    # 2) Empty case_ids without step_role -> MUST fail validation
    bad_empty = {
        "schema_version": "2.0",
        "ticket": "DEMO-5",
        "stages": [
            {
                "id": "s1",
                "steps": [
                    {"action": "back", "case_ids": []},
                ],
            }
        ],
    }
    try:
        validate_playbook_assertions(bad_empty)
        raise AssertionError("Expected AssertionSchemaError for empty case_ids without step_role")
    except AssertionSchemaError as exc:
        assert "step_role" in str(exc)

    # 3) Explicit case_ids on business steps + explicit step_role on teardown -> PASS
    good = {
        "schema_version": "2.0",
        "ticket": "DEMO-5",
        "stages": [
            {
                "id": "s1",
                "steps": [
                    {"action": "tap_text", "case_ids": ["TC-01"], "text": "打开"},
                    {"action": "back", "case_ids": [], "step_role": "teardown"},
                ],
            }
        ],
    }
    val = validate_playbook_assertions(good)
    assert val["case_ids_enforced"] is True
    assert val["step_case_ids"] == ["TC-01"]
    print("[PASS] test_v2_requires_case_ids_on_every_step")


def test_pass_evidence_gate_and_code_coverage() -> None:
    expected_cases = [
        {"id": "TC-01", "module": "图鉴", "title": "断言通过用例"},
        {"id": "TC-02", "module": "领奖", "title": "数值差值通过用例"},
        {"id": "TC-03", "module": "保存", "title": "落盘校验通过用例"},
        {"id": "TC-04", "module": "分享", "title": "单步Logcat零报错通过用例"},
        {"id": "TC-05", "module": "弹窗", "title": "无确定证据却被模型判PASS的用例"},
        {"id": "TC-06", "module": "边界", "title": "未测用例"},
    ]

    existing_summary = {
        "steps": [
            {"step": 1, "case_ids": ["TC-01"], "raw_rel": "images/step_01_raw.png"},
            {"step": 2, "case_ids": ["TC-02"], "raw_rel": "images/step_02_raw.png"},
            {"step": 3, "case_ids": ["TC-03"], "raw_rel": "images/step_03_raw.png"},
            {"step": 4, "case_ids": ["TC-04"], "raw_rel": "images/step_04_raw.png"},
            {"step": 5, "case_ids": ["TC-05"], "raw_rel": "images/step_05_raw.png"},
        ],
        "assertion_results": [
            {"case_id": "TC-01", "case_ids": ["TC-01"], "status": "PASS", "screen": "主界面", "screenshot_rel": "images/step_01_raw.png"},
        ],
        "evidence_records": [
            {"case_id": "TC-04", "type": "logcat_clean", "passed": True, "detail": "本步窗口 Logcat 0 报错"},
        ],
    }
    evidence_items = [
        {
            "file": "evidence_extra.json",
            "type": "json",
            "content": json.dumps(
                {
                    "evidence_records": [
                        {"case_id": "TC-02", "type": "numeric_diff", "passed": True, "detail": "gem +1500"},
                        {"case_id": "TC-03", "type": "persistence", "passed": True, "detail": "相册新增 1 张原图"},
                        # Unrelated / failed record must NOT grant PASS to TC-05
                        {"case_id": "TC-05", "type": "numeric_diff", "passed": False, "detail": "差值不匹配"},
                    ]
                },
                ensure_ascii=False,
            ),
        },
        # Global clean logcat text MUST NOT grant PASS to TC-05!
        {"file": "logcat.txt", "type": "logcat", "matched_errors": 0, "preview": "no errors"},
    ]
    audit_summary = {
        "total_steps": 5,
        "total_images": 5,
        "images_with_issues": 0,
        "records": [
            {
                "index": i,
                "screen_name": f"画面{i}",
                "has_screenshot": True,
                "filename": f"step_{i:02d}_raw.png",
                "file_uri": f"file:///tmp/step_{i:02d}_raw.png",
                "passed": True,
                "issues": [],
            }
            for i in range(1, 6)
        ],
    }

    # Model hallucinates verdict=PASS, marks TC-05 PASS based only on prose, and fabricates coverage=100%
    mock_report = {
        "verdict": "PASS",
        "verdict_reason": "全部看起来正常",
        "coverage": {"execution_coverage_pct": 100.0, "calculated_by": "llm"},
        "bugs": [],
        "case_results": [
            {"case_id": "TC-01", "module": "图鉴", "title": "c1", "status": "PASS", "evidence_summary": "ok", "screenshot_files": ["step_01_raw.png"]},
            {"case_id": "TC-02", "module": "领奖", "title": "c2", "status": "PASS", "evidence_summary": "ok", "screenshot_files": ["step_02_raw.png"]},
            {"case_id": "TC-03", "module": "保存", "title": "c3", "status": "PASS", "evidence_summary": "ok", "screenshot_files": ["step_03_raw.png"]},
            {"case_id": "TC-04", "module": "分享", "title": "c4", "status": "PASS", "evidence_summary": "ok", "screenshot_files": ["step_04_raw.png"]},
            {"case_id": "TC-05", "module": "弹窗", "title": "c5", "status": "PASS", "evidence_summary": "截图看起来没问题且全局日志无报错", "screenshot_files": ["step_05_raw.png"]},
            {"case_id": "TC-06", "module": "边界", "title": "c6", "status": "NOT_TESTED", "evidence_summary": "未执行", "screenshot_files": []},
        ],
    }

    finalized = br.verify_and_finalize_report(
        mock_report,
        expected_cases,
        audit_summary,
        existing_summary=existing_summary,
        evidence_items=evidence_items,
    )

    by_id = {c["case_id"]: c for c in finalized["case_results"]}
    assert by_id["TC-01"]["status"] == "PASS" and by_id["TC-01"]["evidence_types"] == ["assertion"]
    assert by_id["TC-02"]["status"] == "PASS" and by_id["TC-02"]["evidence_types"] == ["numeric_diff"]
    assert by_id["TC-03"]["status"] == "PASS" and by_id["TC-03"]["evidence_types"] == ["persistence"]
    assert by_id["TC-04"]["status"] == "PASS" and by_id["TC-04"]["evidence_types"] == ["logcat_clean"]
    assert by_id["TC-05"]["status"] == "NEEDS_REVIEW", f"TC-05 must be downgraded to NEEDS_REVIEW, got {by_id['TC-05']}"
    assert by_id["TC-05"]["original_status"] == "PASS"
    assert by_id["TC-05"]["evidence_gate"] == "DOWNGRADED_NO_HARD_EVIDENCE"
    assert by_id["TC-06"]["status"] == "NOT_TESTED"

    # Overall verdict MUST NOT remain PASS
    assert finalized["verdict"] == "NEEDS_REVIEW", f"Expected NEEDS_REVIEW, got {finalized['verdict']}"

    # Coverage MUST be computed strictly in code (overwriting model's fake 100%)
    cov = finalized["coverage"]
    assert cov["calculated_by"] == "code"
    assert cov["total_cases"] == 6
    assert cov["executed_cases"] == 5
    assert cov["script_touched_cases"] == 5
    assert cov["hard_evidence_cases"] == 4
    assert cov["verified_pass"] == 4
    assert cov["needs_review"] == 1
    assert cov["not_tested"] == 1
    assert cov["downgraded_case_ids"] == ["TC-05"]
    assert cov["execution_coverage_pct"] == 83.3
    assert cov["hard_evidence_coverage_pct"] == 66.7
    assert cov["verified_pass_rate_pct"] == 66.7

    md = br.render_acceptance_md(
        finalized,
        audit_summary,
        {"ticket": "DEMO-5", "title": "门禁测试", "generated_at": "2026-12-07", "report_model": "mock"},
    )
    assert "NEEDS_REVIEW" in md
    assert "覆盖率（代码计算）" in md
    assert "83.3%" in md and "66.7%" in md
    print("[PASS] test_pass_evidence_gate_and_code_coverage")


def test_self_heal_popup_records_p2_and_screenshot() -> None:
    class _FakeDriver:
        def __init__(self) -> None:
            self.taps = []

        def screencap(self, max_age_sec: float = 0.0) -> Image.Image:
            return Image.new("RGB", (640, 360), color=(40, 20, 60))

        def tap_norm(self, x: int, y: int) -> None:
            self.taps.append((x, y))

    class _PopupOcr:
        def recognize_raw(self, _img):
            return {"width": 640, "height": 360, "angle": 0.0, "lines": []}

        def find_text(self, _img, query: str, **_kwargs):
            if query == "知道了":
                return TextMatch(
                    text="知道了",
                    line_text="知道了",
                    x1=460,
                    y1=680,
                    x2=540,
                    y2=720,
                    cx=500,
                    cy=700,
                    px_box=(294, 245, 346, 259),
                )
            return None

    with tempfile.TemporaryDirectory() as td:
        run_dir = Path(td)
        issues: list = []
        drv = _FakeDriver()
        with patch("brain.local_ocr.get_ocr_engine", return_value=_PopupOcr()), patch(
            "engine.playbook_runner.time.sleep", return_value=None
        ):
            note = _try_self_heal_popup(
                drv,
                navigator=None,
                target_desc="排行榜",
                run_dir=run_dir,
                step_no=3,
                screen_label="活动主界面",
                case_ids=["TC-DEMO-02"],
                issues_out=issues,
            )

        assert note is not None and "知道了" in note
        assert drv.taps == [(500, 700)]
        assert len(issues) == 1
        p2 = issues[0]
        assert p2["severity"] == "P2"
        assert p2["source"] == "self_heal"
        assert p2["category"] == "UnexpectedPopup"
        assert p2["case_ids"] == ["TC-DEMO-02"]
        assert p2["image_rel"] == "images/step_03_selfheal_popup.png"
        saved = run_dir / p2["image_rel"]
        assert saved.exists() and saved.stat().st_size > 0
    print("[PASS] test_self_heal_popup_records_p2_and_screenshot")


if __name__ == "__main__":
    test_v2_requires_case_ids_on_every_step()
    test_pass_evidence_gate_and_code_coverage()
    test_self_heal_popup_records_p2_and_screenshot()
    print("\nALL EVIDENCE GATE TESTS PASSED!")
