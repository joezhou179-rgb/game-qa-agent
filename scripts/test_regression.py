"""Offline self-tests for scripts/run_regression.py baseline extraction & diff gates."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_regression import compare_with_baseline, extract_baseline_metrics, render_baseline_md


def test_skipped_declared_cases_never_inflate_auto_judge_rate() -> None:
    """If 2/8 declared cases ran and passed while 6 were skipped, rate MUST be 25.0%, NEVER 100%."""
    with tempfile.TemporaryDirectory() as td:
        run_dir = Path(td)
        summary = {
            "run_id": "demo_partial",
            "meta": {
                "ticket": "DEMO-1",
                "rule_name": "demo_rule",
                "duration_sec": 30.0,
                "declared_case_ids": [f"TC-{i:02d}" for i in range(1, 9)],
                "declared_cases": [{"id": f"TC-{i:02d}", "module": "M1", "title": f"Case {i}"} for i in range(1, 9)],
                "recovery_logs": [],
            },
            "assertion_results": [
                {"case_id": "TC-01", "status": "PASS", "stage": "M1", "screen": "S1", "screenshot_rel": "images/1.png"},
                {"case_id": "TC-02", "status": "PASS", "stage": "M1", "screen": "S2", "screenshot_rel": "images/2.png"},
            ],
            "steps": [],
            "issues": [],
        }
        (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
        rec = extract_baseline_metrics(run_dir, rule_ref="demo.json")
        m = rec["metrics"]
        assert m["total_cases"] == 8
        assert m["assertion_pass"] == 2
        assert m["assertion_skipped"] == 6
        assert m["assertion_auto_judged_rate_pct"] == 25.0
        assert m["verdict"] == "BLOCKED"
        assert len(rec["per_case"]) == 8
        assert sum(1 for c in rec["per_case"] if c["assertion_status"] == "SKIPPED") == 6
    print("[PASS] test_skipped_declared_cases_never_inflate_auto_judge_rate")


def test_baseline_regression_diff_catches_drops_and_slowdowns() -> None:
    base = {
        "ticket": "DEMO-2",
        "rule": "demo.json",
        "run_id": "base_run",
        "run_dir": "C:/tmp/base_run",
        "mode": "full",
        "metrics": {
            "total_cases": 8,
            "assertion_pass": 8,
            "assertion_fail": 0,
            "assertion_blocked": 0,
            "assertion_auto_judged_cases": 8,
            "assertion_auto_judged_rate_pct": 100.0,
            "report_auto_judged_cases": 8,
            "report_auto_judged_rate_pct": 100.0,
            "playbook_duration_sec": 40.0,
            "total_duration_sec": 120.0,
            "stages_blocked": 0,
            "recovery_count": 0,
            "p2_popup_count": 0,
            "logcat_p0_p1_count": 0,
        },
        "per_case": [],
    }

    # Identical run passes cleanly
    ok_cmp = compare_with_baseline(base, base)
    assert ok_cmp["passed"] is True and not ok_cmp["failures"] and not ok_cmp["warnings"]

    # Dropped auto-judge rate + slower playbook triggers failure + warning
    regressed = json.loads(json.dumps(base))
    regressed["metrics"]["assertion_pass"] = 6
    regressed["metrics"]["assertion_blocked"] = 2
    regressed["metrics"]["assertion_auto_judged_cases"] = 6
    regressed["metrics"]["assertion_auto_judged_rate_pct"] = 75.0
    regressed["metrics"]["playbook_duration_sec"] = 90.0
    regressed["metrics"]["logcat_p0_p1_count"] = 1
    bad_cmp = compare_with_baseline(regressed, base)
    assert bad_cmp["passed"] is False
    assert len(bad_cmp["failures"]) >= 3
    assert len(bad_cmp["warnings"]) >= 1

    md = render_baseline_md(base, bad_cmp, baseline_rel_hint="baselines/demo_baseline.json")
    assert "DEMO-2" in md and "baselines/demo_baseline.json" in md
    print("[PASS] test_baseline_regression_diff_catches_drops_and_slowdowns")


if __name__ == "__main__":
    test_skipped_declared_cases_never_inflate_auto_judge_rate()
    test_baseline_regression_diff_catches_drops_and_slowdowns()
    print("\nALL REGRESSION BASELINE TESTS PASSED!")
