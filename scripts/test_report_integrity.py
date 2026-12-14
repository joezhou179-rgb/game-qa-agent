"""Regression test for build_report.py & html_reporter.py evidence integrity.

Verifies:
  1. Step 1 without screenshot + Step 2 with screenshot => Step 1 has NO image
     ("本步无截图"), Step 2 keeps its own image (never shifts or borrows).
  2. Long case list (>16,000 chars) is batched by complete cases without losing tail cases.
  3. Completeness gate flags missing original case IDs, marks report INCOMPLETE,
     forbids overall PASS, and strips unverified screenshot filenames.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import build_report as br
from report.html_reporter import render_html_report


def test_step_screenshot_binding() -> None:
    with tempfile.TemporaryDirectory() as td:
        run_dir = Path(td) / "run_demo"
        img_dir = run_dir / "images"
        img_dir.mkdir(parents=True, exist_ok=True)

        # Only Step 2 has a screenshot!
        step2_img = img_dir / "step_02_raw.png"
        Image.new("RGB", (320, 180), color=(30, 120, 200)).save(step2_img)

        summary = {
            "run_id": "test_binding",
            "meta": {"goal": "两步最小验收测试", "model": "qwen4-max"},
            "steps": [
                {
                    "step": 1,
                    "screen_name": "过渡点击步骤",
                    "action_summary": "TAP (100,100) fast",
                    "observation": "快速过渡步（跳过截屏）",
                    "raw_rel": "",
                    "annotated_rel": "",
                    "issue_count": 0,
                },
                {
                    "step": 2,
                    "screen_name": "目标结果页",
                    "action_summary": "ASSERT_TEXT 成功",
                    "observation": "亮度 110",
                    "raw_rel": "images/step_02_raw.png",
                    "annotated_rel": "images/step_02_raw.png",
                    "issue_count": 0,
                },
            ],
            "issues": [],
        }

        out_dir = Path(td) / "out_report"
        out_dir.mkdir(parents=True, exist_ok=True)
        images = br._discover_screenshots(img_dir)
        assert len(images) == 1 and images[0].name == "step_02_raw.png"

        audit = br.run_batch_visual_audit(
            images=images,
            out_dir=out_dir,
            vision_client=None,
            focus="",
            workers=1,
            skip_vlm=True,
            existing_summary=summary,
            reaudit=False,
            source_dir=run_dir,
        )
        recs = audit["records"]
        assert len(recs) == 2
        assert audit["total_steps"] == 2
        assert audit["total_images"] == 1

        # Step 1 MUST have NO screenshot (must NOT borrow step_02_raw.png!)
        assert recs[0]["index"] == 1
        assert recs[0]["has_screenshot"] is False
        assert recs[0]["rel_path"] == ""
        assert recs[0]["filename"] == ""
        assert recs[0]["file_uri"] == ""

        # Step 2 MUST keep step_02_raw.png
        assert recs[1]["index"] == 2
        assert recs[1]["has_screenshot"] is True
        assert recs[1]["rel_path"] == "images/step_02_raw.png"
        assert recs[1]["filename"] == "step_02_raw.png"
        assert recs[1]["file_uri"].endswith("step_02_raw.png")

        # HTML check
        html_data = br._build_html_run_data("test_binding", "两步最小验收", audit, summary, [])
        assert html_data["steps"][0]["raw_rel"] == ""
        assert html_data["steps"][1]["raw_rel"] == "images/step_02_raw.png"
        html_path = render_html_report(html_data, out_dir / "report.html")
        html_text = html_path.read_text(encoding="utf-8")
        assert '<div class="no-img">本步无截图</div>' in html_text
        assert html_text.count("images/step_02_raw.png") == 1

        # Markdown check
        md = br.render_acceptance_md(
            {"verdict": "PASS", "verdict_reason": "ok", "bugs": [], "case_results": []},
            audit,
            {"ticket": "TEST-1", "title": "两步最小验收", "generated_at": "2026-12-05", "report_model": "mock"},
        )
        assert "| 1 | 过渡点击步骤 | 本步无截图 |" in md
        assert "| 2 | 目标结果页 | [step_02_raw.png](file:///" in md
        print("[PASS] test_step_screenshot_binding: 第1步无图、第2步有图，HTML/MD/JSON 均无串图！")


def test_long_case_batching_and_completeness_gate() -> None:
    with tempfile.TemporaryDirectory() as td:
        cases = [
            {
                "id": f"TC-{i:03d}",
                "priority": "P1",
                "dimension": "数据边界",
                "module": "图鉴分享",
                "title": f"长清单测试场景编号_{i:03d}_验证不同状态与边界表现不遗漏",
                "expected": f"第 {i:03d} 条用例预期结果明确可验证，包含前端提示、相册落盘、聊天卡片与后台日志零报错校验说明" * 3,
                "verification_evidence": "实机截图 + OCR + Logcat 0 报错",
            }
            for i in range(1, 61)
        ]
        cases_file = Path(td) / "case_matrix.json"
        raw_obj = {"ticket": "TICKET-TEST", "title": "60条长用例测试", "cases": cases}
        raw_text = json.dumps(raw_obj, ensure_ascii=False, indent=2)
        assert len(raw_text) > 16000, f"Expected >16000 chars, got {len(raw_text)}"
        cases_file.write_text(raw_text, encoding="utf-8")

        obj, loaded_cases, _ = br._load_cases_input(str(cases_file))
        assert obj is not None and len(loaded_cases) == 60

        # Default 48,000 limit keeps normal 60-case list (~22K chars) in 1 single batch (no duplicate evidence overhead)
        default_batches = br._batch_cases_for_prompt(loaded_cases)
        assert len(default_batches) == 1 and len(default_batches[0]) == 60

        # When exceeding batch limit (tested with 12,000), splits cleanly into complete-case batches with zero tail loss
        batches = br._batch_cases_for_prompt(loaded_cases, max_batch_chars=12000)
        assert len(batches) >= 2, f"Expected >=2 batches, got {len(batches)}"
        all_batched_ids = [c["id"] for b in batches for c in b]
        assert all_batched_ids == [f"TC-{i:03d}" for i in range(1, 61)], "Tail cases were lost!"
        assert batches[-1][-1]["id"] == "TC-060"

        # Now simulate an LLM returning verdict=PASS while omitting TC-059 & TC-060 + fabricating a screenshot
        audit_stub = {
            "total_steps": 2,
            "total_images": 1,
            "images_with_issues": 0,
            "records": [
                {"index": 1, "screen_name": "无图步", "has_screenshot": False, "filename": "", "file_uri": "", "passed": True, "issues": []},
                {"index": 2, "screen_name": "有图步", "has_screenshot": True, "filename": "step_02_raw.png", "file_uri": "file:///tmp/step_02_raw.png", "passed": True, "issues": []},
            ],
        }
        mock_report = {
            "verdict": "PASS",
            "verdict_reason": "全部通过",
            "bugs": [],
            "case_results": [
                {
                    "case_id": f"TC-{i:03d}",
                    "module": "图鉴分享",
                    "title": f"case {i}",
                    "status": "PASS",
                    "evidence_summary": "ok",
                    "screenshot_files": ["step_02_raw.png", "step_01_fake.png"],
                }
                for i in range(1, 59)  # Deliberately omit TC-059 and TC-060!
            ],
        }
        finalized = br.verify_and_finalize_report(mock_report, loaded_cases, audit_stub)
        assert finalized["completeness"]["complete"] is False
        assert finalized["completeness"]["missing_case_ids"] == ["TC-059", "TC-060"]
        assert finalized["verdict"] == "INCOMPLETE", f"Verdict must NOT stay PASS, got {finalized['verdict']}"
        assert finalized["case_results"][0]["screenshot_files"] == ["step_02_raw.png"], "Fake screenshot was not stripped!"
        assert len(finalized["case_results"]) == 60
        assert finalized["case_results"][-1]["case_id"] == "TC-060"
        assert finalized["case_results"][-1]["status"] == "MISSING_IN_REPORT"

        md = br.render_acceptance_md(
            finalized,
            audit_stub,
            {"ticket": "TICKET-TEST", "title": "60条长用例测试", "generated_at": "2026-12-05", "report_model": "mock"},
        )
        assert "报告不完整" in md
        assert "TC-059" in md and "TC-060" in md
        print(f"[PASS] test_long_case_batching_and_completeness_gate: {len(raw_text)} 字符 60 条用例分成 {len(batches)} 批零截断，遗漏用例成功拦截降级为 INCOMPLETE！")


def test_case_count_cap_for_200_concise_cases() -> None:
    """200 concise cases (<48K chars) must still split by max_batch_cases=60 to protect output max_tokens."""
    concise_cases = [
        {
            "id": f"TC-{i:03d}",
            "priority": "P1",
            "module": "大型活动",
            "title": f"活动档位{i}",
            "expected": f"领取档位{i}奖励成功",
        }
        for i in range(1, 201)
    ]
    total_chars = len(json.dumps(concise_cases, ensure_ascii=False))
    assert total_chars < 48000, f"Test fixture expected <48000 chars, got {total_chars}"

    batches = br._batch_cases_for_prompt(concise_cases, max_batch_chars=48000, max_batch_cases=60)
    sizes = [len(b) for b in batches]
    assert sizes == [60, 60, 60, 20], f"Expected [60, 60, 60, 20], got {sizes}"
    flat_ids = [c["id"] for b in batches for c in b]
    assert flat_ids == [f"TC-{i:03d}" for i in range(1, 201)]
    print(f"[PASS] test_case_count_cap_for_200_concise_cases: {total_chars} 字符 200 条短用例按 60 条上限分成 {sizes}，零丢失！")


if __name__ == "__main__":
    test_step_screenshot_binding()
    test_long_case_batching_and_completeness_gate()
    test_case_count_cap_for_200_concise_cases()
    print("\nALL INTEGRITY TESTS PASSED!")
