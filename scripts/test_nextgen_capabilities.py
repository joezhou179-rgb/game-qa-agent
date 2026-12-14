"""Offline unit tests for the 5 next-gen QA capabilities:
  1. Fuzzy art-font OCR matching (Levenshtein 1-2 edits, numeric guard) + anchor-relative ROI 2x zoom
  2. Version issue-fingerprint baseline + NEW vs KNOWN HTML report separation
  3. Config-driven dynamic black-box assertions (`from_config`)
  4. Black-box failure auto-triage (Client/Server/Config/Env) + Teambition draft generation
  5. Multilingual LQA sentinel (raw keys, placeholders, CJK leakage on non-CJK builds)
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain.local_ocr import LocalOcrEngine, TextMatch
from brain.visual_auditor import VisualAuditor, run_lqa_text_sentinels
from engine.assertions import evaluate_screen_assertion, validate_playbook_assertions
from engine.config_provider import clear_config_cache, resolve_config_expected
from engine.issue_baseline import (
    classify_issues_against_baseline,
    compute_issue_fingerprint,
    save_issues_to_baseline,
)
from engine.triage import generate_triage_report, infer_owner_triage
from report.html_reporter import render_html_report


def test_fuzzy_art_font_ocr_and_numeric_guard() -> None:
    eng = LocalOcrEngine()
    fake_raw = {
        "width": 1000,
        "height": 1000,
        "scale": 1.0,
        "angle": 0.0,
        "lines": [
            {"t": "开始游观", "words": [{"t": "开始游观", "x": 450, "y": 750, "w": 100, "h": 30}]},
            {"t": "装备心抽", "words": [{"t": "装备心抽", "x": 300, "y": 200, "w": 100, "h": 30}]},
            {"t": "付删档测试", "words": [{"t": "付删档测试", "x": 200, "y": 150, "w": 120, "h": 30}]},
            {"t": "超佰礼包", "words": [{"t": "超佰礼包", "x": 900, "y": 360, "w": 80, "h": 30}]},
            {"t": "200", "words": [{"t": "200", "x": 500, "y": 500, "w": 40, "h": 25}]},
        ],
    }
    dummy = Image.new("RGB", (1000, 1000), (20, 20, 20))
    # 1-char substitution
    assert eng.find_all_matches(dummy, "开始游戏", _precomputed_raw=fake_raw), "should fuzzy match 开始游观"
    assert eng.find_all_matches(dummy, "超值礼包", _precomputed_raw=fake_raw), "should fuzzy match 超佰礼包"
    # 1-char drop (Levenshtein!)
    assert eng.find_all_matches(dummy, "装备随心抽", _precomputed_raw=fake_raw), "should fuzzy match 1-char drop 装备心抽"
    assert eng.find_all_matches(dummy, "付费删档", _precomputed_raw=fake_raw), "should fuzzy match 1-char drop 付删档"
    # Numeric guard: '100' MUST NOT match '200'!
    assert not eng.find_all_matches(dummy, "100", _precomputed_raw=fake_raw), "numeric strings must NEVER fuzzy-match!"
    print("[PASS] test_fuzzy_art_font_ocr_and_numeric_guard")


def test_issue_baseline_fingerprint_and_html_collapse() -> None:
    iss_a = {
        "severity": "P1",
        "source": "logcat",
        "category": "UnityError",
        "title": "后台日志捕获 17 条异常",
        "description": "12-11 10:58:50.140 31287 31394 E Unity : CDN下载失败: http://198.51.100.20:8087/Cfgs.ini, 404",
        "log_snippet": [
            "[P1][UnityError] 12-11 10:58:50.140 31287 31394 E Unity : CDN下载失败: http://198.51.100.20:8087/Cfgs.ini, 404",
            "[P1][UnityError] 12-11 10:58:50.140 31287 31394 E Unity : Game.Hotfix.Download:MoveNext()",
        ],
    }
    # Different timestamp, PID, and host IP -> MUST produce identical fingerprint!
    iss_b = {
        "severity": "P1",
        "source": "logcat",
        "category": "UnityError",
        "title": "后台日志捕获 5 条异常",
        "description": "12-12 09:01:02.999 44110 44200 E Unity : CDN下载失败: http://203.0.113.8:9000/Cfgs.ini, 404",
        "log_snippet": [
            "[P1][UnityError] 12-12 09:01:02.999 44110 44200 E Unity : CDN下载失败: http://203.0.113.8:9000/Cfgs.ini, 404",
            "[P1][UnityError] 12-12 09:01:02.999 44110 44200 E Unity : Game.Hotfix.Download:MoveNext()",
        ],
    }
    iss_new = {
        "severity": "P0",
        "source": "logcat",
        "category": "Crash",
        "title": "新版本崩溃",
        "description": "FATAL EXCEPTION: main NullPointerException",
        "log_snippet": ["FATAL EXCEPTION: main NullPointerException"],
    }
    assert compute_issue_fingerprint(iss_a) == compute_issue_fingerprint(iss_b)
    assert compute_issue_fingerprint(iss_a) != compute_issue_fingerprint(iss_new)

    with tempfile.TemporaryDirectory() as td:
        bp = Path(td) / "known_issues_baseline.json"
        save_issues_to_baseline([iss_a], bp, ticket="TICKET-9999", note="测试服CDN已知噪音")
        new_list, known_list, stats = classify_issues_against_baseline([iss_b, iss_new], bp)
        assert stats["new_count"] == 1 and stats["known_count"] == 1
        assert known_list[0]["known_ticket"] == "TICKET-9999"

        out_html = Path(td) / "report.html"
        render_html_report(
            {
                "run_id": "base_test",
                "meta": {"goal": "基线差分测试"},
                "steps": [],
                "issues": new_list + known_list,
            },
            out_html,
        )
        html_txt = out_html.read_text(encoding="utf-8")
        assert "本次新增" in html_txt
        assert "历史已知/挂单基线异常" in html_txt
        assert "TICKET-9999" in html_txt
    print("[PASS] test_issue_baseline_fingerprint_and_html_collapse")


def test_config_driven_dynamic_assertion_and_anchor_zoom() -> None:
    import openpyxl

    clear_config_cache()
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        xlsx = tdp / "Demo_RewardFund.xlsx"
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "DiamondFund"
        ws.append(["##var", "id", "TargetCount", "DiamondReward"])
        ws.append(["##type", "int", "int", "int"])
        ws.append(["", 1, 200, 3000])
        wb.save(xlsx)

        val, trace = resolve_config_expected(
            {"table": "Demo_RewardFund.xlsx", "sheet": "DiamondFund", "key": "id=1", "field": "DiamondReward", "format": "×{value}"},
            config_dir=tdp,
        )
        assert val == "×3000" and "Demo_RewardFund.xlsx!DiamondFund[id=1].DiamondReward=×3000" in trace

        # Validate Schema 2.0 accepts `from_config`
        pb = {
            "schema_version": "2.0",
            "ticket": "TICKET-CFG-1",
            "stages": [
                {
                    "id": "s1",
                    "steps": [
                        {
                            "action": "assert_screen",
                            "case_ids": ["TC-CFG-01"],
                            "anchor": {"text": "200次", "alias": "row1", "timeout": 0.0},
                            "checks": [
                                {
                                    "type": "text_exists",
                                    "from_config": {
                                        "table": "Demo_RewardFund.xlsx",
                                        "sheet": "DiamondFund",
                                        "key": "id=1",
                                        "field": "DiamondReward",
                                        "format": "×{value}",
                                    },
                                    "relative_to": "row1",
                                    "relation": "same_row",
                                }
                            ],
                        }
                    ],
                }
            ],
        }
        validate_playbook_assertions(pb)

        # Simulate full-frame OCR missing small text '×3000', but anchor-relative 2x ROI zoom finding it!
        class _FakeDriver:
            def screencap(self, max_age_sec=0.0, full_res=False):
                return Image.new("RGB", (640, 360), (30, 40, 50))

        class _ZoomOcr:
            def __init__(self):
                self.zoom_regions = []

            def recognize_raw(self, _img):
                return {
                    "width": 1000,
                    "height": 1000,
                    "scale": 1.0,
                    "angle": 0.0,
                    "lines": [{"t": "200次", "words": [{"t": "200次", "x": 150, "y": 400, "w": 60, "h": 24}]}],
                }

            def _make_match(self, c, r, x1, y1, x2, y2, w, h, s):
                return TextMatch(c, r, int(x1), int(y1), int(x2), int(y2), int((x1 + x2) / 2), int((y1 + y2) / 2), (0, 0, 10, 10))

            def find_all_matches(self, _img, query, exact=False, region=None, _precomputed_raw=None):
                if query == "200次":
                    return [TextMatch("200次", "200次", 150, 400, 210, 424, 180, 412, (150, 400, 210, 424))]
                return []

            def find_text(self, _img, query, exact=False, region=None, fallback_white_text=False):
                self.zoom_regions.append((query, region))
                if query == "×3000" and region is not None:
                    return TextMatch("×3000", "×3000", 600, 400, 680, 424, 640, 412, (600, 400, 680, 424))
                return None

        zocr = _ZoomOcr()
        res, _ = evaluate_screen_assertion(
            _FakeDriver(),
            pb["stages"][0]["steps"][0],
            ticket="TICKET-CFG-1",
            save_image_path=tdp / "shot.png",
            screenshot_rel="images/shot.png",
            ocr_engine=zocr,
            config_dir=tdp,
        )
        assert res.status == "PASS", res.to_dict()
        assert zocr.zoom_regions and zocr.zoom_regions[0][0] == "×3000"
        assert "配置真值" in res.checks[0].detail
    print("[PASS] test_config_driven_dynamic_assertion_and_anchor_zoom")


def test_triage_routing_and_draft_generation() -> None:
    r_srv = infer_owner_triage({"category": "UnityError", "source": "logcat", "title": "接口报错"}, [{"kind": "error", "cmd": "shopC/buy", "code": "5001"}])
    assert "后端" in r_srv["owner"]
    r_cfg = infer_owner_triage({"category": "ScreenAssertionFail", "source": "screen_assertion", "description": "未找到文字 '3000' [配置真值 Demo_RewardFund.xlsx!DiamondFund[id=1].DiamondReward=3000]"})
    assert "配置" in r_cfg["owner"]
    r_cli = infer_owner_triage({"category": "ModelRender", "source": "vlm", "title": "角色模型穿模"})
    assert "前端" in r_cli["owner"]
    r_env = infer_owner_triage({"category": "TutorialBlocked", "source": "stage_entry_gate", "title": "强引导阻塞"})
    assert "测试前置" in r_env["owner"]

    with tempfile.TemporaryDirectory() as td:
        rdir = Path(td)
        (rdir / "summary.json").write_text(
            json.dumps(
                {
                    "run_id": "triage_demo",
                    "meta": {"device_model": "SM_G981U1", "device_serial": "RFCN", "package": "com.demo"},
                    "steps": [{"step": 1, "protocols": [{"kind": "error", "cmd": "shopC/buy", "code": "100001"}]}],
                    "issues": [
                        {
                            "severity": "P1",
                            "source": "logcat",
                            "category": "NetworkError",
                            "title": "购买接口报错",
                            "description": "NetWorkError: cmd[shopC/buy], code[100001]",
                            "step": 1,
                            "screen_name": "商城",
                            "repro_steps": ["进入商城", "点击购买"],
                            "log_snippet": ["E/Unity: NetWorkError: cmd[shopC/buy], code[100001]"],
                        }
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        md_p, js_p, summary = generate_triage_report(rdir)
        assert md_p.exists() and js_p.exists()
        assert summary["draft_count"] == 1
        md_txt = md_p.read_text(encoding="utf-8")
        assert "后端 (Server)" in md_txt and "shopC/buy" in md_txt
    print("[PASS] test_triage_routing_and_draft_generation")


def test_lqa_multilingual_sentinels() -> None:
    class _FakeLqaOcr:
        def find_all_lines(self, _img):
            return [
                TextMatch("Shop", "Shop", 100, 50, 200, 80, 150, 65, (100, 50, 200, 80)),
                TextMatch("UI_TXT_BUY_BTN", "UI_TXT_BUY_BTN", 400, 700, 600, 740, 500, 720, (400, 700, 600, 740)),
                TextMatch("立即购买", "立即购买", 400, 800, 520, 840, 460, 820, (400, 800, 520, 840)),
                # Bottom-right debug corner should be ignored!
                TextMatch("测试构建", "测试构建", 900, 940, 990, 980, 945, 960, (900, 940, 990, 980)),
            ]

    img = Image.new("RGB", (640, 360), (40, 40, 40))
    issues = run_lqa_text_sentinels(img, "en", ocr_engine=_FakeLqaOcr())
    assert len(issues) == 2, issues
    titles = " ".join(i["title"] for i in issues)
    assert "Key/占位符" in titles and "中文漏翻" in titles
    assert "测试构建" not in str(issues)

    # Chinese build should NOT trigger CJK leakage warning
    issues_zh = run_lqa_text_sentinels(img, "zh-cn", ocr_engine=_FakeLqaOcr())
    assert len(issues_zh) == 1 and "Key/占位符" in issues_zh[0]["title"]
    print("[PASS] test_lqa_multilingual_sentinels")


if __name__ == "__main__":
    test_fuzzy_art_font_ocr_and_numeric_guard()
    test_issue_baseline_fingerprint_and_html_collapse()
    test_config_driven_dynamic_assertion_and_anchor_zoom()
    test_triage_routing_and_draft_generation()
    test_lqa_multilingual_sentinels()
    print("\nALL 5 NEXT-GEN QA CAPABILITY TESTS PASSED!")
