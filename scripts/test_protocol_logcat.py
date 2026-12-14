"""Offline unit tests for LogcatWatcher protocol trace + NetWorkError extraction."""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from device.logcat_watcher import LogcatWatcher, summarize_protocols
from engine.playbook_runner import _collect_sync_issues
from report.html_reporter import render_html_report


class _DummyDriver:
    pass


def test_protocol_parsing_and_filtering() -> None:
    w = LogcatWatcher(
        _DummyDriver(),  # type: ignore[arg-type]
        package="com.example.game",
        protocol_send_patterns=[r"发送协议\s+([^\s]+)"],
        protocol_error_patterns=[r"NetWorkError:\s*cmd\[([^\]]+)\],\s*code\[([^\]]+)\]"],
        protocol_ignore_cmds=["playerC/heartbeat"],
    )
    now = time.time()
    lines = [
        "I/Unity(12242): [2026-12-08 16:40:48.788 +08:00] 发送协议 playerC/heartbeat",
        "I/Unity(12242): [2026-12-08 16:40:48.792 +08:00] 发送协议 activityC/getInfo",
        "I/Unity(12242): [2026-12-08 16:40:48.858 +08:00] 发送协议 activityC/claimReward",
        "E/Unity(12242): NetWorkError: cmd[http://198.51.100.10:9011/activityC/claimReward], code[100001]",
    ]
    for i, ln in enumerate(lines):
        ts = now + i * 0.1
        ev = w._parse_protocol(ln, ts)
        if ev is not None:
            w._protocols.append(ev)
        cls = w._classify(ln)
        if cls:
            from device.logcat_watcher import LogEvent
            w._events.append(LogEvent(ts=ts, severity=cls[0], category=cls[1], line=ln))

    protos = w.all_protocols()
    assert len(protos) == 3, f"expected 3 non-heartbeat protocols, got {protos}"
    assert [p.cmd for p in protos] == [
        "activityC/getInfo",
        "activityC/claimReward",
        "activityC/claimReward",
    ]
    assert protos[-1].kind == "error" and protos[-1].code == "100001"

    summary = summarize_protocols(protos)
    assert "activityC/getInfo" in summary and "activityC/claimReward[ERR:100001]" in summary

    # Verify brief-format E/Unity also triggers P1 classification
    assert len(w.all_events()) == 1
    issues = _collect_sync_issues([], w.all_events(), protos)
    assert len(issues) == 1
    assert "code=100001" in issues[0]["title"]
    assert "activityC/claimReward" in issues[0]["title"]

    # Verify HTML report renders protocol panel and step meta cleanly
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "report.html"
        render_html_report(
            {
                "run_id": "proto_test",
                "meta": {"goal": "协议测试"},
                "steps": [
                    {
                        "step": 1,
                        "screen_name": "活动中心",
                        "action_summary": "进入活动中心",
                        "observation": "ok",
                        "protocols": [p.to_dict() for p in protos],
                        "issue_count": 1,
                    }
                ],
                "protocol_events": [p.to_dict() for p in protos],
                "issues": issues,
            },
            out,
        )
        html_text = out.read_text(encoding="utf-8")
        assert "非局内 HTTP 协议轨迹" in html_text
        assert "activityC/claimReward" in html_text
        assert "100001" in html_text

    print("[PASS] test_protocol_parsing_and_filtering")


if __name__ == "__main__":
    test_protocol_parsing_and_filtering()
