"""Offline unit tests for ADB hardening, Logcat auto-reconnect, Oscillation detector, and Two-Pass Video Auditor."""

from __future__ import annotations

import io
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain.video_auditor import ExtractedFrame, audit_video_two_pass, build_contact_sheet
from brain.visual_auditor import VisualAuditor
from device.adb_driver import AdbDriver, AdbSafetyError, _extract_png_payload, is_local_emulator_serial
from device.logcat_watcher import LogcatWatcher, extract_identity_from_lines
from engine.playbook_runner import _try_self_heal_popup
from engine.recovery import (
    StuckOscillationDetector,
    build_blackbox_screen_signature,
    check_tap_safety_on_raw_ocr,
    classify_dismiss_action,
)
from scripts.lint_project import lint_project
from engine.project import Project


def test_adb_port_and_wireless_guardrail() -> None:
    drv = AdbDriver(adb_path=sys.executable, serial="198.51.100.97:5555", adb_port=5038)
    assert drv.is_wireless_device() is True
    assert drv._base_cmd() == [sys.executable, "-P", "5038", "-s", "198.51.100.97:5555"]

    for bad_cmd in (
        ["shell", "svc", "wifi", "disable"],
        ["shell", "svc", "data", "disable"],
        ["shell", "settings", "put", "global", "airplane_mode_on", "1"],
        ["usb"],
    ):
        try:
            drv._guard_wireless_unsafe(bad_cmd)
            raise AssertionError(f"Expected AdbSafetyError for wireless cmd {bad_cmd}")
        except AdbSafetyError:
            pass

    usb_drv = AdbDriver(adb_path=sys.executable, serial="DEMOUSB0001")
    assert usb_drv.is_wireless_device() is False
    usb_drv._guard_wireless_unsafe(["shell", "svc", "wifi", "disable"])
    print("[PASS] test_adb_port_and_wireless_guardrail")


def test_logcat_threadtime_and_reconnect_resume() -> None:
    class _FakeProc:
        def __init__(self, lines: List[str]) -> None:
            self.stdout = io.StringIO("\n".join(lines) + "\n")
            self.stderr = io.StringIO("")
            self._alive = True

        def poll(self):
            return None if self._alive else 0

        def terminate(self):
            self._alive = False

        def wait(self, timeout=None):
            self._alive = False
            return 0

        def kill(self):
            self._alive = False

    class _FakeDriver:
        def __init__(self):
            self.calls: List[List[str]] = []
            self.pids = ["1001", "2002"]

        def _base_cmd(self):
            return ["adb", "-P", "5038", "-s", "DEV1"]

        def run(self, args, **_kwargs):
            self.calls.append(list(args))

            class _R:
                returncode = 0
                stdout = ""
                stderr = ""

            r = _R()
            if args[:2] == ["shell", "pidof"]:
                r.stdout = self.pids.pop(0) if self.pids else "2002"
            return r

    drv = _FakeDriver()
    watcher = LogcatWatcher(
        drv,  # type: ignore[arg-type]
        package="com.example.game",
        buffer_size="16M",
        auto_reconnect=True,
        reconnect_delay_sec=0.05,
    )
    spawned_cmds: List[List[str]] = []
    procs = [
        _FakeProc([
            "12-11 10:57:01.100  1001  1020 I Unity   : normal info line",
            "12-11 10:57:01.250  1001  1020 E Unity   : NullReferenceException: boom1",
        ]),
        _FakeProc([
            "12-11 10:57:03.500  2002  2030 E Unity   : ArgumentOutOfRangeException: boom2",
        ]),
    ]

    def _fake_spawn(since_ts: str = ""):
        cmd = watcher._build_logcat_cmd(since_ts=since_ts)
        spawned_cmds.append(cmd)
        if procs:
            return procs.pop(0)
        watcher._stop_event.set()
        return _FakeProc([])

    watcher._spawn_logcat_proc = _fake_spawn  # type: ignore[method-assign]
    watcher.start(clear_buffer=True)
    assert watcher._thread is not None
    watcher._thread.join(timeout=2.0)
    watcher.stop()

    assert ["logcat", "-G", "16M"] in drv.calls
    assert len(spawned_cmds) >= 2
    assert "--pid" in spawned_cmds[0] and "1001" in spawned_cmds[0]
    assert "-T" in spawned_cmds[1] and "12-11 10:57:01.250" in spawned_cmds[1]
    assert "2002" in spawned_cmds[1]
    events = watcher.all_events()
    assert len(events) == 2, f"expected 2 P1 events across reconnect, got {events}"
    assert watcher.reconnect_count >= 1
    print("[PASS] test_logcat_threadtime_and_reconnect_resume")


def test_stuck_oscillation_and_legit_wait() -> None:
    det = StuckOscillationDetector(same_limit=4, window_size=6, max_unique_in_window=3, max_legit_wait_sec=45.0)
    # 1. Legitimate loading screen stays non-stuck under 45s, then becomes stuck at 50s
    t = 1000.0
    for i in range(4):
        v = det.observe("pkg:g|scr:load", now=t + i * 5.0, ocr_texts=["资源加载中 65%"])
        assert not v.is_stuck
    assert v.kind == "LEGIT_WAIT"
    v_late = det.observe("pkg:g|scr:load", now=t + 50.0, ocr_texts=["资源加载中 65%"])
    assert v_late.is_stuck and v_late.kind == "SAME_SCREEN_STUCK"

    # 2. Low-cardinality A -> B -> A -> B -> A -> B loop is caught even when adjacent frames differ
    det.reset()
    seq = ["A", "B", "A", "B", "A", "B"]
    verdicts = [det.observe(s, now=2000.0 + i) for i, s in enumerate(seq)]
    assert all(not x.is_stuck for x in verdicts[:-1])
    assert verdicts[-1].is_stuck and verdicts[-1].kind == "OSCILLATION_LOOP"
    assert verdicts[-1].unique_states == 2

    # 3. Black-box signature works cleanly on PIL images
    sig1 = build_blackbox_screen_signature(screen_name="主城", package="com.demo", img=Image.new("RGB", (64, 36), (40, 80, 120)))
    assert "pkg:com.demo" in sig1 and "scr:主城" in sig1 and "dh:" in sig1
    print("[PASS] test_stuck_oscillation_and_legit_wait")


def test_two_pass_video_auditor_offline() -> None:
    class _MockClient:
        model = "qwen4-max-mock"

        def __init__(self):
            self.calls = 0

        def is_configured(self):
            return True

        def generate_json(self, *, system_prompt: str, user_prompt: str, images_jpeg: List[bytes], temperature: float = 0.1) -> Dict[str, Any]:
            self.calls += 1
            if self.calls == 1:
                return {
                    "passed": False,
                    "timeline_summary": "从公告页切换到大厅，第3帧疑似黑屏闪烁",
                    "suspect_frames": [{"frame_index": 3, "category": "BlackFlash", "reason": "疑似黑屏闪帧"}],
                    "motion_issues": [],
                }
            return {
                "passed": False,
                "screen_summary": "画面全黑无UI渲染",
                "issues": [
                    {
                        "severity": "P1",
                        "category": "ModelRender",
                        "title": "转场瞬间出现全黑闪帧",
                        "description": "第3帧整屏黑帧，持续约0.5秒",
                        "confidence": "high",
                    }
                ],
            }

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        frames: List[ExtractedFrame] = []
        colors = [(80, 120, 180), (90, 130, 190), (0, 0, 0), (85, 125, 175)]
        for idx, col in enumerate(colors, start=1):
            im = Image.new("RGB", (320, 180), col)
            fp = tdp / f"frame_{idx:03d}.png"
            im.save(fp)
            frames.append(ExtractedFrame(index=idx, timestamp_sec=(idx - 1) * 0.5, path=fp, image=im))

        sheet = build_contact_sheet(frames, cols=2, cell_max_w=200)
        assert sheet.width > 400 and sheet.height > 200

        import brain.video_auditor as va

        orig_extract = va.extract_video_frames
        va.extract_video_frames = lambda vp, od, max_frames=24, fps=None: (frames, 2.0)  # type: ignore[assignment]
        try:
            mock_client = _MockClient()
            auditor = VisualAuditor(client=mock_client)  # type: ignore[arg-type]
            res = audit_video_two_pass(
                video_path=tdp / "demo.mp4",
                auditor=auditor,
                work_dir=tdp / "out",
                max_frames=12,
                max_zoom_frames=2,
            )
            # Only 2 VLM calls for a 4-frame clip (1 Pass-1 overview + 1 Pass-2 HD zoom)
            assert mock_client.calls == 2
            assert 3 in res.pixel_flagged_indices
            assert res.vlm_suspect_indices == [3]
            assert len(res.zoomed_frames) == 1
            assert not res.passed and len(res.issues) >= 2
            assert Path(res.overview_path).exists()
        finally:
            va.extract_video_frames = orig_extract

    print("[PASS] test_two_pass_video_auditor_offline")


def test_l2b_tap_safety_guardrail_and_popup_tiers() -> None:
    assert classify_dismiss_action("知道了") == "safe_close"
    assert classify_dismiss_action("立即领取") == "state_mutating"
    assert classify_dismiss_action("自定义领奖", mutating_keywords=["领奖"]) == "state_mutating"

    raw_ocr = {
        "width": 1000,
        "height": 1000,
        "lines": [
            {"t": "¥68 立即购买", "words": [{"t": "¥68", "x": 450, "y": 720, "w": 60, "h": 30}, {"t": "立即购买", "x": 510, "y": 720, "w": 90, "h": 30}]},
            {"t": "关闭", "words": [{"t": "关闭", "x": 850, "y": 100, "w": 40, "h": 30}]},
        ],
    }
    # Near payment button -> MUST block
    danger = check_tap_safety_on_raw_ocr(raw_ocr, 520, 735)
    assert danger is not None and ("购买" in danger or "¥" in danger)
    # Near safe close button -> allowed
    assert check_tap_safety_on_raw_ocr(raw_ocr, 870, 115) is None
    # Label itself contains dangerous keyword -> MUST block even far from OCR
    assert check_tap_safety_on_raw_ocr(raw_ocr, 100, 100, target_label="抽10次") is not None

    # End-to-end check inside _try_self_heal_popup: VLM proposes tapping payment button -> blocked, 0 taps!
    class _FakeDrv:
        def __init__(self):
            self.taps = []

        def screencap(self, max_age_sec=0.0):
            return Image.new("RGB", (320, 180), (40, 40, 40))

        def tap_norm(self, x, y):
            self.taps.append((x, y))

    class _FakeDec:
        action = "tap"
        x = 520
        y = 735
        target_id = 1
        target_label = "¥68 立即购买"
        reason = "关闭促销弹窗"

    class _FakeNav:
        def decide(self, **_kwargs):
            return _FakeDec()

    drv = _FakeDrv()
    issues: List[Dict[str, Any]] = []
    import brain.local_ocr as lo

    orig_get = lo.get_ocr_engine

    class _StubOcr:
        def recognize_raw(self, _img):
            return raw_ocr

        def find_text(self, *_args, **_kwargs):
            return None

    lo.get_ocr_engine = lambda: _StubOcr()  # type: ignore[assignment]
    try:
        res = _try_self_heal_popup(
            drv,  # type: ignore[arg-type]
            _FakeNav(),  # type: ignore[arg-type]
            "商城",
            issues_out=issues,
        )
    finally:
        lo.get_ocr_engine = orig_get

    assert res is None
    assert drv.taps == [], f"Expected 0 taps when blocked by payment guardrail, got {drv.taps}"
    assert len(issues) == 1 and issues[0]["category"] == "SelfHealBlocked"
    print("[PASS] test_l2b_tap_safety_guardrail_and_popup_tiers")


def test_lint_project_catches_secrets_and_missing_icons() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "rules").mkdir()
        (root / "recipes" / "ui").mkdir(parents=True)
        (root / "assets" / "icons").mkdir(parents=True)
        (root / "recipes" / "ui" / "enter.json").write_text(
            '{"name":"demo","steps":[{"action":"tap_icon","icon":"missing_btn"}]}',
            encoding="utf-8",
        )
        proj = Project(
            dir=root,
            name="demo",
            package="com.demo",
            kb_dir=None,
            rules_dir=root / "rules",
            recipes_dir=root / "recipes",
            icons_dir=root / "assets" / "icons",
            runs_dir=root / "runs",
            checklist=None,
            raw={"package": "com.demo", "api_key": "sk-1234567890abcdef"},
        )
        errors, _warns, _stats = lint_project(proj)
        assert any("[SECRET]" in e for e in errors), errors
        assert any("[缺图标]" in e and "missing_btn" in e for e in errors), errors
    print("[PASS] test_lint_project_catches_secrets_and_missing_icons")


def test_emulator_multidisplay_png_strip_and_drag_hold() -> None:
    assert is_local_emulator_serial("127.0.0.1:16384") is True
    assert is_local_emulator_serial("localhost:5555") is True
    assert is_local_emulator_serial("emulator-5554") is True
    assert is_local_emulator_serial("DEMOUSB0001") is False
    assert is_local_emulator_serial("198.51.100.97:5555") is False

    # PNG noise stripping
    assert _extract_png_payload(b"WARNING: gralloc\n\x89PNG\r\n\x1a\nBODY") == b"\x89PNG\r\n\x1a\nBODY"
    assert _extract_png_payload(b"no png here") == b""

    # Physical phone: zero ADB overhead
    phone = AdbDriver(adb_path=sys.executable, serial="DEMOUSB0001")
    phone_calls: List[List[str]] = []
    phone.run = lambda args, **kw: phone_calls.append(list(args))  # type: ignore[method-assign]
    assert phone.refresh_target_display_id("com.demo.game") is None
    assert phone_calls == []

    # MuMu Android 15 multi-display binding (filters 404x720 preview clone display #2, selects organized #5)
    emu = AdbDriver(adb_path=sys.executable, serial="127.0.0.1:16384")
    emu._screen_size = (2400, 1080)
    emu_calls: List[List[str]] = []

    class _Proc:
        def __init__(self, stdout: str) -> None:
            self.returncode = 0
            self.stdout = stdout
            self.stderr = ""

    def _fake_emu_run(args: List[str], **_kw):
        emu_calls.append(list(args))
        joined = " ".join(args)
        if "dumpsys window displays" in joined:
            return _Proc(
                "Display: mDisplayId=0 (organized)\n"
                "  cur=1280x720\n"
                "  mCurrentFocus=Window{1 u0 com.android.launcher/Launcher}\n"
                "Display: mDisplayId=2\n"
                "  cur=404x720\n"
                "  mCurrentFocus=Window{2 u0 com.demo.game/UnityPlayerActivity}\n"
                "Display: mDisplayId=5 (organized)\n"
                "  cur=1280x720\n"
                "  mCurrentFocus=Window{5 u0 com.demo.game/UnityPlayerActivity}\n"
            )
        if "dumpsys input" in joined:
            return _Proc("Viewport INTERNAL: displayId=0\nViewport INTERNAL: displayId=5\n")
        if "dumpsys display" in joined:
            return _Proc("DisplayDeviceInfo{displayId=5, uniqueId='local:4619827'}")
        return _Proc("")

    emu.run = _fake_emu_run  # type: ignore[method-assign]
    disp = emu.refresh_target_display_id("com.demo.game")
    assert disp == 5, disp
    assert emu.target_phys_display_id == "4619827"
    assert emu._input_prefix() == ["input", "-d", "5"]

    # Atomic drag_hold_norm uses single shell with bound display prefix
    emu_calls.clear()
    p1, p2 = emu.drag_hold_norm(900, 614, 900, 860, duration_ms=420, hold_ms=180, steps=4)
    assert p1 == (2160, 663) and p2 == (2160, 929)
    assert len(emu_calls) == 1 and emu_calls[0][0] == "shell"
    shell_cmd = emu_calls[0][1]
    assert "input -d 5 motionevent DOWN 2160 663" in shell_cmd
    assert shell_cmd.count("motionevent MOVE") == 4
    assert "sleep 0.180; input -d 5 motionevent UP 2160 929" in shell_cmd
    print("[PASS] test_emulator_multidisplay_png_strip_and_drag_hold")


def test_logcat_identity_extraction() -> None:
    patterns = {
        "server_id": [r"ServerId:\s*([A-Za-z0-9_]+)"],
        "role_id": [
            r"FairGuardSDK-SetUserInfo成功[：:]?.*?roleId[：:]([A-Za-z0-9_-]+)",
            r"Connect\s*->.*?playerId[:=]([A-Za-z0-9_-]+)",
        ],
        "game_account_id": [r"roleAccount[：:](\d+)"],
    }
    sample_lines = [
        "12-11 16:00:01.100  1001  1020 I Unity : ServerId: test_004",
        "12-11 16:00:02.100  1001  1020 I Unity : FairGuardSDK-SetUserInfo成功: roleAccount:99001 roleId:old99",
        "12-11 16:05:10.200  1001  1020 I Unity : Connect -> playerId:114ax accountId:99002",
    ]
    res = extract_identity_from_lines(sample_lines, patterns)
    assert res == {"server_id": "test_004", "role_id": "114ax", "game_account_id": "99001"}, res

    class _FakeDriver:
        def _base_cmd(self):
            return ["adb"]

        def run(self, args, **_kw):
            class _R:
                returncode = 0
                stdout = "\n".join(sample_lines) if "logcat" in args else "1001"
                stderr = ""

            return _R()

    watcher = LogcatWatcher(_FakeDriver(), package="com.demo.game", identity_patterns=patterns)  # type: ignore[arg-type]
    buf_ident = watcher.scan_buffered_identity(tail_lines=500)
    assert buf_ident["server_id"] == "test_004" and buf_ident["role_id"] == "114ax"
    # Live line overrides role_id on account switch
    watcher._process_line("12-11 16:10:00.000  1001  1020 I Unity : Connect -> playerId:225by accountId:99003")
    assert watcher.snapshot_identity()["role_id"] == "225by"
    print("[PASS] test_logcat_identity_extraction")


if __name__ == "__main__":
    test_adb_port_and_wireless_guardrail()
    test_logcat_threadtime_and_reconnect_resume()
    test_stuck_oscillation_and_legit_wait()
    test_two_pass_video_auditor_offline()
    test_l2b_tap_safety_guardrail_and_popup_tiers()
    test_lint_project_catches_secrets_and_missing_icons()
    test_emulator_multidisplay_png_strip_and_drag_hold()
    test_logcat_identity_extraction()
    print("\nALL HARDENING & VIDEO AUDITOR TESTS PASSED!")
