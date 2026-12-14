"""Regression & unit tests for lightweight Set-of-Mark (SoM) grounding and VisionNavigator modes."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain.som_overlay import (
    SomElement,
    build_som_overlay,
    deduplicate_and_number,
    split_ocr_raw_into_chips,
)
from brain.vision_agent import VisionNavigator


class _DummyClient:
    """Fake VLM client that records prompts and returns controlled JSON responses."""

    def __init__(self, response: Dict[str, Any]):
        self.response = response
        self.last_system_prompt = ""
        self.last_user_prompt = ""
        self.last_images_count = 0

    def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        images_jpeg: List[bytes],
        temperature: float = 0.2,
    ) -> Dict[str, Any]:
        self.last_system_prompt = system_prompt
        self.last_user_prompt = user_prompt
        self.last_images_count = len(images_jpeg)
        return dict(self.response)


def test_split_horizontal_nav_bar() -> None:
    """Wide gaps inside one OCR line must split into separate clickable button chips."""
    raw = {
        "width": 1000,
        "height": 500,
        "angle": 0.0,
        "lines": [
            {
                "t": "图 鉴 活 动 商 城",
                "words": [
                    {"t": "图", "x": 100, "y": 420, "w": 24, "h": 26},
                    {"t": "鉴", "x": 126, "y": 420, "w": 24, "h": 26},
                    # Large horizontal gap (> 1.6 * 26 and >= 32 norm)
                    {"t": "活", "x": 350, "y": 420, "w": 24, "h": 26},
                    {"t": "动", "x": 376, "y": 420, "w": 24, "h": 26},
                    # Another large gap
                    {"t": "商", "x": 620, "y": 420, "w": 24, "h": 26},
                    {"t": "城", "x": 646, "y": 420, "w": 24, "h": 26},
                ],
            }
        ],
    }
    chips = split_ocr_raw_into_chips(raw)
    labels = [c.label for c in chips]
    assert labels == ["图鉴", "活动", "商城"], f"Expected 3 split chips, got {labels}"
    assert 120 <= chips[0].cx <= 130
    assert 370 <= chips[1].cx <= 380
    assert 640 <= chips[2].cx <= 650
    print("[PASS] test_split_horizontal_nav_bar")


def test_deduplicate_icon_over_glyph_and_cap() -> None:
    """Overlapping single-char OCR glyph should yield to semantic icon, and max_elements cap must hold."""
    icons = [
        SomElement(id=0, kind="icon", label="关闭按钮(×)", x1=920, y1=40, x2=960, y2=90, cx=940, cy=65, score=0.92),
    ]
    texts = [
        # Overlaps with close_x icon
        SomElement(id=0, kind="text", label="×", x1=926, y1=46, x2=954, y2=84, cx=940, cy=65, score=1.0),
    ] + [
        SomElement(
            id=0,
            kind="text",
            label=f"按钮{i}",
            x1=(i % 5) * 180 + 20,
            y1=(i // 5) * 90 + 140,
            x2=(i % 5) * 180 + 120,
            y2=(i // 5) * 90 + 180,
            cx=(i % 5) * 180 + 70,
            cy=(i // 5) * 90 + 160,
            score=1.0,
        )
        for i in range(30)
    ]

    merged = deduplicate_and_number(texts, icons, max_elements=10)
    assert len(merged) == 10, f"Expected cap at 10, got {len(merged)}"
    assert merged[0].kind == "icon" and merged[0].label == "关闭按钮(×)", f"Icon should be preserved first: {merged[0]}"
    assert all(e.label != "×" for e in merged), "Duplicate OCR '×' should have been suppressed by icon"
    assert [e.id for e in merged] == list(range(1, 11))
    print("[PASS] test_deduplicate_icon_over_glyph_and_cap")


def test_navigator_target_id_resolution_and_fallbacks() -> None:
    """Verify som_lite resolves exact box center from target_id, falls back cleanly on invalid ID, and switches modes."""
    dummy_img = Image.new("RGB", (1280, 720), color=(30, 50, 90))
    mock_ocr = lambda _img: {
        "width": 1280,
        "height": 720,
        "angle": 0.0,
        "lines": [
            {
                "t": "图鉴",
                "words": [
                    {"t": "图", "x": 1000, "y": 600, "w": 40, "h": 40},
                    {"t": "鉴", "x": 1042, "y": 600, "w": 40, "h": 40},
                ],
            }
        ],
    }
    mock_icons = lambda _img: [
        SomElement(id=0, kind="icon", label="关闭按钮(×)", x1=920, y1=30, x2=970, y2=90, cx=945, cy=60, score=0.95)
    ]

    # Case 1: Model picks target_id=2 ("图鉴") while returning deliberately noisy x/y; SoM must snap to exact box center!
    client1 = _DummyClient(
        {
            "screen_name": "主城",
            "observation": "看到图鉴按钮",
            "action": "tap",
            "target_id": 2,
            "x": 111,
            "y": 222,
            "reason": "点击图鉴入口",
            "should_audit": True,
        }
    )
    nav1 = VisionNavigator(client1, vision_mode="som_lite")
    dec1 = nav1.decide(
        raw_img=dummy_img,
        goal="进入图鉴",
        step_index=1,
        max_steps=5,
        history=[],
        visited_screens=[],
        _ocr_raw_provider=mock_ocr,
        _icon_provider=mock_icons,
    )
    assert dec1.vision_mode == "som_lite"
    assert dec1.target_id == 2 and dec1.target_label == "图鉴"
    assert 805 <= dec1.x <= 820 and 855 <= dec1.y <= 870, f"Expected exact OCR center, got ({dec1.x}, {dec1.y})"
    assert "[2] (文字) 图鉴" in client1.last_user_prompt
    assert "[1] (图标) 关闭按钮(×)" in client1.last_user_prompt

    # Case 2: Model hallucinates out-of-range target_id=99 -> safe fallback to model's grid (x, y)
    client2 = _DummyClient(
        {
            "screen_name": "主城",
            "observation": "尝试点击未标框元素",
            "action": "tap",
            "target_id": 99,
            "x": 420,
            "y": 530,
            "reason": "点击3D鱼模型",
            "should_audit": True,
        }
    )
    nav2 = VisionNavigator(client2, vision_mode="som_lite")
    dec2 = nav2.decide(
        raw_img=dummy_img,
        goal="点3D模型",
        step_index=1,
        max_steps=5,
        history=[],
        visited_screens=[],
        _ocr_raw_provider=mock_ocr,
        _icon_provider=mock_icons,
    )
    assert dec2.target_id is None and dec2.target_label == ""
    assert (dec2.x, dec2.y) == (420, 530)

    # Case 3: Grid and Raw modes do NOT inject SoM element tables
    for mode in ("grid", "raw"):
        c = _DummyClient(
            {
                "screen_name": "主城",
                "observation": "ok",
                "action": "tap",
                "x": 300,
                "y": 400,
                "reason": "test",
                "should_audit": True,
            }
        )
        nav = VisionNavigator(c, vision_mode=mode)
        dec = nav.decide(raw_img=dummy_img, goal="test", step_index=1, max_steps=5, history=[], visited_screens=[])
        assert dec.vision_mode == mode
        assert "target_id" not in c.last_system_prompt
        assert (dec.x, dec.y) == (300, 400)

    print("[PASS] test_navigator_target_id_resolution_and_fallbacks")


def test_build_som_overlay_smoke() -> None:
    """Smoke-test overlay rendering produces valid RGB image of bounded size."""
    img = Image.new("RGB", (2400, 1080), color=(20, 40, 70))
    res = build_som_overlay(
        img,
        enable_ocr=True,
        enable_icons=True,
        _ocr_raw_provider=lambda _im: {
            "width": 1600,
            "height": 720,
            "angle": 0.0,
            "lines": [{"t": "分享", "words": [{"t": "分", "x": 1200, "y": 600, "w": 30, "h": 30}, {"t": "享", "x": 1232, "y": 600, "w": 30, "h": 30}]}],
        },
        _icon_provider=lambda _im: [
            SomElement(id=0, kind="icon", label="帮助说明(?)", x1=120, y1=40, x2=160, y2=95, cx=140, cy=68, score=0.88)
        ],
    )
    assert res.overlay_image.mode == "RGB"
    assert max(res.overlay_image.size) == 1280
    assert len(res.elements) == 2
    print("[PASS] test_build_som_overlay_smoke")


def test_playbook_l2b_self_heal_uses_valid_navigator_signature() -> None:
    """Regression test: playbook_runner._try_self_heal_popup must pass valid kwargs to VisionNavigator.decide."""
    from unittest.mock import patch
    from engine.playbook_runner import _try_self_heal_popup

    class _FakeDriver:
        def __init__(self):
            self.taps = []
            self.backs = 0

        def screencap(self, max_age_sec: float = 0.0):
            return Image.new("RGB", (1280, 720), color=(15, 25, 45))

        def tap_norm(self, x: int, y: int):
            self.taps.append((x, y))

        def press_back(self):
            self.backs += 1

    class _EmptyOcr:
        def recognize_raw(self, _img):
            return {"width": 1280, "height": 720, "angle": 0.0, "lines": []}

        def find_text(self, *_args, **_kwargs):
            return None

    # 1) Tap path via L2-B VLM takeover
    drv_tap = _FakeDriver()
    client_tap = _DummyClient(
        {
            "screen_name": "弹窗",
            "observation": "出现活动弹窗",
            "action": "tap",
            "target_id": None,
            "x": 910,
            "y": 115,
            "reason": "关闭意外弹窗",
            "should_audit": False,
        }
    )
    nav_tap = VisionNavigator(client_tap, vision_mode="grid")
    with patch("brain.local_ocr.get_ocr_engine", return_value=_EmptyOcr()), patch(
        "brain.icon_matcher.find_icon", return_value=None
    ), patch("engine.playbook_runner.time.sleep", return_value=None):
        note = _try_self_heal_popup(drv_tap, nav_tap, "图鉴")
    assert note is not None and "L2-B VLM 大脑接管" in note and "(910,115)" in note, f"Unexpected note: {note}"
    assert drv_tap.taps == [(910, 115)], f"Expected tap (910,115), got {drv_tap.taps}"

    # 2) Back path via L2-B VLM takeover
    drv_back = _FakeDriver()
    client_back = _DummyClient(
        {
            "screen_name": "二级页",
            "observation": "需返回上层",
            "action": "back",
            "reason": "返回上级页面",
            "should_audit": False,
        }
    )
    nav_back = VisionNavigator(client_back, vision_mode="grid")
    with patch("brain.local_ocr.get_ocr_engine", return_value=_EmptyOcr()), patch(
        "brain.icon_matcher.find_icon", return_value=None
    ), patch("engine.playbook_runner.time.sleep", return_value=None):
        note_back = _try_self_heal_popup(drv_back, nav_back, "主城")
    assert note_back is not None and "返回(BACK)" in note_back
    assert drv_back.backs == 1
    print("[PASS] test_playbook_l2b_self_heal_uses_valid_navigator_signature")


if __name__ == "__main__":
    test_split_horizontal_nav_bar()
    test_deduplicate_icon_over_glyph_and_cap()
    test_navigator_target_id_resolution_and_fallbacks()
    test_build_som_overlay_smoke()
    test_playbook_l2b_self_heal_uses_valid_navigator_signature()
    print("\nALL SOM TESTS PASSED.")
