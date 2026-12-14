"""Autonomous visual navigation agent (Human-on-the-Loop, zero game-code intrusion).

Supports 3 configurable spatial grounding modes (inspired by modl.ai visual-grounding):
  - `som_lite` (default): Lightweight Set-of-Mark (local OCR + local icon boxes + fallback grid)
  - `grid`: 0..1000 normalized coordinate grid overlay only
  - `raw`: Pure raw screenshot baseline
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from PIL import Image

from brain.gemini_client import GeminiClient
from brain.grid_overlay import draw_coordinate_grid, image_to_jpeg_bytes
from brain.som_overlay import SomElement, SomResult, build_som_overlay


VALID_VISION_MODES = ("som_lite", "grid", "raw")


NAV_SYSTEM_PROMPT_GRID = """你是一名顶级的移动端游戏无人值守自动化测试 Agent。
你的职责是在**零人工干预**的前提下，自主操作安卓手机上的游戏，按测试目标有条理地探索各个界面，并在发现异常时保持冷静、自动绕开弹窗或自愈恢复。

你会看到一张叠加了 0~1000 归一化坐标网格的当前游戏截图（X 轴从左 0 到右 1000，Y 轴从上 0 到下 1000）。

操作原则：
1. **严格参考图上的黄/青色坐标网格刻度**来给出精确的 (x, y) 坐标，务必点在按钮正中心。
2. **自主清障**：如果弹出公告、签到、促销礼包、新手提示、奖励领取弹窗，优先点击关闭按钮（× / 返回 / 确认 / 空白处）以继续主线探索。
3. **禁止支付与危险操作**：绝对不要点击真实充值/支付确认按钮、删除账号、退出登录、解散公会等不可逆操作。
4. **避免原地打转**：查看历史记录，优先探索尚未进入过的入口；某个子模块逛完 2~3 个子页后，主动点左上角返回/关闭按钮回到上层去逛下一个模块。
5. **Loading 处理**：如果界面正在加载转圈、切换场景动画中，返回 action="wait"，并且 should_audit=false。
6. **卡死应对**：如果历史提示画面连续多步无变化，说明刚才点击的区域无效或卡住了，换一个明显的关闭/返回按钮，或者返回 action="back"。
7. 当测试目标已充分覆盖或所有核心模块都已逛完时，返回 action="done"。

你必须严格输出 JSON 对象，包含以下字段：
{
  "screen_name": "当前界面简短中文名（如 主城 / 图鉴 / 活动中心 / 弹窗 / Loading）",
  "observation": "一句话概括当前页面能看到的主要内容",
  "action": "tap | swipe | back | wait | done",
  "x": 500,
  "y": 500,
  "x2": 500,
  "y2": 300,
  "reason": "执行该操作的简短意图（说明点了什么按钮或为何返回）",
  "should_audit": true
}
说明：
- action="tap" 时必须提供精确的 x, y (0~1000整数)；
- action="swipe" 时必须提供起点 x, y 和终点 x2, y2 (0~1000整数)；
- action="back" / "wait" / "done" 时 x, y 可填 0；
- should_audit 为 true 表示当前画面稳定且值得做一次视觉/UI/模型质检；如果是 Loading 或过渡黑屏则设为 false。
"""

NAV_SYSTEM_PROMPT_SOM = """你是一名顶级的移动端游戏无人值守自动化测试 Agent。
你的职责是在**零人工干预**的前提下，自主操作安卓手机上的游戏，按测试目标有条理地探索各个界面，并在发现异常时保持冷静、自动绕开弹窗或自愈恢复。

你会看到一张叠加了**编号标框（Set-of-Mark）**与 0~1000 归一化参考网格的游戏截图，同时文本中提供了所有编号框的清单（青色框为文字、洋红框为常用图标）。

操作原则：
1. **优先使用 target_id 精确点击**：如果目标按钮/文字/图标已经被标上编号 `[N]`，请直接返回 `"target_id": N`（系统会自动精确点击该框正中心，比手估坐标更准）。
2. **未标框目标走网格兜底**：如果目标不在编号清单中（如 3D 场景元素或未收录的小图标），将 `"target_id"` 设为 `null`，并结合 0~1000 坐标网格给出精确的 `(x, y)`。
3. **自主清障**：如果弹出公告、签到、促销礼包、新手提示、奖励领取弹窗，优先点击关闭按钮（× / 返回 / 确认 / 空白处）以继续主线探索。
4. **禁止支付与危险操作**：绝对不要点击真实充值/支付确认按钮、删除账号、退出登录、解散公会等不可逆操作。
5. **避免原地打转**：查看历史记录，优先探索尚未进入过的入口；某个子模块逛完 2~3 个子页后，主动点左上角返回/关闭按钮回到上层去逛下一个模块。
6. **Loading 处理**：如果界面正在加载转圈、切换场景动画中，返回 action="wait"，并且 should_audit=false。
7. **卡死应对**：如果历史提示画面连续多步无变化，说明刚才点击的区域无效或卡住了，换一个明显的关闭/返回按钮，或者返回 action="back"。
8. 当测试目标已充分覆盖或所有核心模块都已逛完时，返回 action="done"。

你必须严格输出 JSON 对象，包含以下字段：
{
  "screen_name": "当前界面简短中文名（如 主城 / 图鉴 / 活动中心 / 弹窗 / Loading）",
  "observation": "一句话概括当前页面能看到的主要内容",
  "action": "tap | swipe | back | wait | done",
  "target_id": 3,
  "x": 500,
  "y": 500,
  "x2": 500,
  "y2": 300,
  "reason": "执行该操作的简短意图（说明点了什么按钮或为何返回）",
  "should_audit": true
}
说明：
- action="tap" 时：优先填写清单中存在的整数 `target_id`；只有清单里确实没有该目标时才填 `target_id: null` 并提供精确 `x, y` (0~1000整数)；
- action="swipe" 时：`target_id` 填 `null`，并提供起点 `x, y` 和终点 `x2, y2` (0~1000整数)；
- action="back" / "wait" / "done" 时：`target_id` 填 `null`，`x, y` 填 0；
- should_audit 为 true 表示当前画面稳定且值得做一次视觉/UI/模型质检；如果是 Loading 或过渡黑屏则设为 false。
"""

NAV_SYSTEM_PROMPT_RAW = """你是一名顶级的移动端游戏无人值守自动化测试 Agent。
你的职责是在**零人工干预**的前提下，自主操作安卓手机上的游戏，按测试目标有条理地探索各个界面，并在发现异常时保持冷静、自动绕开弹窗或自愈恢复。

你会看到一张原始游戏截图。请使用 0~1000 归一化坐标（X 轴从左 0 到右 1000，Y 轴从上 0 到下 1000）指定操作位置。

操作原则：
1. 仔细估算按钮正中心的 (x, y) 归一化坐标。
2. 自主清障：遇到公告、签到、促销礼包、新手提示弹窗，优先点击关闭按钮（× / 返回 / 确认 / 空白处）。
3. 禁止支付与危险操作：绝对不要点击真实充值/支付确认按钮、删除账号、退出登录、解散公会等不可逆操作。
4. 避免原地打转；Loading 时返回 action="wait" 且 should_audit=false；卡死时改点返回或 action="back"；目标完成返回 action="done"。

你必须严格输出 JSON 对象：
{
  "screen_name": "当前界面简短中文名",
  "observation": "一句话概括当前页面主要内容",
  "action": "tap | swipe | back | wait | done",
  "x": 500,
  "y": 500,
  "x2": 500,
  "y2": 300,
  "reason": "执行该操作的简短意图",
  "should_audit": true
}
"""

# Backward compatibility alias
NAV_SYSTEM_PROMPT = NAV_SYSTEM_PROMPT_GRID


@dataclass
class NavDecision:
    screen_name: str
    observation: str
    action: str  # tap | swipe | back | wait | done
    x: int = 0
    y: int = 0
    x2: int = 0
    y2: int = 0
    reason: str = ""
    should_audit: bool = True
    target_id: Optional[int] = None
    target_label: str = ""
    vision_mode: str = "grid"


def normalize_vision_mode(mode: Optional[str], default: str = "som_lite") -> str:
    m = str(mode or "").strip().lower()
    if m in VALID_VISION_MODES:
        return m
    return default if default in VALID_VISION_MODES else "som_lite"


class VisionNavigator:
    """Decides the next autonomous action using configurable spatial grounding (`som_lite` / `grid` / `raw`)."""

    def __init__(
        self,
        client: GeminiClient,
        vision_mode: str = "som_lite",
        som_config: Optional[Dict[str, Any]] = None,
    ):
        self.client = client
        self.vision_mode = normalize_vision_mode(vision_mode)
        self.som_config = dict(som_config or {})

    def decide(
        self,
        raw_img: Image.Image,
        goal: str,
        step_index: int,
        max_steps: int,
        history: List[str],
        visited_screens: List[str],
        stall_count: int = 0,
        grid_save_path: Optional[str] = None,
        _ocr_raw_provider: Optional[Callable[[Image.Image], dict]] = None,
        _icon_provider: Optional[Callable[[Image.Image], List[SomElement]]] = None,
    ) -> NavDecision:
        som_res: Optional[SomResult] = None
        if self.vision_mode == "som_lite":
            som_res = build_som_overlay(
                raw_img,
                enable_ocr=bool(self.som_config.get("enable_ocr", True)),
                enable_icons=bool(self.som_config.get("enable_icons", True)),
                include_grid=bool(self.som_config.get("include_grid", True)),
                max_elements=int(self.som_config.get("max_elements", 45) or 45),
                icon_threshold=float(self.som_config.get("icon_threshold", 0.90) or 0.90),
                _ocr_raw_provider=_ocr_raw_provider,
                _icon_provider=_icon_provider,
            )
            vis_img = som_res.overlay_image
            sys_prompt = NAV_SYSTEM_PROMPT_SOM
        elif self.vision_mode == "raw":
            vis_img = raw_img.convert("RGB")
            sys_prompt = NAV_SYSTEM_PROMPT_RAW
        else:
            vis_img = draw_coordinate_grid(raw_img)
            sys_prompt = NAV_SYSTEM_PROMPT_GRID

        if grid_save_path:
            vis_img.save(grid_save_path, format="PNG")
        jpeg_bytes = image_to_jpeg_bytes(vis_img, max_dim=1280, quality=85)

        recent_hist = "\n".join(history[-8:]) if history else "（这是第 1 步，尚无历史）"
        visited_str = "、".join(visited_screens[-15:]) if visited_screens else "无"
        stall_warn = (
            f"\n⚠️ 警告：画面已连续 {stall_count} 步几乎无变化！请勿重复点击同一位置，请改点明显的返回/关闭按钮，或直接执行 action='back'。"
            if stall_count >= 1
            else ""
        )

        som_section = f"\n{som_res.prompt_text}\n" if som_res is not None else ""
        if self.vision_mode == "som_lite":
            tail_hint = "请观察带编号标框的截图，优先通过 target_id 精确点击目标（未标框再结合网格给 x, y），输出 JSON 决策。"
        elif self.vision_mode == "raw":
            tail_hint = "请观察原始截图，给出下一步 JSON 决策（坐标为 0~1000 归一化值）。"
        else:
            tail_hint = "请观察截图（结合 0~1000 网格刻度），给出下一步 JSON 决策。"

        user_prompt = (
            f"测试总目标：{goal}\n"
            f"当前进度：第 {step_index} / {max_steps} 步\n"
            f"已访问过的界面：{visited_str}\n"
            f"最近操作历史：\n{recent_hist}{stall_warn}"
            f"{som_section}\n"
            f"{tail_hint}"
        )

        data = self.client.generate_json(
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            images_jpeg=[jpeg_bytes],
            temperature=0.2,
        )

        action = str(data.get("action", "wait")).strip().lower()
        if action not in ("tap", "swipe", "back", "wait", "done"):
            action = "wait"

        def _clamp(val, default=500) -> int:
            try:
                return max(0, min(1000, int(round(float(val)))))
            except Exception:
                return default

        x = _clamp(data.get("x", 0), 0)
        y = _clamp(data.get("y", 0), 0)
        x2 = _clamp(data.get("x2", 0), 0)
        y2 = _clamp(data.get("y2", 0), 0)

        resolved_target_id: Optional[int] = None
        resolved_target_label = ""
        if action == "tap" and som_res is not None:
            raw_tid = data.get("target_id")
            if raw_tid is not None and str(raw_tid).strip() != "":
                try:
                    tid = int(str(raw_tid).strip().lstrip("#[]"))
                except Exception:
                    tid = None
                hit = som_res.lookup(tid)
                if hit is not None:
                    resolved_target_id = hit.id
                    resolved_target_label = hit.label
                    x = hit.cx
                    y = hit.cy

        return NavDecision(
            screen_name=str(data.get("screen_name") or "未知界面").strip(),
            observation=str(data.get("observation") or "").strip(),
            action=action,
            x=x,
            y=y,
            x2=x2,
            y2=y2,
            reason=str(data.get("reason") or "").strip(),
            should_audit=bool(data.get("should_audit", True)),
            target_id=resolved_target_id,
            target_label=resolved_target_label,
            vision_mode=self.vision_mode,
        )
