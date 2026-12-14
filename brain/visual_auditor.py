"""Two-tier visual & runtime QA auditor (deterministic pixel sentinels + Gemini VLM review)."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from PIL import Image

from brain.gemini_client import GeminiClient
from brain.grid_overlay import PixelHealth, analyze_pixel_health, image_to_jpeg_bytes


# Deterministic LQA patterns: raw localization keys & unreplaced placeholders.
_RAW_KEY_RE = re.compile(r"\b(?:UI_TXT|TXT|STR|LANG|LOC|CFG)_[A-Za-z0-9_]{2,}\b|\{\d+\}|%[sd]|#\d{5,}")
_HANZI_RE = re.compile(r"[\u4e00-\u9fff]{2,}")

# Non-CJK target languages where >=2 consecutive Hanzi chars strongly indicate untranslated leakage.
NON_CJK_LQA_LANGS = frozenset({"en", "th", "vi", "es", "pt", "fr", "de", "id", "ru", "ar", "tr"})
LQA_LANG_LABELS: Dict[str, str] = {
    "en": "English (英文)",
    "ja": "Japanese (日文)",
    "ko": "Korean (韩文)",
    "th": "Thai (泰文)",
    "vi": "Vietnamese (越南文)",
    "zh-tw": "Traditional Chinese (繁体中文)",
    "es": "Spanish (西班牙文)",
    "pt": "Portuguese (葡萄牙文)",
    "fr": "French (法文)",
    "de": "German (德文)",
    "id": "Indonesian (印尼文)",
    "ru": "Russian (俄文)",
}

LQA_EXTRA_PROMPT = """
【多语言 / 海外版 LQA 专项审查指令】
当前界面目标语言为：{lang_label}。请在常规视觉审查之外，重点严查以下本地化缺陷（category 统一填 Localization 或 UILayout）：
1. **文字爆框与截断**：外文翻译过长导致按钮文字超出边框、被裁切、强制挤成两行压住相邻控件或重叠。
2. **漏翻与源语残留**：目标语言非中文时，界面出现残留简体中文（忽略测试包角落调试水印/时间戳/UID）；繁体版出现明显简体字或混杂英文未翻译段落。
3. **裸 Key 与占位符**：出现 `{0}`、`%s`、`UI_TXT_xxx`、`#10023` 或换行符 `\\n` 裸露。
4. **排版与格式异常**：泰语/阿拉伯语等语种声调符号被顶切/底切，数字/货币符号/日期格式明显错乱。
"""


def run_lqa_text_sentinels(
    raw_img: Image.Image,
    target_lang: str,
    *,
    ocr_engine: Optional[object] = None,
    ignore_watermark_patterns: Tuple[str, ...] = ("development", "build", "fps"),
) -> List[dict]:
    """Zero-token local OCR LQA check for raw localization keys, placeholders, and CJK leakage."""
    lang = (target_lang or "").strip().lower()
    if not lang:
        return []
    from brain.local_ocr import get_ocr_engine

    ocr = ocr_engine or get_ocr_engine()
    lines = ocr.find_all_lines(raw_img)
    issues: List[dict] = []
    raw_key_hits: List[str] = []
    cjk_leaks: List[str] = []

    for ln in lines:
        txt = str(ln.line_text or ln.text or "").strip()
        if not txt:
            continue
        low = txt.lower()
        if any(w in low for w in ignore_watermark_patterns):
            continue
        # Ignore bottom-right debug build timestamp corner (cx > 860 and cy > 900)
        if ln.cx > 860 and ln.cy > 900:
            continue
        m_key = _RAW_KEY_RE.search(txt)
        if m_key:
            raw_key_hits.append(f"'{m_key.group(0)}' (in '{txt[:30]}' @({ln.cx},{ln.cy}))")
        if lang in NON_CJK_LQA_LANGS:
            m_cn = _HANZI_RE.search(txt)
            if m_cn:
                cjk_leaks.append(f"'{m_cn.group(0)}' @({ln.cx},{ln.cy})")

    if raw_key_hits:
        issues.append(
            {
                "severity": "P1",
                "source": "lqa_ocr",
                "category": "Localization",
                "title": f"LQA 检出 {len(raw_key_hits)} 处未替换 Key/占位符",
                "description": "本地 OCR 命中疑似裸本地化 Key 或占位符：" + "; ".join(raw_key_hits[:6]),
                "confidence": "high",
            }
        )
    if cjk_leaks:
        issues.append(
            {
                "severity": "P1",
                "source": "lqa_ocr",
                "category": "Localization",
                "title": f"LQA({lang}) 检出 {len(cjk_leaks)} 处疑似中文漏翻残留",
                "description": f"目标语言为 {LQA_LANG_LABELS.get(lang, lang)}，但本地 OCR 检测到连续中文字符：" + "; ".join(cjk_leaks[:6]),
                "confidence": "high",
            }
        )
    return issues


AUDIT_SYSTEM_PROMPT = """你是一名极其严谨、反误报的资深手游视觉与体验质检专家。
你的任务是审查一张真实手机游戏截图，找出**肉眼明确可见的视觉、3D 模型、UI 布局或本地化缺陷**。

重点审查清单（仅在明确看到问题时才报告）：
1. **3D 模型与渲染异常**（category: ModelRender）：
   - 黑模（模型全黑无光照）、紫模/粉红块（Shader 或材质丢失）、贴图明显错乱或空白；
   - 3D 展示模型被显示区域明显裁切出框（比如鱼头/鱼尾/角色头部被硬切掉）；
   - 明显穿模（手穿鱼身、物体互相穿透）、模型过小看不清或过大遮挡关键 UI。
2. **UI 布局与遮挡异常**（category: UILayout）：
   - 文字被截断（如按钮字超出边框）、两段文字互相重叠、图标与文字叠在一起；
   - 弹窗错位、黑边/白块占位图、列表显示空白但应该有内容。
3. **多语言与文案异常**（category: Localization）：
   - 出现未翻译的原始文本 Key（例如 `UI_TXT_xxx`、`#10023`、`{0}` 占位符未替换）；
   - 在非中文界面夹杂明显漏翻文字，或外文过长导致严重爆框。

严格反误报原则（非常重要！）：
- **宁缺毋滥**：不确定的细节、正常的深海/夜晚偏暗风格、半透明特效光晕、艺术字阴影，**一律不要报**。
- **忽略测试包调试信息**：屏幕角落的测试构建水印/版本号/时间戳/UID/FPS 帧率浮标（如 `Development Build`、角落数字 `60`、`2026/xx/xx` 等）属于研发测试包自带浮层，即使叠在 UI 边缘也**绝不要**报为 UI 遮挡 Bug。
- **区分可滚动列表边缘提示**：长列表边缘用于提示“下方还有内容/奖励”的半透明悬浮引导条（如带向下箭头的提示）若未遮挡核心操作按钮，通常属于设计预期，不要误报为 P1/P2 遮挡；只有弹窗主面板、核心功能栏（如分享栏）与底层文字互相叠压难以辨认时才报告。
- 只报告如果提交给研发，研发一眼就会承认是 Bug 的问题。

必须严格输出 JSON：
{
  "passed": true,
  "screen_summary": "一句话描述画面内容",
  "issues": [
    {
      "severity": "P1 或 P2",
      "category": "ModelRender | UILayout | Localization | Other",
      "title": "简短问题标题（15字以内）",
      "description": "具体位置和现象描述，方便测试人员一眼复核",
      "confidence": "high 或 medium"
    }
  ]
}
没有明确缺陷时，返回 `"passed": true, "issues": []`。
"""


class VisualAuditor:
    """Combines free local pixel sentinels with Gemini multimodal visual auditing."""

    def __init__(self, client: Optional[GeminiClient] = None, custom_focus: str = "", lqa_lang: str = ""):
        self.client = client
        self.custom_focus = custom_focus.strip()
        self.lqa_lang = (lqa_lang or "").strip().lower()

    def run_pixel_checks(
        self,
        raw_img: Image.Image,
        prev_img: Optional[Image.Image] = None,
    ) -> PixelHealth:
        px = analyze_pixel_health(raw_img, prev_img=prev_img)
        if self.lqa_lang:
            try:
                px.issues.extend(run_lqa_text_sentinels(raw_img, self.lqa_lang))
            except Exception:
                pass
        return px

    def run_vlm_audit_detail(
        self,
        raw_img: Image.Image,
        screen_name: str = "",
        extra_hint: str = "",
    ) -> dict:
        """Run VLM visual audit and keep both screen_summary and normalized issues."""
        if self.client is None or not self.client.is_configured():
            return {"passed": True, "screen_summary": "", "issues": []}

        jpeg_bytes = image_to_jpeg_bytes(raw_img, max_dim=1280, quality=88)
        focus_block = ""
        if self.lqa_lang:
            lang_label = LQA_LANG_LABELS.get(self.lqa_lang, self.lqa_lang)
            focus_block += "\n" + LQA_EXTRA_PROMPT.format(lang_label=lang_label).strip()
        if self.custom_focus:
            focus_block += f"\n本次专项关注点：{self.custom_focus}"
        if extra_hint:
            focus_block += f"\n补充上下文：{extra_hint}"

        user_prompt = (
            f"当前界面名称：{screen_name or '未标注'}{focus_block}\n"
            "请按质检清单审查这张原始截图（无辅助线），严格返回 JSON。"
        )
        data = self.client.generate_json(
            system_prompt=AUDIT_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            images_jpeg=[jpeg_bytes],
            temperature=0.1,
        )

        out: List[dict] = []
        for item in data.get("issues") or []:
            if not isinstance(item, dict):
                continue
            sev = str(item.get("severity") or "P2").upper()
            if sev not in ("P0", "P1", "P2"):
                sev = "P2"
            out.append(
                {
                    "severity": sev,
                    "source": "vlm",
                    "category": str(item.get("category") or "Other"),
                    "title": str(item.get("title") or "视觉疑似异常").strip(),
                    "description": str(item.get("description") or "").strip(),
                    "confidence": str(item.get("confidence") or "medium").lower(),
                }
            )
        return {
            "passed": bool(data.get("passed", len(out) == 0)) and len(out) == 0,
            "screen_summary": str(data.get("screen_summary") or "").strip(),
            "issues": out,
        }

    def run_vlm_audit(
        self,
        raw_img: Image.Image,
        screen_name: str = "",
        extra_hint: str = "",
    ) -> List[dict]:
        return self.run_vlm_audit_detail(
            raw_img=raw_img,
            screen_name=screen_name,
            extra_hint=extra_hint,
        )["issues"]
