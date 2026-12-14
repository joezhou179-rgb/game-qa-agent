"""Safe local model inspector for OpenAI-compatible API endpoints.

Reads OPENAI_BASE_URL and OPENAI_API_KEY strictly from local `.env.local` (NEVER prints keys!),
queries `GET /models`, and highlights vision-capable models suitable for mobile game QA.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from brain.gemini_client import GeminiClient, VisionApiError


VISION_HINTS = ("gemini", "vl", "vision", "gpt-4o", "gpt-5", "claude-3.5", "claude-3.7", "claude-sonnet-4", "claude-4", "doubao", "glm-4v", "pixtral")


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="", help="Optional base URL override")
    args = ap.parse_args()
    cli = GeminiClient(provider="openai", base_url=args.base_url)
    if not cli.api_key or not cli.base_url:
        print("[提示] 请先在本地 .env.local 中添加以下两行（切勿把 Key 发进聊天框）：")
        print("  OPENAI_BASE_URL=https://api.example.com/v1")
        print("  OPENAI_API_KEY=your_api_key_here")
        return 1

    print(f"[ProxyCheck] 中转地址: {cli.base_url} (Key 已从本地 .env.local 安全加载，不回显)")
    try:
        models = cli.list_models()
    except VisionApiError as e:
        print(f"[失败] 无法拉取模型列表: {e}")
        return 1

    print(f"[ProxyCheck] 该 Key 共支持 {len(models)} 个模型：")
    vision_cands = [m for m in models if any(k in m.lower() for k in VISION_HINTS)]
    if vision_cands:
        print("\n★ 疑似支持视觉看图的候选模型：")
        for m in vision_cands:
            print(f"  - {m}")
    print("\n全部模型列表：")
    for m in models:
        print(f"  - {m}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
