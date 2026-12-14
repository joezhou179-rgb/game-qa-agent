"""Benchmark company proxy models on real QA text-reasoning & vision-auditing tasks.

Reads OPENAI_BASE_URL and OPENAI_API_KEY strictly from `.env.local` (NEVER prints keys!).
Tests representative models concurrently on:
  1. Text JSON QA task (mini case divergence + strict JSON compliance + latency)
  2. Vision QA task (real game screenshot with known 'Development Build' poster watermark)

Usage:
  py scripts/bench_proxy_models.py
  py scripts/bench_proxy_models.py --models qwen4-max,deepseek-v4-pro,gemini-3.8-flash
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from brain.gemini_client import GeminiClient, VisionApiError
from brain.grid_overlay import image_to_jpeg_bytes
from brain.visual_auditor import AUDIT_SYSTEM_PROMPT


DEFAULT_CANDIDATES = [
    "qwen4-max",
    "qwen3.8-flash",
    "deepseek-v4-pro",
    "deepseek-v4-1-flash",
    "deepseek-v4-flash-vision-exp",
    "gemini-4-neon",
    "gemini-4-argon",
    "gemini-3.8-flash",
    "claude-sonnet-5-5",
    "claude-haiku-5-5",
    "gpt-6.2-astra",
    "gpt-6.1-terra",
    "glm-5.4",
    "kimi-k3.1-pro",
]

MINI_TEXT_SYS = (
    "你是资深手游 QA 架构师。请严格返回合法 JSON，不要输出多余说明。\n"
    'JSON 格式：{"cases":[{"id":"TC-1","dim":"落盘闭环|边界|异常日志","title":"...","check":"..."}]}'
)
MINI_TEXT_USER = (
    "需求：图鉴已捕获鱼支持『保存本地』和『抖音分享』，未捕获不显示按钮。\n"
    "请拆出 5 条高价值原子用例，必须包含：相册原图落盘校验、未捕获隐藏、未安装抖音/静默 logcat 报错、防连点。\n"
    "严格返回 JSON。"
)


def _find_sample_image() -> Path | None:
    preferred = ROOT / "runs" / "audit_20261205_111651" / "images" / "img_003_03_normal_share_poster.png"
    if preferred.exists():
        return preferred
    for p in sorted((ROOT / "runs").rglob("*.png")):
        if not p.stem.endswith("_grid"):
            return p
    return None


def _short_err(err: Exception) -> str:
    s = str(err).replace("\n", " ").strip()
    if "configured price" in s:
        return "503未配置价格(不可用)"
    if "HTTP 400" in s:
        return "400参数/不支持图:" + s[s.find("HTTP 400") + 9 : s.find("HTTP 400") + 65]
    if "HTTP 403" in s or "HTTP 401" in s:
        return "401/403无权限"
    if "HTTP 404" in s:
        return "404模型不存在"
    if "HTTP 429" in s:
        return "429限流"
    if "HTTP 503" in s or "HTTP 502" in s:
        return "502/503上游不可用:" + s[:60]
    return s[:75]


def bench_one_model(model: str, img_bytes: bytes | None, timeout: float) -> Dict[str, Any]:
    cli = GeminiClient(provider="openai", model=model, timeout=timeout)
    res: Dict[str, Any] = {
        "model": model,
        "text_ok": False,
        "text_sec": None,
        "text_cases": 0,
        "text_hit_logcat": False,
        "text_err": "",
        "vision_ok": False,
        "vision_sec": None,
        "vision_issues": 0,
        "vision_hit_watermark": False,
        "vision_summary": "",
        "vision_err": "",
    }

    # 1. Text JSON QA benchmark (omit tight max_tokens so reasoning models don't truncate content)
    t0 = time.time()
    try:
        data = cli.generate_json(MINI_TEXT_SYS, MINI_TEXT_USER, images_jpeg=None, temperature=0.1)
        res["text_sec"] = round(time.time() - t0, 1)
        cases = data.get("cases") or []
        res["text_cases"] = len(cases) if isinstance(cases, list) else 0
        blob = json.dumps(data, ensure_ascii=False).lower()
        res["text_hit_logcat"] = ("logcat" in blob) or ("日志" in blob) or ("报错" in blob)
        res["text_ok"] = res["text_cases"] >= 3
        if not res["text_ok"]:
            res["text_err"] = f"用例数不足({res['text_cases']})"
    except Exception as e:
        res["text_sec"] = round(time.time() - t0, 1)
        res["text_err"] = _short_err(e)

    # Skip vision if text failed with 503/401/403/404 (model unavailable on proxy)
    if not res["text_ok"] and any(k in res["text_err"] for k in ("503", "401", "403", "404")):
        res["vision_err"] = "跳过(模型不可用)"
        return res

    # 2. Vision QA benchmark
    if img_bytes:
        t1 = time.time()
        try:
            vprompt = (
                "当前界面名称：03_normal_share_poster.png\n"
                "本次专项关注点：重点检查分享海报白框内是否混入测试/开发水印、UI遮挡或裁切。\n"
                "请按质检清单审查这张原始截图，严格返回 JSON。"
            )
            vdata = cli.generate_json(AUDIT_SYSTEM_PROMPT, vprompt, images_jpeg=[img_bytes], temperature=0.1)
            res["vision_sec"] = round(time.time() - t1, 1)
            issues = vdata.get("issues") or []
            res["vision_issues"] = len(issues) if isinstance(issues, list) else 0
            res["vision_summary"] = str(vdata.get("screen_summary") or "")[:55]
            vblob = json.dumps(vdata, ensure_ascii=False).lower()
            res["vision_hit_watermark"] = ("development" in vblob) or ("水印" in vblob) or ("build" in vblob)
            res["vision_ok"] = True
        except Exception as e:
            res["vision_sec"] = round(time.time() - t1, 1)
            res["vision_err"] = _short_err(e)

    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="实测各 OpenAI 兼容模型在 QA 文本发散与视觉审片上的可用性、速度与准确度")
    ap.add_argument("--models", default="", help="逗号分隔的待测模型名，留空使用内置代表清单")
    ap.add_argument("--workers", type=int, default=8, help="并发测试线程数（默认 8）")
    ap.add_argument("--timeout", type=float, default=25.0, help="单次请求超时秒数（默认 25）")
    ap.add_argument("--out", default="", help="可选：保存 JSON 测评结果路径")
    args = ap.parse_args()

    candidates = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else list(DEFAULT_CANDIDATES)
    img_path = _find_sample_image()
    img_bytes = None
    if img_path:
        img = Image.open(img_path).convert("RGB")
        img_bytes = image_to_jpeg_bytes(img, max_dim=1024, quality=85)
        print(f"[Bench] 视觉测试样本: {img_path.name} ({len(img_bytes)//1024} KB)", flush=True)
    else:
        print("[Bench] 未找到本地测试截图，仅测文本能力", flush=True)

    print(f"[Bench] 待测模型数: {len(candidates)} | 并发: {args.workers} | 超时: {args.timeout}s\n", flush=True)

    results_by_name: Dict[str, Dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(bench_one_model, m, img_bytes, args.timeout): m for m in candidates}
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            results_by_name[r["model"]] = r
            t_str = f"OK {r['text_sec']}s ({r['text_cases']}条)" if r["text_ok"] else f"FAIL({r['text_err']})"
            v_str = (
                f"OK {r['vision_sec']}s (异常={r['vision_issues']}, 水印={'命中' if r['vision_hit_watermark'] else '未中'})"
                if r["vision_ok"]
                else f"FAIL({r['vision_err']})"
            )
            print(f"  {r['model']:30s} | 文本: {t_str:24s} | 视觉: {v_str}", flush=True)

    results = [results_by_name[m] for m in candidates if m in results_by_name]

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[Bench] 详细 JSON 已写入: {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
