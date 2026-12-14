"""Zero-dependency Gemini multimodal client (supports official Gemini REST & OpenAI-compatible proxies)."""

from __future__ import annotations

import base64
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional


ROOT = Path(__file__).resolve().parent.parent


def _load_local_env() -> None:
    env_path = ROOT / ".env.local"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in ('"', "'"):
            v = v[1:-1]
        if k and k not in os.environ:
            os.environ[k] = v


class VisionApiError(RuntimeError):
    """Raised when the multimodal model request fails."""


class GeminiClient:
    """Calls Gemini or OpenAI-compatible proxy multimodal models via stdlib urllib (zero pip deps)."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gemini-2.5-flash",
        provider: str = "gemini",
        base_url: str = "",
        proxy: str = "",
        timeout: float = 60.0,
        task: str = "",
    ):
        _load_local_env()
        env_base = os.environ.get("OPENAI_BASE_URL", "").strip()
        env_openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
        env_gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()

        task_key = (task or "").strip().lower()
        task_env_candidates: List[str] = []
        if task_key in ("cases", "design", "text"):
            task_env_candidates = ["OPENAI_CASE_MODEL", "OPENAI_TEXT_MODEL"]
        elif task_key in ("report", "summary"):
            task_env_candidates = ["OPENAI_REPORT_MODEL", "OPENAI_TEXT_MODEL"]
        elif task_key in ("vision", "audit"):
            task_env_candidates = ["OPENAI_VISION_MODEL"]
        task_env_candidates.extend(["OPENAI_MODEL", "GEMINI_MODEL"])

        env_model = ""
        for k in task_env_candidates:
            v = os.environ.get(k, "").strip()
            if v:
                env_model = v
                break

        resolved_provider = (provider or "").strip().lower()
        if (not resolved_provider or resolved_provider == "gemini") and not env_gemini_key and env_openai_key and env_base and not (api_key or "").strip():
            resolved_provider = "openai"
        self.provider = resolved_provider or "gemini"

        if self.provider == "openai":
            self.api_key = (api_key or "").strip() or env_openai_key or env_gemini_key
            self.base_url = (base_url or "").strip().rstrip("/") or env_base.rstrip("/")
        else:
            self.api_key = (api_key or "").strip() or env_gemini_key or env_openai_key
            self.base_url = (base_url or "").strip().rstrip("/")

        self.model = (model or "").strip()
        if not self.model or self.model == "gemini-2.5-flash":
            if env_model:
                self.model = env_model
            elif self.provider == "openai":
                self.model = "qwen4-max"
            else:
                self.model = "gemini-2.5-flash"
        self.proxy = proxy.strip() or os.environ.get("HTTPS_PROXY", "").strip() or os.environ.get("HTTP_PROXY", "").strip()
        self.timeout = timeout

    def list_models(self) -> List[str]:
        """Query OpenAI-compatible proxy GET /models (never prints or logs API keys)."""
        if not self.api_key or not self.base_url:
            raise VisionApiError("请先在 .env.local 中配置 OPENAI_BASE_URL 和 OPENAI_API_KEY。")
        url = f"{self.base_url}/models"
        req = urllib.request.Request(
            url,
            headers={"Authorization": f"Bearer {self.api_key}"},
            method="GET",
        )
        opener = self._build_opener()
        try:
            with opener.open(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")
            raise VisionApiError(f"GET /models HTTP {e.code}: {detail[:400]}") from e
        except Exception as e:
            raise VisionApiError(f"GET /models 请求失败: {e}") from e
        items = body.get("data") or []
        return sorted({str(it.get("id")) for it in items if isinstance(it, dict) and it.get("id")})

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def _build_opener(self) -> urllib.request.OpenerDirector:
        handlers = []
        host = (urllib.parse.urlparse(self.base_url).hostname or "").strip().lower() if self.base_url else ""
        is_lan = host in ("localhost", "127.0.0.1") or host.startswith(("192.168.", "10.", "172.16.", "172.17.", "172.18.", "172.19.", "172.2", "172.30.", "172.31."))
        if is_lan:
            # Never route private LAN proxy endpoints through system VPN/HTTP proxy
            handlers.append(urllib.request.ProxyHandler({}))
        elif self.proxy:
            handlers.append(urllib.request.ProxyHandler({"http": self.proxy, "https": self.proxy}))
        return urllib.request.build_opener(*handlers)

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        images_jpeg: Optional[List[bytes]] = None,
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
    ) -> str:
        if not self.api_key:
            raise VisionApiError(
                "未配置 API Key。请在 .env.local 中配置 OPENAI_BASE_URL / OPENAI_API_KEY（或 GEMINI_API_KEY）。"
            )
        if self.provider == "openai":
            return self._call_openai_compat(
                system_prompt,
                user_prompt,
                images_jpeg or [],
                temperature,
                expect_json=False,
                max_tokens=max_tokens,
            )
        return self._call_gemini_rest(
            system_prompt,
            user_prompt,
            images_jpeg or [],
            temperature,
            expect_json=False,
            max_tokens=max_tokens,
        )

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        images_jpeg: Optional[List[bytes]] = None,
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        if not self.api_key:
            raise VisionApiError(
                "未配置 API Key。请在 .env.local 中配置 OPENAI_BASE_URL / OPENAI_API_KEY（或 GEMINI_API_KEY）。"
            )
        if self.provider == "openai":
            raw_text = self._call_openai_compat(
                system_prompt,
                user_prompt,
                images_jpeg or [],
                temperature,
                expect_json=True,
                max_tokens=max_tokens,
            )
        else:
            raw_text = self._call_gemini_rest(
                system_prompt,
                user_prompt,
                images_jpeg or [],
                temperature,
                expect_json=True,
                max_tokens=max_tokens,
            )
        return self._parse_json(raw_text)

    def _call_gemini_rest(
        self,
        system_prompt: str,
        user_prompt: str,
        images_jpeg: List[bytes],
        temperature: float,
        expect_json: bool = True,
        max_tokens: Optional[int] = None,
    ) -> str:
        root = self.base_url or "https://generativelanguage.googleapis.com/v1beta"
        model_path = self.model if self.model.startswith("models/") else f"models/{self.model}"
        url = f"{root}/{model_path}:generateContent?key={urllib.parse.quote(self.api_key)}"

        parts: List[Dict[str, Any]] = []
        for img_bytes in images_jpeg:
            parts.append(
                {
                    "inline_data": {
                        "mime_type": "image/jpeg",
                        "data": base64.b64encode(img_bytes).decode("ascii"),
                    }
                }
            )
        parts.append({"text": user_prompt})

        gen_cfg: Dict[str, Any] = {"temperature": temperature}
        if expect_json:
            gen_cfg["responseMimeType"] = "application/json"
        if max_tokens and max_tokens > 0:
            gen_cfg["maxOutputTokens"] = int(max_tokens)

        payload: Dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": gen_cfg,
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        opener = self._build_opener()
        try:
            with opener.open(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")
            raise VisionApiError(f"Gemini HTTP {e.code}: {detail[:600]}") from e
        except Exception as e:
            raise VisionApiError(f"Gemini 请求失败: {e}") from e

        candidates = body.get("candidates") or []
        if not candidates:
            raise VisionApiError(f"Gemini 未返回候选结果: {json.dumps(body, ensure_ascii=False)[:400]}")
        content_parts = (candidates[0].get("content") or {}).get("parts") or []
        texts = [p.get("text", "") for p in content_parts if isinstance(p, dict) and p.get("text")]
        return "\n".join(texts).strip()

    def _call_openai_compat(
        self,
        system_prompt: str,
        user_prompt: str,
        images_jpeg: List[bytes],
        temperature: float,
        expect_json: bool = True,
        max_tokens: Optional[int] = None,
    ) -> str:
        if not self.base_url:
            raise VisionApiError("provider=openai 时必须在 .env.local 或 config.json 中配置 base_url。")
        url = f"{self.base_url}/chat/completions"

        if images_jpeg:
            user_content: Any = [{"type": "text", "text": user_prompt}]
            for img_bytes in images_jpeg:
                b64 = base64.b64encode(img_bytes).decode("ascii")
                user_content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                    }
                )
        else:
            user_content = user_prompt

        payload: Dict[str, Any] = {
            "model": self.model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        }
        if expect_json:
            payload["response_format"] = {"type": "json_object"}
        if max_tokens and max_tokens > 0:
            payload["max_tokens"] = int(max_tokens)
        opener = self._build_opener()

        def _post(body_dict: Dict[str, Any]) -> Dict[str, Any]:
            req = urllib.request.Request(
                url,
                data=json.dumps(body_dict).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                method="POST",
            )
            last_err: Optional[Exception] = None
            for attempt in range(3):
                try:
                    with opener.open(req, timeout=self.timeout) as resp:
                        return json.loads(resp.read().decode("utf-8", "replace"))
                except urllib.error.HTTPError as e:
                    detail = e.read().decode("utf-8", "replace")
                    if e.code in (429, 502, 503, 504) and attempt < 2:
                        time.sleep(1.5 * (attempt + 1))
                        last_err = VisionApiError(f"OpenAI兼容接口 HTTP {e.code}: {detail[:400]}")
                        continue
                    raise VisionApiError(f"OpenAI兼容接口 HTTP {e.code}: {detail[:600]}") from e
                except Exception as e:
                    last_err = e
                    if attempt < 2:
                        time.sleep(1.0)
                        continue
                    raise VisionApiError(f"OpenAI兼容接口请求失败: {e}") from e
            raise VisionApiError(f"OpenAI兼容接口重试失败: {last_err}")

        try:
            body = _post(payload)
        except VisionApiError as e:
            if "HTTP 400" in str(e) and ("response_format" in payload or "max_tokens" in payload):
                payload.pop("response_format", None)
                if "max_tokens" in str(e).lower():
                    payload.pop("max_tokens", None)
                body = _post(payload)
            else:
                raise

        choices = body.get("choices") or []
        if not choices:
            raise VisionApiError(f"模型未返回 choices: {json.dumps(body, ensure_ascii=False)[:400]}")
        return ((choices[0].get("message") or {}).get("content") or "").strip()

    @staticmethod
    def _repair_truncated_json(text: str) -> Optional[Dict[str, Any]]:
        """Best-effort recovery when a long JSON response is truncated near the end."""
        start = text.find("{")
        if start < 0:
            return None
        s = text[start:].strip()
        # Try rolling back to progressively earlier closing braces '}' and balancing open brackets
        close_positions = [m.start() for m in re.finditer(r"\}", s)]
        for pos in reversed(close_positions):
            cand = s[: pos + 1].rstrip().rstrip(",")
            # Count unclosed brackets outside strings
            stack: List[str] = []
            in_str = False
            esc = False
            for ch in cand:
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                else:
                    if ch == '"':
                        in_str = True
                    elif ch in "{[":
                        stack.append("}" if ch == "{" else "]")
                    elif ch in "}]":
                        if stack and stack[-1] == ch:
                            stack.pop()
            if in_str:
                continue
            repaired = cand + "".join(reversed(stack))
            try:
                obj = json.loads(repaired)
                if isinstance(obj, dict):
                    obj["_truncated_repaired"] = True
                    return obj
            except json.JSONDecodeError:
                continue
        return None

    @staticmethod
    def _parse_json(raw_text: str) -> Dict[str, Any]:
        cleaned = raw_text.strip()
        fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
        if fenced:
            cleaned = fenced.group(1).strip()
        elif cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned).strip()
        try:
            obj = json.loads(cleaned)
            if isinstance(obj, dict):
                return obj
            return {"data": obj}
        except json.JSONDecodeError:
            # Fallback 1: extract outermost JSON object
            m = re.search(r"\{[\s\S]*\}", cleaned)
            if m:
                try:
                    obj = json.loads(m.group(0))
                    if isinstance(obj, dict):
                        return obj
                except json.JSONDecodeError:
                    pass
            # Fallback 2: recover valid prefix of truncated JSON
            repaired = GeminiClient._repair_truncated_json(cleaned)
            if repaired is not None:
                return repaired
            raise VisionApiError(f"模型输出不是合法 JSON: {cleaned[:400]}")
