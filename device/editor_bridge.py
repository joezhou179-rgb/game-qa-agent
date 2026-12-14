"""编辑器桥接层：通过 unity-skills 的本地 HTTP 接口操作正在运行的 Unity Editor。

和 AdbDriver 的区别：
  - AdbDriver 操作真机：截屏像素 + 点坐标 + 模拟安卓返回键
  - EditorBridge 操作编辑器：直接读运行时对象树 + 触发按钮事件，不用截屏认字

术语：
  - unity-skills：Unity 插件，在编辑器里起一个本地 HTTP 服务（默认 8090~8100），
    把「查对象、读组件、点按钮」这类操作暴露成 /skill/<名字> 接口
  - TextMeshProUGUI：Unity 里显示文字的组件；游戏的文字几乎都在它上面
  - Button：Unity 的按钮组件；onClick 是点击时触发的事件
  - Play Mode：编辑器里点「播放」进入的运行状态，此时游戏逻辑真实在跑

设计原则：
  1. 只读优先：能读就不写，写操作只有「触发按钮点击」一种
  2. 每次请求都带 expectProject，避免连到别的 Unity 工程
  3. 文字读取有短缓存（默认 0.4 秒），因为一次断言要读很多节点
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional


class EditorBridgeError(RuntimeError):
    """编辑器接口不可用、被拒绝或返回错误时抛出。"""


class EditorBridge:
    """unity-skills 客户端。只依赖 Python 标准库，不需要额外装包。"""

    def __init__(
        self,
        port: int = 8090,
        project: Optional[str] = None,
        host: str = "127.0.0.1",
        timeout: float = 20.0,
        text_ttl: float = 0.4,
    ) -> None:
        self.host = host
        # port=0 时自动扫描 8090~8100，省去手填端口
        self.port = int(port or 0)
        self.project = project or ""
        self.timeout = float(timeout)
        self.text_ttl = float(text_ttl)
        # path -> (读到的时间, 文字)；TTL 内的重复读取直接命中缓存
        self._text_cache: Dict[str, tuple] = {}

    # ---------- 底层请求 ----------

    def _url(self, path: str) -> str:
        return f"http://{self.host}:{self.port}{path}"

    def _request(self, path: str, payload: Optional[dict] = None) -> dict:
        """发一次请求；payload 为 None 时用 GET，否则用 POST + JSON。"""
        url = self._url(path)
        data = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:  # 4xx/5xx 也带回 JSON，读出来再抛
            body = exc.read().decode("utf-8", "replace")
            raise EditorBridgeError(f"HTTP {exc.code} {path}: {body[:400]}") from exc
        except urllib.error.URLError as exc:
            raise EditorBridgeError(f"连不上编辑器接口 {url}: {exc}") from exc

    def skill(self, name: str, args: dict, expect_project: bool = True) -> dict:
        """调用一个 skill。返回 result 段；status!=success 时抛错。"""
        path = f"/skill/{name}"
        if expect_project and self.project:
            # 带上工程名，防止端口上跑的是别的 Unity 工程（插件会返回 INSTANCE_MISMATCH）
            path += "?" + urllib.parse.urlencode({"expectProject": self.project})
        resp = self._request(path, args or {})
        if resp.get("status") != "success":
            raise EditorBridgeError(f"{name} 失败: {json.dumps(resp, ensure_ascii=False)[:400]}")
        return resp.get("result") or {}

    # ---------- 连接与健康检查 ----------

    def _health_on(self, port: int) -> dict:
        url = f"http://{self.host}:{port}/health"
        with urllib.request.urlopen(url, timeout=2.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def connect(self, ports: Optional[range] = None) -> dict:
        """扫描端口找到编辑器，并做一次健康检查。返回 health 字典。"""
        candidates = [self.port] if self.port else list(ports or range(8090, 8101))
        errors = []
        for port in candidates:
            try:
                h = self._health_on(port)
            except Exception as exc:  # noqa: BLE001 - 探活失败是正常分支
                errors.append(f"{port}: {exc}")
                continue
            if h.get("serverRunning"):
                self.port = port
                if not self.project:
                    self.project = str(h.get("projectName") or "")
                return h
            errors.append(f"{port}: serverRunning=false")
        raise EditorBridgeError("没找到可用的 unity-skills 服务：" + "; ".join(errors[:5]))

    # ---------- 读运行时对象 ----------

    def query_objects(self, query: dict, sample_limit: int = 200) -> List[dict]:
        """按条件查对象。query 的合法键见 batch_query_gameobjects 的报错提示。"""
        args = {"queryJson": json.dumps(query, ensure_ascii=False), "sampleLimit": int(sample_limit)}
        result = self.skill("batch_query_gameobjects", args)
        return list(result.get("objects") or [])

    def text_nodes(self, limit: int = 200) -> List[dict]:
        """列出当前激活的所有 TextMeshProUGUI 节点（不含文字内容，只有路径和名字）。"""
        return self.query_objects({"componentType": "TextMeshProUGUI", "active": True, "limit": int(limit)}, int(limit))

    def get_text(self, path: str) -> str:
        """读某个节点上的文字；读不到返回空串。"""
        now = time.time()
        cached = self._text_cache.get(path)
        if cached and now - cached[0] <= self.text_ttl:
            return cached[1]
        # component_get_properties 会返回该组件所有公开属性，我们只取 text
        result = self.skill("component_get_properties", {"path": path, "componentType": "TextMeshProUGUI"})
        text = ""
        for prop in result.get("properties") or []:
            if prop.get("name") == "text":
                text = str(prop.get("value") or "")
                break
        self._text_cache[path] = (time.time(), text)
        return text

    def clear_text_cache(self) -> None:
        self._text_cache.clear()

    def find_text_nodes(self, needle: str, exact: bool = False, limit: int = 200) -> List[dict]:
        """找出文字命中 needle 的节点，按界面层级顺序返回。"""
        needle = str(needle)
        hits = []
        for node in self.text_nodes(limit=limit):
            text = self.get_text(node["path"])
            if not text:
                continue
            # 默认做「包含」匹配：界面上常见「分享」「分享图片」，按包含更好用
            ok = (text == needle) if exact else (needle in text)
            if ok:
                hits.append({**node, "text": text})
        return hits

    # ---------- 写操作：只做「点按钮」 ----------

    def click_node(self, path: str, event_name: str = "onClick") -> str:
        """触发节点（或其最近的上层）上的 Button.onClick，等价于点一下。

        为什么要往上找：文字节点本身通常不是按钮，按钮在父节点上。
        返回实际被点击的那个节点的路径，便于写进证据里。
        """
        segments = path.split("/")
        # 从自身开始逐层往上，找到第一个挂 Button 的节点
        for cut in range(len(segments), 0, -1):
            candidate = "/".join(segments[:cut])
            try:
                self.skill("event_invoke", {"path": candidate, "componentName": "Button", "eventName": event_name})
                self.clear_text_cache()  # 点完界面会变，缓存必须失效
                return candidate
            except EditorBridgeError:
                continue
        raise LookupError(f"节点及其上层都没有可点击的 Button: {path}")

    def find_object_by_name(self, name: str, component: Optional[str] = None) -> List[dict]:
        args: Dict[str, Any] = {"name": name}
        if component:
            args["component"] = component
        result = self.skill("gameobject_find", args)
        return list(result.get("objects") or [])

    # ---------- 证据截图 ----------

    def screenshot(self, save_path: Path) -> Path:
        """用游戏相机截一张图存到 save_path，返回真实路径。"""
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        self.skill("camera_screenshot", {"savePath": str(save_path)})
        # 有些实现会自己补扩展名，这里做一次兜底探测
        if not save_path.exists():
            for extra in (".png", ".PNG"):
                alt = save_path.with_suffix(extra)
                if alt.exists():
                    return alt
            raise EditorBridgeError(f"截图接口返回成功但文件不存在: {save_path}")
        return save_path
