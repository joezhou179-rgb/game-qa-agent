"""Pure-ADB Android device driver (zero game-code intrusion, engine-agnostic)."""

from __future__ import annotations

import io
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Union

from PIL import Image

from device.fast_capture import ScrcpyFrameGrabber, decode_raw_screencap


@dataclass
class DeviceInfo:
    serial: str
    state: str
    model: str = ""
    product: str = ""


class AdbError(RuntimeError):
    """Raised when an ADB command fails."""


class AdbSafetyError(AdbError):
    """Raised when an ADB command is blocked by device safety guardrails."""


# Commands that would permanently sever ADB connectivity on wireless/cloud (`ip:port`) devices.
_WIRELESS_FORBIDDEN_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("关闭 Wi-Fi", re.compile(r"\bsvc\s+wifi\s+disable\b", re.I)),
    ("关闭蜂窝数据", re.compile(r"\bsvc\s+data\s+disable\b", re.I)),
    ("开启飞行模式", re.compile(r"\bairplane_mode_on\s+1\b|\bcmd\s+connectivity\s+airplane-mode\s+enable\b", re.I)),
    ("切换回 USB 模式", re.compile(r"^usb$", re.I)),
)


_LOCAL_EMU_RE = re.compile(r"^(?:emulator-\d+|(?:127\.0\.0\.1|localhost):\d+)$", re.I)


def is_local_emulator_serial(serial: Optional[str]) -> bool:
    """True for local emulator ADB serials (MuMu/BlueStacks/AVD, e.g. `127.0.0.1:16384`, `emulator-5554`)."""
    return bool(_LOCAL_EMU_RE.match((serial or "").strip()))


def _extract_png_payload(raw: bytes) -> bytes:
    """Strip any leading stderr/warning noise before the PNG magic header."""
    if not raw:
        return b""
    idx = raw.find(b"\x89PNG")
    return raw[idx:] if idx >= 0 else b""


class AdbDriver:
    """Controls an Android phone or emulator purely through ADB."""

    def __init__(
        self,
        adb_path: Optional[str] = None,
        serial: Optional[str] = None,
        adb_port: Optional[int] = None,
    ):
        self.adb_path = self._resolve_adb(adb_path)
        self.serial = serial
        env_port = os.environ.get("QA_ADB_PORT", "").strip()
        resolved_port = adb_port if adb_port is not None else (int(env_port) if env_port.isdigit() else None)
        self.adb_port: Optional[int] = int(resolved_port) if resolved_port else None
        self._screen_size: Optional[Tuple[int, int]] = None
        self._physical_dims: Optional[Tuple[int, int]] = None
        self._last_img: Optional[Image.Image] = None
        self._last_img_ts: float = 0.0
        self._last_input_ts: float = 0.0
        self._use_raw_screencap: bool = True
        self._scrcpy: Optional[ScrcpyFrameGrabber] = None
        self.target_display_id: Optional[int] = None
        self.target_phys_display_id: Optional[str] = None

    def is_local_emulator(self) -> bool:
        return is_local_emulator_serial(self.serial)

    def _input_prefix(self) -> List[str]:
        if self.target_display_id is not None:
            return ["input", "-d", str(self.target_display_id)]
        return ["input"]

    def refresh_target_display_id(self, package: str) -> Optional[int]:
        """For multi-display local emulators (e.g. MuMu Android 15), bind touch/screencap to the app's real display.

        Zero overhead on physical phones (returns None immediately).
        """
        if not self.is_local_emulator():
            self.target_display_id = None
            self.target_phys_display_id = None
            return None
        pkg = (package or "").strip()
        if not pkg:
            return self.target_display_id

        win_proc = self.run(["shell", "dumpsys", "window", "displays"], timeout=8.0, check=False)
        inp_proc = self.run(["shell", "dumpsys", "input"], timeout=8.0, check=False)
        win_out = win_proc.stdout if win_proc.returncode == 0 else ""
        inp_out = inp_proc.stdout if inp_proc.returncode == 0 else ""

        viewport_ids = {
            int(m.group(1))
            for m in re.finditer(r"Viewport INTERNAL:\s*displayId=(\d+)", inp_out)
        }

        blocks: List[dict] = []
        cur_block: Optional[dict] = None
        for raw_line in win_out.splitlines():
            line = raw_line.strip()
            m_w = re.search(r"\bmDisplayId=(\d+)\b", line)
            if m_w:
                cur_block = {
                    "id": int(m_w.group(1)),
                    "organized": "(organized)" in line,
                    "min_dim": 9999,
                    "has_focus": False,
                    "has_app": False,
                }
                blocks.append(cur_block)
                continue
            if cur_block is None:
                continue
            m_cur = re.search(r"\bcur=(\d+)x(\d+)", line)
            if m_cur:
                cur_block["min_dim"] = min(int(m_cur.group(1)), int(m_cur.group(2)))
            if pkg in line:
                if "mCurrentFocus=Window{" in line and "null" not in line:
                    cur_block["has_focus"] = True
                if "mFocusedApp=" in line or "ActivityRecord{" in line:
                    cur_block["has_app"] = True

        def _valid(b: dict, req_vp: bool, req_org: bool) -> bool:
            if b["min_dim"] < 600:
                return False
            if req_org and not b["organized"]:
                return False
            if req_vp and viewport_ids and b["id"] not in viewport_ids:
                return False
            return True

        matched_disp: Optional[int] = None
        for key, req_vp, req_org in (
            ("has_focus", True, True),
            ("has_focus", True, False),
            ("has_focus", False, False),
            ("has_app", True, True),
            ("has_app", True, False),
            ("has_app", False, False),
        ):
            for b in blocks:
                if b[key] and _valid(b, req_vp, req_org):
                    matched_disp = b["id"]
                    break
            if matched_disp is not None:
                break

        self.target_display_id = matched_disp if (matched_disp is not None and matched_disp > 0) else None
        self.target_phys_display_id = None
        if self.target_display_id is not None:
            disp_proc = self.run(["shell", "dumpsys", "display"], timeout=8.0, check=False)
            disp_out = disp_proc.stdout if disp_proc.returncode == 0 else ""
            m_phys = re.search(
                rf"\bdisplayId={self.target_display_id}\b[^}}]*?\buniqueId=['\"]local:(\d+)['\"]",
                disp_out,
            )
            if m_phys:
                self.target_phys_display_id = m_phys.group(1)
        return self.target_display_id

    def is_wireless_device(self) -> bool:
        """True when connected over TCP/IP (Wi-Fi or remote cloud phone, e.g. `192.168.x.x:5555`)."""
        return ":" in (self.serial or "")

    def _guard_wireless_unsafe(self, args: List[str]) -> None:
        if not self.is_wireless_device():
            return
        joined = " ".join(str(a) for a in args).strip()
        for label, pat in _WIRELESS_FORBIDDEN_PATTERNS:
            if pat.search(joined):
                raise AdbSafetyError(
                    f"安全门禁拦截：当前设备 {self.serial} 为无线/云端连接，禁止执行会导致断连的高危命令（{label}）: {joined}"
                )

    def invalidate_frame_cache(self) -> None:
        self._last_img = None
        self._last_img_ts = 0.0
        self._last_input_ts = time.time()

    def _query_physical_dims(self) -> Optional[Tuple[int, int]]:
        if self._physical_dims is not None:
            return self._physical_dims
        proc = self.run(["shell", "wm", "size"], timeout=5, check=False)
        if proc.returncode == 0 and proc.stdout:
            # Prefer Override size if set, otherwise Physical size
            matches = re.findall(r"(\d+)\s*x\s*(\d+)", proc.stdout)
            if matches:
                w, h = int(matches[-1][0]), int(matches[-1][1])
                if w > 0 and h > 0:
                    self._physical_dims = (w, h)
                    return self._physical_dims
        return None

    def enable_scrcpy_stream(self, max_size: int = 1280, max_fps: int = 30) -> bool:
        """Optionally start scrcpy-server+ffmpeg stream (~20-40ms/frame) if installed."""
        if not self.serial:
            self.ensure_device()
        self._query_physical_dims()
        grabber = ScrcpyFrameGrabber(
            self.serial,
            max_size=max_size,
            max_fps=max_fps,
            adb_path=self.adb_path,
            adb_port=self.adb_port,
        )
        if grabber.start():
            self._scrcpy = grabber
            return True
        return False

    def stop_scrcpy_stream(self) -> None:
        if self._scrcpy is not None:
            self._scrcpy.stop()
            self._scrcpy = None

    def keep_awake(self) -> None:
        """Wake screen and keep awake while USB-plugged so long QA runs never auto-lock."""
        self.run(["shell", "svc", "power", "stayon", "usb"], timeout=5, check=False)
        self.run(["shell", "input", "keyevent", "224"], timeout=5, check=False)

    @staticmethod
    def _resolve_adb(adb_path: Optional[str]) -> str:
        if adb_path and Path(adb_path).exists():
            return str(Path(adb_path))
        env_adb = os.environ.get("ADB_PATH")
        if env_adb and Path(env_adb).exists():
            return env_adb
        found = shutil.which("adb")
        if found:
            return found
        candidates = [
            r"E:\MuMuPlayer\nx_main\adb.exe",
            r"E:\adb\adb.exe",
            r"C:\Program Files\Netease\MuMuPlayer-12.0\shell\adb.exe",
            os.path.expandvars(r"%LOCALAPPDATA%\Android\Sdk\platform-tools\adb.exe"),
        ]
        for path in candidates:
            if Path(path).exists():
                return path
        raise AdbError(
            "未找到 adb.exe。请在 config.json 中配置 adb_path，或设置环境变量 ADB_PATH。"
        )

    def _base_cmd(self) -> List[str]:
        cmd = [self.adb_path]
        if self.adb_port:
            cmd.extend(["-P", str(self.adb_port)])
        if self.serial:
            cmd.extend(["-s", self.serial])
        return cmd

    def run(
        self,
        args: List[str],
        timeout: float = 15.0,
        binary: bool = False,
        check: bool = True,
    ) -> subprocess.CompletedProcess:
        self._guard_wireless_unsafe(args)
        cmd = self._base_cmd() + args
        proc = subprocess.run(
            cmd,
            capture_output=True,
            timeout=timeout,
            text=not binary,
            encoding=None if binary else "utf-8",
            errors=None if binary else "replace",
        )
        if check and proc.returncode != 0:
            err = proc.stderr if isinstance(proc.stderr, str) else proc.stderr.decode("utf-8", "replace")
            raise AdbError(f"ADB 命令失败 ({' '.join(cmd)}): {err.strip()}")
        return proc

    def list_devices(self) -> List[DeviceInfo]:
        cmd = [self.adb_path]
        if self.adb_port:
            cmd.extend(["-P", str(self.adb_port)])
        cmd.extend(["devices", "-l"])
        proc = subprocess.run(
            cmd,
            capture_output=True,
            timeout=10,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            raise AdbError(f"adb devices 失败: {proc.stderr.strip()}")
        devices: List[DeviceInfo] = []
        for line in proc.stdout.splitlines()[1:]:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            serial, state = parts[0], parts[1]
            kv = {}
            for token in parts[2:]:
                if ":" in token:
                    k, v = token.split(":", 1)
                    kv[k] = v
            devices.append(
                DeviceInfo(
                    serial=serial,
                    state=state,
                    model=kv.get("model", ""),
                    product=kv.get("product", ""),
                )
            )
        return devices

    def ensure_device(self) -> DeviceInfo:
        devices = [d for d in self.list_devices() if d.state == "device"]
        if not devices:
            raise AdbError("未检测到在线的 Android 设备。请确认 USB 调试已开启或模拟器已启动。")
        if self.serial:
            for d in devices:
                if d.serial == self.serial:
                    return d
            raise AdbError(f"指定设备 {self.serial} 不在线。当前在线: {[d.serial for d in devices]}")
        self.serial = devices[0].serial
        return devices[0]

    def screencap(
        self,
        save_path: Optional[Union[str, Path]] = None,
        max_age_sec: float = 0.0,
        full_res: bool = False,
    ) -> Image.Image:
        """Capture current screen as a PIL Image, optionally saving PNG to save_path.

        Fast path hierarchy:
          1. In-memory frame cache (0ms when `max_age_sec > 0` and no input action occurred since last grab)
          2. Optional scrcpy live stream (~20-40ms if enabled and `full_res=False`)
          3. Raw uncompressed ADB screencap (~780ms, 2x faster than `screencap -p`)
          4. PNG `screencap -p` / sdcard fallback
        """
        img: Optional[Image.Image] = None
        from_scrcpy = False
        now = time.time()
        if (
            not full_res
            and max_age_sec > 0
            and self._last_img is not None
            and (now - self._last_img_ts) <= max_age_sec
        ):
            img = self._last_img

        if img is None and not full_res and self._scrcpy is not None:
            if self._last_input_ts > 0:
                img = self._scrcpy.wait_next_frame(after_ts=self._last_input_ts, timeout=0.25)
            else:
                img = self._scrcpy.get_latest(max_age_sec=0.0)
            if img is not None:
                from_scrcpy = True

        if img is None and self._use_raw_screencap and self.target_display_id is None:
            raw_fb = self._screencap_raw_exec_out()
            img = decode_raw_screencap(raw_fb)
            if img is None:
                self._use_raw_screencap = False

        if img is None:
            raw = _extract_png_payload(self._screencap_exec_out())
            if not raw:
                raw = _extract_png_payload(self._screencap_fallback())
            img = Image.open(io.BytesIO(raw)).convert("RGB")

        if from_scrcpy:
            img.info["capture_source"] = "scrcpy"
            phys = self._query_physical_dims()
            if phys:
                pw, ph = phys
                if img.width >= img.height:
                    self._screen_size = (max(pw, ph), min(pw, ph))
                else:
                    self._screen_size = (min(pw, ph), max(pw, ph))
                if img.size != self._screen_size:
                    img.info["physical_size"] = self._screen_size
            elif self._screen_size is None:
                self._screen_size = img.size
        else:
            self._screen_size = img.size
        self._last_img = img
        self._last_img_ts = time.time()

        if save_path is not None:
            sp = Path(save_path)
            sp.parent.mkdir(parents=True, exist_ok=True)
            img.save(sp, format="PNG", compress_level=1)
        return img

    def _screencap_raw_exec_out(self) -> bytes:
        proc = self.run(["exec-out", "screencap"], timeout=15, binary=True, check=False)
        if proc.returncode == 0 and proc.stdout:
            return proc.stdout
        return b""

    def _screencap_exec_out(self) -> bytes:
        sc_disp = self.target_phys_display_id or (str(self.target_display_id) if self.target_display_id is not None else None)
        if sc_disp:
            proc_d = self.run(["exec-out", "screencap", "-d", sc_disp, "-p"], timeout=15, binary=True, check=False)
            if proc_d.returncode == 0 and proc_d.stdout:
                cleaned = _extract_png_payload(proc_d.stdout)
                if cleaned:
                    return cleaned
        proc = self.run(["exec-out", "screencap", "-p"], timeout=15, binary=True, check=False)
        if proc.returncode == 0 and proc.stdout:
            return proc.stdout
        return b""

    def _screencap_fallback(self) -> bytes:
        remote = "/sdcard/__qa_agent_cap.png"
        self.run(["shell", "screencap", "-p", remote], timeout=15)
        proc = self.run(["exec-out", "cat", remote], timeout=15, binary=True)
        self.run(["shell", "rm", "-f", remote], timeout=5, check=False)
        return proc.stdout

    def get_screen_size(self) -> Tuple[int, int]:
        if self._screen_size:
            return self._screen_size
        img = self.screencap()
        return self._screen_size or img.size

    def _norm_to_px(self, norm_x: float, norm_y: float) -> Tuple[int, int]:
        w, h = self.get_screen_size()
        px = max(1, min(w - 1, int(round(norm_x / 1000.0 * w))))
        py = max(1, min(h - 1, int(round(norm_y / 1000.0 * h))))
        return px, py

    def tap_norm(self, norm_x: float, norm_y: float) -> Tuple[int, int]:
        """Tap using 0..1000 normalized coordinates mapped onto the latest screenshot size."""
        px, py = self._norm_to_px(norm_x, norm_y)
        self.invalidate_frame_cache()
        self.run(["shell", *self._input_prefix(), "tap", str(px), str(py)], timeout=10)
        return px, py

    def touch_down_norm(self, norm_x: float, norm_y: float) -> Tuple[int, int]:
        """Press and hold via `input motionevent DOWN` (0..1000 normalized coords)."""
        px, py = self._norm_to_px(norm_x, norm_y)
        self.invalidate_frame_cache()
        self.run(["shell", *self._input_prefix(), "motionevent", "DOWN", str(px), str(py)], timeout=10)
        return px, py

    def touch_up_norm(self, norm_x: float, norm_y: float) -> Tuple[int, int]:
        """Release touch via `input motionevent UP` (0..1000 normalized coords)."""
        px, py = self._norm_to_px(norm_x, norm_y)
        self.invalidate_frame_cache()
        self.run(["shell", *self._input_prefix(), "motionevent", "UP", str(px), str(py)], timeout=10)
        return px, py

    def touch_cancel_norm(self, norm_x: float, norm_y: float) -> Tuple[int, int]:
        """Abort an in-progress touch via `input motionevent CANCEL`."""
        px, py = self._norm_to_px(norm_x, norm_y)
        self.invalidate_frame_cache()
        self.run(["shell", *self._input_prefix(), "motionevent", "CANCEL", str(px), str(py)], timeout=10, check=False)
        return px, py

    def hold_norm(self, norm_x: float, norm_y: float, duration_sec: float = 1.0) -> Tuple[int, int]:
        """Press, hold for `duration_sec`, and always release via UP (never leaves stuck touch)."""
        px, py = self.touch_down_norm(norm_x, norm_y)
        try:
            time.sleep(max(0.05, float(duration_sec)))
        finally:
            self.invalidate_frame_cache()
            self.run(["shell", *self._input_prefix(), "motionevent", "UP", str(px), str(py)], timeout=10, check=False)
        return px, py

    def drag_hold_norm(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        duration_ms: int = 420,
        hold_ms: int = 180,
        steps: int = 4,
    ) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        """Atomic single-shell DOWN -> N*MOVE -> endpoint hold -> UP gesture.

        Eliminates cross-process ADB latency and drag truncation on low-FPS emulators or
        charge/pull-back game controls (e.g. pull-back charge sliders, virtual joysticks).
        """
        p1 = self._norm_to_px(x1, y1)
        p2 = self._norm_to_px(x2, y2)
        prefix = " ".join(self._input_prefix())
        n_steps = max(2, min(16, int(steps)))
        step_sleep = max(0.04, (max(120, int(duration_ms)) / 1000.0) / n_steps)
        hold_sec = max(0.06, int(hold_ms) / 1000.0)
        cmds = [f"{prefix} motionevent DOWN {p1[0]} {p1[1]}"]
        for idx in range(1, n_steps + 1):
            xi = int(round(p1[0] + (p2[0] - p1[0]) * (idx / float(n_steps))))
            yi = int(round(p1[1] + (p2[1] - p1[1]) * (idx / float(n_steps))))
            cmds.append(f"sleep {step_sleep:.3f}")
            cmds.append(f"{prefix} motionevent MOVE {xi} {yi}")
        cmds.append(f"sleep {hold_sec:.3f}")
        cmds.append(f"{prefix} motionevent UP {p2[0]} {p2[1]}")
        self.invalidate_frame_cache()
        timeout_sec = max(8.0, (max(120, int(duration_ms)) + max(60, int(hold_ms))) / 1000.0 + 5.0)
        self.run(["shell", "; ".join(cmds)], timeout=timeout_sec)
        return p1, p2

    def record_screen_to_local(
        self,
        output_path: Union[str, Path],
        *,
        duration_sec: float = 8.0,
        bit_rate: int = 6_000_000,
        size: Optional[str] = None,
    ) -> Path:
        """Record Android screen via native `screenrecord` and pull MP4 to local `output_path`."""
        dur = max(1, min(180, int(round(duration_sec))))
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        remote = f"/sdcard/__qa_agent_rec_{int(time.time() * 1000)}.mp4"
        cmd = ["shell", "screenrecord", "--time-limit", str(dur), "--bit-rate", str(int(bit_rate))]
        if size:
            cmd.extend(["--size", str(size)])
        cmd.append(remote)
        try:
            self.run(cmd, timeout=dur + 20.0, check=False)
            time.sleep(0.4)
            self.run(["pull", remote, str(out)], timeout=max(30.0, dur * 3.0), check=True)
        finally:
            self.run(["shell", "rm", "-f", remote], timeout=5, check=False)
        if not out.exists() or out.stat().st_size == 0:
            raise AdbError(f"录屏拉取失败或文件为空: {out}")
        return out

    def swipe_norm(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        duration_ms: int = 350,
    ) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        w, h = self.get_screen_size()
        p1 = (
            max(1, min(w - 1, int(round(x1 / 1000.0 * w)))),
            max(1, min(h - 1, int(round(y1 / 1000.0 * h)))),
        )
        p2 = (
            max(1, min(w - 1, int(round(x2 / 1000.0 * w)))),
            max(1, min(h - 1, int(round(y2 / 1000.0 * h)))),
        )
        self.invalidate_frame_cache()
        self.run(
            [
                "shell",
                *self._input_prefix(),
                "swipe",
                str(p1[0]),
                str(p1[1]),
                str(p2[0]),
                str(p2[1]),
                str(max(80, int(duration_ms))),
            ],
            timeout=10,
        )
        return p1, p2

    def press_back(self) -> None:
        self.invalidate_frame_cache()
        self.run(["shell", *self._input_prefix(), "keyevent", "4"], timeout=10)

    def get_foreground_package(self, preferred_package: str = "") -> str:
        """Detect currently resumed/focused Android package name (filters null focus lines)."""
        proc = self.run(["shell", "dumpsys", "activity", "activities"], timeout=10, check=False)
        text = proc.stdout if proc.returncode == 0 else ""
        candidates: List[str] = []
        for pat in (
            r"mResumedActivity:.*?\s([a-zA-Z0-9._]+)/",
            r"topResumedActivity=.*?\s([a-zA-Z0-9._]+)/",
            r"ResumedActivity:.*?\s([a-zA-Z0-9._]+)/",
        ):
            for m in re.finditer(pat, text):
                pkg = m.group(1)
                if pkg and pkg not in candidates:
                    candidates.append(pkg)
        if preferred_package and preferred_package in candidates:
            return preferred_package
        if candidates:
            return candidates[0]
        proc2 = self.run(["shell", "dumpsys", "window"], timeout=10, check=False)
        win_pkgs: List[str] = []
        for line in (proc2.stdout or "").splitlines():
            if ("mCurrentFocus=" in line or "mFocusedApp=" in line) and "null" not in line:
                m2 = re.search(r"(?:Window\{[^\s]+\s[^\s]+\s|ActivityRecord\{[^\s]+\s[^\s]+\s)([a-zA-Z0-9._]+)/", line)
                if m2 and m2.group(1) not in win_pkgs:
                    win_pkgs.append(m2.group(1))
        if preferred_package and preferred_package in win_pkgs:
            return preferred_package
        return win_pkgs[0] if win_pkgs else ""

    def restart_app(self, package: str, wait_sec: float = 5.0) -> None:
        if not package:
            return
        self.run(["shell", "am", "force-stop", package], timeout=10, check=False)
        time.sleep(0.8)
        self.run(
            ["shell", "monkey", "-p", package, "-c", "android.intent.category.LAUNCHER", "1"],
            timeout=10,
            check=False,
        )
        time.sleep(wait_sec)

    def sample_memory_mb(self, package: str) -> Optional[float]:
        """Read TOTAL PSS memory in MB for target package via dumpsys meminfo."""
        if not package:
            return None
        proc = self.run(["shell", "dumpsys", "meminfo", package], timeout=10, check=False)
        if proc.returncode != 0:
            return None
        m = re.search(r"TOTAL\s+PSS:\s+(\d+)|TOTAL\s+(\d+)", proc.stdout)
        if not m:
            return None
        kb = int(m.group(1) or m.group(2))
        return round(kb / 1024.0, 1)
