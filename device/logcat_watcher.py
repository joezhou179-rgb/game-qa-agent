"""Background ADB logcat watcher + memory telemetry collector.

Runs continuously with zero human intervention and tags every captured anomaly
with a wall-clock timestamp so it can be sliced and attached to the exact
navigation step that triggered it.
"""

from __future__ import annotations

import re
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Pattern, Tuple

from device.adb_driver import AdbDriver


@dataclass
class LogEvent:
    ts: float
    severity: str  # "P0" | "P1"
    category: str
    line: str


@dataclass
class ProtocolEvent:
    ts: float
    kind: str  # "send" | "error"
    cmd: str
    code: str = ""
    raw: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ts": round(self.ts, 3),
            "kind": self.kind,
            "cmd": self.cmd,
            "code": self.code,
            "raw": self.raw[:240],
        }


@dataclass
class MemorySample:
    ts: float
    step: int
    pss_mb: float


DEFAULT_P0_PATTERNS: List[Tuple[str, Pattern[str]]] = [
    ("Crash", re.compile(r"FATAL EXCEPTION|AndroidRuntime:.*Exception|SIGSEGV|SIGABRT|Fatal signal", re.I)),
    ("ANR", re.compile(r"ANR in |Application Not Responding", re.I)),
]

DEFAULT_P1_PATTERNS: List[Tuple[str, Pattern[str]]] = [
    ("NullRef", re.compile(r"NullReferenceException|MissingReferenceException|UnassignedReferenceException", re.I)),
    ("UnityException", re.compile(r"UnityException|ArgumentOutOfRangeException|IndexOutOfRangeException|InvalidOperationException", re.I)),
    ("UnityError", re.compile(r"(?:\sE\s+Unity\s*:|^E/Unity)", re.I)),
    ("NetworkError", re.compile(r"NetWorkError|NetworkError|SocketException|TimeoutException|HttpRequestException", re.I)),
    ("AssetError", re.compile(r"InvalidKeyException|Addressables.*Exception|Failed to load asset", re.I)),
]

DEFAULT_PROTOCOL_ERROR_PATTERNS: List[str] = [
    r"NetWorkError:\s*cmd\[([^\]]+)\],\s*code\[([^\]]+)\]",
]


def _normalize_cmd(raw_cmd: str) -> str:
    """Strip scheme://host:port prefix from a full HTTP URL to keep protocol names compact."""
    s = (raw_cmd or "").strip()
    m = re.match(r"^https?://[^/]+/(.*)$", s, re.I)
    return m.group(1) if m else s


def summarize_protocols(events: List[ProtocolEvent], max_items: int = 8) -> str:
    """Compact human-readable protocol summary for a step."""
    if not events:
        return ""
    seen: List[str] = []
    for ev in events:
        tag = f"{ev.cmd}[ERR:{ev.code}]" if ev.kind == "error" else ev.cmd
        if tag not in seen:
            seen.append(tag)
    if len(seen) <= max_items:
        return ", ".join(seen)
    return ", ".join(seen[:max_items]) + f" 等共{len(seen)}条"


def extract_identity_from_lines(
    lines: List[str],
    identity_patterns: Optional[Dict[str, List[str]]],
) -> Dict[str, str]:
    """Scan log lines in order and return the latest captured value per identity field."""
    if not identity_patterns:
        return {}
    compiled: Dict[str, List[Pattern[str]]] = {}
    for field_name, pats in identity_patterns.items():
        key = str(field_name or "").strip()
        if not key or not isinstance(pats, list):
            continue
        compiled_list = [re.compile(str(p)) for p in pats if str(p).strip()]
        if compiled_list:
            compiled[key] = compiled_list
    if not compiled:
        return {}
    found: Dict[str, str] = {}
    for line in lines:
        if not line:
            continue
        for key, pats in compiled.items():
            for pat in pats:
                m = pat.search(line)
                if m:
                    val = (m.group(1) if m.lastindex and m.lastindex >= 1 else m.group(0)).strip()
                    if val:
                        found[key] = val
                        break
    return found


_THREADTIME_TS_RE = re.compile(r"^(\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\.\d{3})\s+\d+\s+\d+\s+([VDIWEFA])\s+")


class LogcatWatcher:
    """Streams adb logcat in a background thread and captures anomalies automatically.

    Production hardening:
      - Expands Android logcat ring buffer (`logcat -G 16M`) to avoid dropping dense logs.
      - Uses `-v threadtime` and tracks the last device timestamp so transient ADB drops or
        App restarts (`--pid` exit) automatically reconnect with `-T <since_ts>` and rebind
        to the newly spawned PID without losing logs or replaying stale history.
    """

    def __init__(
        self,
        driver: AdbDriver,
        package: str = "",
        extra_error_keywords: Optional[List[str]] = None,
        ignore_keywords: Optional[List[str]] = None,
        protocol_send_patterns: Optional[List[str]] = None,
        protocol_error_patterns: Optional[List[str]] = None,
        protocol_ignore_cmds: Optional[List[str]] = None,
        identity_patterns: Optional[Dict[str, List[str]]] = None,
        buffer_size: str = "16M",
        auto_reconnect: bool = True,
        reconnect_delay_sec: float = 0.8,
    ):
        self.driver = driver
        self.package = package
        self.buffer_size = (buffer_size or "").strip()
        self.auto_reconnect = bool(auto_reconnect)
        self.reconnect_delay_sec = max(0.05, float(reconnect_delay_sec))
        self.reconnect_count: int = 0
        self._last_device_ts: str = ""
        self._proc: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._events: List[LogEvent] = []
        self._protocols: List[ProtocolEvent] = []
        self._recent_lines: List[Tuple[float, str]] = []
        self._mem_samples: List[MemorySample] = []
        self._identity: Dict[str, str] = {}
        self._identity_patterns: Dict[str, List[Pattern[str]]] = {}
        if isinstance(identity_patterns, dict):
            for k, pats in identity_patterns.items():
                key = str(k or "").strip()
                if key and isinstance(pats, list):
                    comp = [re.compile(str(p)) for p in pats if str(p).strip()]
                    if comp:
                        self._identity_patterns[key] = comp

        self._p0 = list(DEFAULT_P0_PATTERNS)
        self._p1 = list(DEFAULT_P1_PATTERNS)
        if extra_error_keywords:
            escaped = "|".join(re.escape(k) for k in extra_error_keywords if k.strip())
            if escaped:
                self._p1.append(("CustomError", re.compile(escaped, re.I)))
        self._ignore = [re.compile(k, re.I) for k in (ignore_keywords or []) if k.strip()]
        self._proto_send = [re.compile(p) for p in (protocol_send_patterns or []) if str(p).strip()]
        err_pats = protocol_error_patterns if protocol_error_patterns is not None else DEFAULT_PROTOCOL_ERROR_PATTERNS
        self._proto_err = [re.compile(p) for p in err_pats if str(p).strip()]
        self._proto_ignore = {c.strip().lower() for c in (protocol_ignore_cmds or []) if str(c).strip()}

    def _resolve_target_pid(self) -> str:
        if not self.package:
            return ""
        proc = self.driver.run(["shell", "pidof", "-s", self.package], timeout=5, check=False)
        if proc.returncode == 0:
            pid = (proc.stdout or "").strip().split()
            if pid and pid[0].isdigit():
                return pid[0]
        return ""

    def _build_logcat_cmd(self, since_ts: str = "") -> List[str]:
        cmd = self.driver._base_cmd() + ["logcat", "-v", "threadtime"]
        if since_ts:
            cmd.extend(["-T", since_ts])
        pid = self._resolve_target_pid()
        if pid:
            cmd.extend(["--pid", pid])
        return cmd

    def _spawn_logcat_proc(self, since_ts: str = "") -> subprocess.Popen:
        cmd = self._build_logcat_cmd(since_ts=since_ts)
        return subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )

    def start(self, clear_buffer: bool = True) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self.reconnect_count = 0
        self._last_device_ts = ""
        if self.buffer_size:
            self.driver.run(["logcat", "-G", self.buffer_size], timeout=5, check=False)
        if clear_buffer:
            self.driver.run(["logcat", "-c"], timeout=5, check=False)

        self._proc = self._spawn_logcat_proc(since_ts="")
        self._thread = threading.Thread(target=self._reader_loop, name="logcat-watcher", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def _process_line(self, raw_line: str, now: Optional[float] = None) -> None:
        line = raw_line.strip()
        if not line:
            return
        m_ts = _THREADTIME_TS_RE.match(line)
        if m_ts:
            self._last_device_ts = m_ts.group(1)
        ts = time.time() if now is None else now
        with self._lock:
            self._recent_lines.append((ts, line))
            if len(self._recent_lines) > 1500:
                self._recent_lines = self._recent_lines[-800:]

        self._update_identity(line)

        if any(p.search(line) for p in self._ignore):
            return

        proto_ev = self._parse_protocol(line, ts)
        if proto_ev is not None:
            with self._lock:
                self._protocols.append(proto_ev)

        matched = self._classify(line)
        if matched:
            sev, cat = matched
            with self._lock:
                self._events.append(LogEvent(ts=ts, severity=sev, category=cat, line=line))

    def _reader_loop(self) -> None:
        while not self._stop_event.is_set():
            proc = self._proc
            if proc is None or proc.stdout is None:
                break
            try:
                for raw_line in proc.stdout:
                    if self._stop_event.is_set():
                        return
                    self._process_line(raw_line)
            except Exception:
                pass
            if self._stop_event.is_set() or not self.auto_reconnect:
                break
            try:
                if proc.poll() is None:
                    proc.terminate()
            except Exception:
                pass
            if self._stop_event.wait(self.reconnect_delay_sec):
                break
            self.reconnect_count += 1
            try:
                self._proc = self._spawn_logcat_proc(since_ts=self._last_device_ts)
            except Exception:
                self._proc = None
                if self._stop_event.wait(self.reconnect_delay_sec):
                    break

    def _update_identity(self, line: str) -> None:
        if not self._identity_patterns:
            return
        updates: Dict[str, str] = {}
        for key, pats in self._identity_patterns.items():
            for pat in pats:
                m = pat.search(line)
                if m:
                    val = (m.group(1) if m.lastindex and m.lastindex >= 1 else m.group(0)).strip()
                    if val:
                        updates[key] = val
                        break
        if updates:
            with self._lock:
                self._identity.update(updates)

    def scan_buffered_identity(self, tail_lines: int = 2000) -> Dict[str, str]:
        """Read existing logcat ring buffer (before clear) to recover login role/server identity."""
        if not self._identity_patterns:
            return {}
        cmd = ["logcat", "-d", "-t", str(max(200, int(tail_lines)))]
        pid = self._resolve_target_pid()
        if pid:
            cmd.extend(["--pid", pid])
        proc = self.driver.run(cmd, timeout=8.0, check=False)
        if proc.returncode == 0 and proc.stdout:
            for line in proc.stdout.splitlines():
                self._update_identity(line)
        return self.snapshot_identity()

    def snapshot_identity(self) -> Dict[str, str]:
        with self._lock:
            return dict(self._identity)

    def _parse_protocol(self, line: str, ts: float) -> Optional[ProtocolEvent]:
        for pat in self._proto_err:
            m = pat.search(line)
            if m:
                cmd = _normalize_cmd(m.group(1))
                code = m.group(2).strip() if m.lastindex and m.lastindex >= 2 else ""
                if cmd.lower() in self._proto_ignore:
                    return None
                return ProtocolEvent(ts=ts, kind="error", cmd=cmd, code=code, raw=line)
        for pat in self._proto_send:
            m = pat.search(line)
            if m:
                cmd = _normalize_cmd(m.group(1))
                if cmd.lower() in self._proto_ignore:
                    return None
                return ProtocolEvent(ts=ts, kind="send", cmd=cmd, code="", raw=line)
        return None

    def _classify(self, line: str) -> Optional[Tuple[str, str]]:
        # Ignore benign Info/Debug/Verbose lines (both brief `I/Tag:` and threadtime `... I Tag :`)
        # unless they explicitly carry an exception/crash/network-error marker.
        is_benign_level = line.startswith(("I/", "D/", "V/"))
        if not is_benign_level:
            m_tt = _THREADTIME_TS_RE.match(line)
            if m_tt and m_tt.group(2) in ("I", "D", "V"):
                is_benign_level = True
        if is_benign_level and not re.search(r"Exception|FATAL|ANR in|NetWorkError", line):
            return None
        for cat, pat in self._p0:
            if pat.search(line):
                return "P0", cat
        for cat, pat in self._p1:
            if pat.search(line):
                return "P1", cat
        return None

    def slice_events(self, start_ts: float, end_ts: Optional[float] = None) -> List[LogEvent]:
        end = end_ts or time.time()
        with self._lock:
            return [e for e in self._events if start_ts <= e.ts <= end]

    def all_events(self) -> List[LogEvent]:
        with self._lock:
            return list(self._events)

    def slice_protocols(self, start_ts: float, end_ts: Optional[float] = None) -> List[ProtocolEvent]:
        end = end_ts or time.time()
        with self._lock:
            return [p for p in self._protocols if start_ts <= p.ts <= end]

    def all_protocols(self) -> List[ProtocolEvent]:
        with self._lock:
            return list(self._protocols)

    def recent_context(self, around_ts: float, window_sec: float = 2.0, limit: int = 25) -> List[str]:
        with self._lock:
            lines = [
                ln for ts, ln in self._recent_lines
                if abs(ts - around_ts) <= window_sec
            ]
        return lines[-limit:]

    def sample_memory(self, step: int) -> Optional[float]:
        if not self.package:
            return None
        mb = self.driver.sample_memory_mb(self.package)
        if mb is not None:
            with self._lock:
                self._mem_samples.append(MemorySample(ts=time.time(), step=step, pss_mb=mb))
        return mb

    def memory_samples(self) -> List[MemorySample]:
        with self._lock:
            return list(self._mem_samples)
