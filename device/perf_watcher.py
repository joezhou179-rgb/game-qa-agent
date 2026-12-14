"""Pure-ADB performance redline collector: Memory PSS, FPS/Jank (gfxinfo), battery temp, leak check."""

from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

from device.adb_driver import AdbDriver


@dataclass
class PerfSample:
    ts: float
    step: int
    stage: str = ""
    pss_mb: Optional[float] = None
    janky_pct: Optional[float] = None
    p95_frame_ms: Optional[float] = None
    est_fps: Optional[float] = None
    battery_temp_c: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def reset_gfxinfo(driver: AdbDriver, package: str) -> None:
    if not package:
        return
    driver.run(["shell", "dumpsys", "gfxinfo", package, "reset"], timeout=6, check=False)


def sample_gfxinfo(driver: AdbDriver, package: str) -> Dict[str, Optional[float]]:
    """Parse janky frame %, 95th percentile frame time (ms), and estimated FPS from gfxinfo."""
    result: Dict[str, Optional[float]] = {
        "janky_pct": None,
        "p95_frame_ms": None,
        "est_fps": None,
    }
    if not package:
        return result
    proc = driver.run(["shell", "dumpsys", "gfxinfo", package], timeout=8, check=False)
    if proc.returncode != 0 or not proc.stdout:
        return result
    text = proc.stdout

    m_jank = re.search(r"Janky frames:\s+\d+\s+\(([0-9.]+)%\)", text)
    if m_jank:
        result["janky_pct"] = round(float(m_jank.group(1)), 1)

    m_p95 = re.search(r"95th percentile:\s+([0-9.]+)ms", text)
    m_p50 = re.search(r"50th percentile:\s+([0-9.]+)ms", text)
    if m_p95:
        p95 = float(m_p95.group(1))
        result["p95_frame_ms"] = round(p95, 1)
    if m_p50:
        p50 = max(1.0, float(m_p50.group(1)))
        # Unity/Android frame pacing caps around 60fps; derive rough effective FPS from median frame time
        result["est_fps"] = round(min(60.0, 1000.0 / max(16.67, p50)), 1)
    elif result["p95_frame_ms"]:
        result["est_fps"] = round(min(60.0, 1000.0 / max(16.67, result["p95_frame_ms"])), 1)
    return result


def sample_battery_temp_c(driver: AdbDriver) -> Optional[float]:
    proc = driver.run(["shell", "dumpsys", "battery"], timeout=5, check=False)
    if proc.returncode != 0 or not proc.stdout:
        return None
    m = re.search(r"temperature:\s*(\d+)", proc.stdout)
    if not m:
        return None
    return round(int(m.group(1)) / 10.0, 1)


def collect_perf_sample(driver: AdbDriver, package: str, step: int, stage: str = "") -> PerfSample:
    pss = driver.sample_memory_mb(package)
    gfx = sample_gfxinfo(driver, package)
    temp = sample_battery_temp_c(driver)
    return PerfSample(
        ts=time.time(),
        step=step,
        stage=stage,
        pss_mb=pss,
        janky_pct=gfx["janky_pct"],
        p95_frame_ms=gfx["p95_frame_ms"],
        est_fps=gfx["est_fps"],
        battery_temp_c=temp,
    )


def evaluate_perf_redlines(
    samples: List[Dict[str, Any]],
    max_jank_pct: float = 15.0,
    leak_growth_mb: float = 80.0,
    max_temp_c: float = 44.0,
) -> List[Dict[str, Any]]:
    """Auto-detect memory leak slope, severe frame jank, and overheating across a run."""
    issues: List[Dict[str, Any]] = []
    if not samples:
        return issues

    pss_vals = [float(s["pss_mb"]) for s in samples if s.get("pss_mb") is not None]
    if len(pss_vals) >= 4:
        head_avg = sum(pss_vals[:2]) / 2.0
        tail_avg = sum(pss_vals[-2:]) / 2.0
        delta = round(tail_avg - head_avg, 1)
        if delta >= leak_growth_mb:
            issues.append(
                {
                    "severity": "P1",
                    "source": "perf",
                    "category": "MemoryLeak",
                    "title": f"疑似内存持续上涨 (+{delta} MB)",
                    "description": f"巡检初期平均 PSS 为 {head_avg:.1f} MB，末期涨至 {tail_avg:.1f} MB（净增 +{delta} MB，超过红线 {leak_growth_mb} MB），建议复查切界面资源释放。",
                    "step": samples[-1].get("step", 0),
                    "screen_name": samples[-1].get("stage") or "性能红线汇总",
                    "image_rel": "",
                    "repro_steps": [f"连续执行 {len(pss_vals)} 步巡检后自动对比初期与末期 PSS 基线"],
                }
            )

    jank_hits = [s for s in samples if s.get("janky_pct") is not None and float(s["janky_pct"]) >= max_jank_pct]
    if jank_hits:
        worst = max(jank_hits, key=lambda x: float(x["janky_pct"]))
        issues.append(
            {
                "severity": "P2",
                "source": "perf",
                "category": "FrameJank",
                "title": f"检测到严重掉帧卡顿 (Jank {worst['janky_pct']}%)",
                "description": f"第 {worst.get('step')} 步期间 gfxinfo 统计卡顿帧占比达 {worst['janky_pct']}%（P95 帧耗时 {worst.get('p95_frame_ms') or '-'} ms，红线 {max_jank_pct}%）。",
                "step": worst.get("step", 0),
                "screen_name": worst.get("stage") or "性能红线汇总",
                "image_rel": "",
                "repro_steps": [f"在第 {worst.get('step')} 步通过 dumpsys gfxinfo 采样捕获"],
            }
        )

    temps = [float(s["battery_temp_c"]) for s in samples if s.get("battery_temp_c") is not None]
    if temps and max(temps) >= max_temp_c:
        issues.append(
            {
                "severity": "P2",
                "source": "perf",
                "category": "Thermal",
                "title": f"设备温度偏高 ({max(temps):.1f}°C)",
                "description": f"巡检期间电池温度最高达到 {max(temps):.1f}°C（红线 {max_temp_c}°C），请关注高耗电场景渲染负载。",
                "step": samples[-1].get("step", 0),
                "screen_name": "性能红线汇总",
                "image_rel": "",
                "repro_steps": ["巡检期间通过 dumpsys battery 持续采样"],
            }
        )

    return issues
