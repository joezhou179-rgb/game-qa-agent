"""Pure black-box local OCR engine for dynamic UI text locating (tap_text / wait_text / assert_text).

Zero pip dependencies: uses Windows built-in WinRT OcrEngine via a persistent background PowerShell
worker (~0.2s per image after warm start). Works on any screen resolution using 0..1000 normalized
coordinates and supports:
  - Substring matching across WinRT Chinese character-split words (returns tight bbox of the match!)
  - Multi-match disambiguation via `near="200次"` (same-row / closest anchor) or `region=(x1,y1,x2,y2)`
  - `tap_text`, `wait_text`, `assert_text` helpers directly callable from playbooks or scripts.
"""

from __future__ import annotations

import atexit
import json
import math
import re
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

from PIL import Image, ImageEnhance, ImageOps


WORKER_PS1 = Path(__file__).resolve().parent / "win_ocr_worker.ps1"


def _unrotate_box(
    bx1: float, by1: float, bx2: float, by2: float, w: int, h: int, angle_deg: float
) -> Tuple[float, float, float, float]:
    """Undo WinRT OcrResult.TextAngle rotation around image center (w/2, h/2)."""
    if abs(angle_deg) < 0.05:
        return bx1, by1, bx2, by2
    rad = math.radians(angle_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    cx0, cy0 = w / 2.0, h / 2.0
    corners = [(bx1, by1), (bx2, by1), (bx2, by2), (bx1, by2)]
    xs: List[float] = []
    ys: List[float] = []
    for px, py in corners:
        dx = px - cx0
        dy = py - cy0
        rx = cx0 + dx * cos_a - dy * sin_a
        ry = cy0 + dx * sin_a + dy * cos_a
        xs.append(rx)
        ys.append(ry)
    return min(xs), min(ys), max(xs), max(ys)


def _edit_distance_bounded(a: str, b: str, max_dist: int = 2) -> int:
    """Fast bounded Levenshtein distance (returns max_dist + 1 early if exceeded)."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > max_dist:
        return max_dist + 1
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        row_min = i
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            val = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            curr.append(val)
            if val < row_min:
                row_min = val
        if row_min > max_dist:
            return max_dist + 1
        prev = curr
    return prev[-1]


def _is_numeric_like(s: str) -> bool:
    """True for pure numbers/amounts/counts like '100', 'x3000', '0/100' (must NEVER fuzzy-match)."""
    return bool(re.fullmatch(r"[x×+\-¥￥$%.,:/0-9]+", s or ""))


def _norm_text(s: str) -> str:
    """Remove whitespace and normalize full-width punctuation for robust game UI matching."""
    if not s:
        return ""
    s = s.replace("：", ":").replace("，", ",").replace("！", "!").replace("？", "?")
    return re.sub(r"\s+", "", s).lower()


@dataclass
class TextMatch:
    text: str
    line_text: str
    # Normalized 0..1000 coordinates
    x1: int
    y1: int
    x2: int
    y2: int
    cx: int
    cy: int
    # Original pixel coordinates
    px_box: Tuple[int, int, int, int]

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "line_text": self.line_text,
            "cx": self.cx,
            "cy": self.cy,
            "box_norm": [self.x1, self.y1, self.x2, self.y2],
            "box_px": list(self.px_box),
        }


def _extract_white_text_image(img: Image.Image, threshold: int = 215) -> Image.Image:
    """Turn white game UI text on colorful art banners into crisp black-on-white for WinRT OCR."""
    rgb = img.convert("RGB")
    r, g, b = rgb.split()
    # A pixel is "white UI text" when all 3 channels are bright (min(R,G,B) >= threshold)
    r_m = r.point(lambda v: 255 if v >= threshold else 0, mode="L")
    g_m = g.point(lambda v: 255 if v >= threshold else 0, mode="L")
    b_m = b.point(lambda v: 255 if v >= threshold else 0, mode="L")
    # Combine via PIL ImageChops.darker (fast C-level min across channels)
    from PIL import ImageChops
    white_mask = ImageChops.darker(ImageChops.darker(r_m, g_m), b_m)
    # Invert so white text becomes black (0) on white background (255)
    return ImageOps.invert(white_mask).convert("RGB")


class LocalOcrEngine:
    """Persistent Windows WinRT OCR worker wrapper (thread-safe singleton friendly)."""

    def __init__(self, max_width: int = 1600):
        self.max_width = max_width
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self.lang: str = ""
        atexit.register(self.close)

    def _ensure_started(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        if not WORKER_PS1.exists():
            raise FileNotFoundError(f"OCR worker script missing: {WORKER_PS1}")
        self._proc = subprocess.Popen(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(WORKER_PS1)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert self._proc.stdout is not None
        banner = self._proc.stdout.readline().strip()
        if not banner:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"WinRT OCR worker failed to start: {err}")
        info = json.loads(banner)
        if info.get("error"):
            raise RuntimeError(f"WinRT OCR init error: {info['error']}")
        self.lang = str(info.get("lang") or "")

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            try:
                assert proc.stdin is not None
                proc.stdin.write("__EXIT__\n")
                proc.stdin.flush()
                proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def recognize_raw(
        self,
        img_or_path: Union[str, Path, Image.Image],
        *,
        max_width_override: Optional[int] = None,
    ) -> dict:
        """Run OCR on a PIL Image or image file path. Returns raw lines/words JSON."""
        tmp_path: Optional[Path] = None
        if isinstance(img_or_path, (str, Path)):
            src_path = Path(img_or_path).resolve()
            if not src_path.exists():
                raise FileNotFoundError(f"Image not found: {src_path}")
            # Downscale huge screenshots slightly into temp PNG for speed (~2x faster, same accuracy)
            img = Image.open(src_path).convert("RGB")
        else:
            img = img_or_path.convert("RGB")

        orig_w, orig_h = img.size
        scale = 1.0
        eff_max_w = self.max_width if max_width_override is None else max_width_override
        if eff_max_w and orig_w > eff_max_w:
            scale = eff_max_w / float(orig_w)
            new_size = (int(orig_w * scale), int(orig_h * scale))
            img = img.resize(new_size, Image.Resampling.BILINEAR)

        # Uncompressed BMP eliminates ~85ms PNG zlib encode + ~25ms decode overhead (~2.1x faster OCR, lossless).
        fd, tmp_name = tempfile.mkstemp(prefix="qa_ocr_", suffix=".bmp")
        try:
            import os
            os.close(fd)
            tmp_path = Path(tmp_name)
            img.save(tmp_path, format="BMP")

            with self._lock:
                self._ensure_started()
                assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
                self._proc.stdin.write(str(tmp_path) + "\n")
                self._proc.stdin.flush()
                out_line = self._proc.stdout.readline().strip()
                if not out_line:
                    raise RuntimeError("WinRT OCR worker returned empty output")
                data = json.loads(out_line)
                if data.get("error"):
                    raise RuntimeError(f"WinRT OCR failed: {data['error']}")
        finally:
            if tmp_path and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except Exception:
                    pass

        data["orig_width"] = orig_w
        data["orig_height"] = orig_h
        data["scale"] = scale
        return data

    def find_all_lines(self, img_or_path: Union[str, Path, Image.Image]) -> List[TextMatch]:
        """Return every detected text line with normalized 0..1000 coordinates."""
        data = self.recognize_raw(img_or_path)
        w = max(1, int(data.get("width") or 1))
        h = max(1, int(data.get("height") or 1))
        scale = float(data.get("scale") or 1.0)
        out: List[TextMatch] = []
        for ln in data.get("lines") or []:
            words = ln.get("words") or []
            if not words:
                continue
            bx1 = min(float(wd["x"]) for wd in words)
            by1 = min(float(wd["y"]) for wd in words)
            bx2 = max(float(wd["x"]) + float(wd["w"]) for wd in words)
            by2 = max(float(wd["y"]) + float(wd["h"]) for wd in words)
            out.append(self._make_match(re.sub(r"\s+", "", str(ln.get("t") or "")), str(ln.get("t") or ""), bx1, by1, bx2, by2, w, h, scale))
        return out

    def find_text(
        self,
        img_or_path: Union[str, Path, Image.Image],
        query: str,
        *,
        exact: bool = False,
        region: Optional[Tuple[int, int, int, int]] = None,
        near: Optional[str] = None,
        near_same_row: bool = True,
        strict_near: bool = True,
        index: int = 0,
        fallback_white_text: bool = True,
        _precomputed_raw: Optional[dict] = None,
    ) -> Optional[TextMatch]:
        """Find `query` text on screen and return its tight bounding box & center (0..1000).

        - `region`: optional (x1, y1, x2, y2) in 0..1000 to restrict search area.
        - `near`: optional anchor text (e.g. "200次" or "x1500") to pick the match closest to that anchor
          (great when multiple identical buttons like "领取" appear in a list!).
        - `near_same_row`: when `near` is set, strongly prefer matches on the same horizontal row.
        - `strict_near`: if True (default), returns None when `near` anchor cannot be located
          so we never silently tap the wrong row.
        - `fallback_white_text`: if normal OCR misses colorful game banners with white bold text
          (e.g. '宝石基金', '连锁礼包'), automatically retry with a fast black-on-white mask pass.
        """
        raw_used = _precomputed_raw if _precomputed_raw is not None else self.recognize_raw(img_or_path)
        matches = self.find_all_matches(
            img_or_path,
            query,
            exact=exact,
            region=region,
            _precomputed_raw=raw_used,
        )
        if not matches and fallback_white_text:
            base_img = Image.open(img_or_path).convert("RGB") if isinstance(img_or_path, (str, Path)) else img_or_path.convert("RGB")
            # Run binary white-text mask at native resolution (avoid BILINEAR blur on small CJK strokes)
            wt_img = _extract_white_text_image(base_img, threshold=205)
            wt_raw = self.recognize_raw(wt_img, max_width_override=0)
            matches = self.find_all_matches(wt_img, query, exact=exact, region=region, _precomputed_raw=wt_raw)
            if matches:
                raw_used = wt_raw
            elif self.max_width and base_img.width > self.max_width:
                # Native-resolution RGB pass for small bottom-bar labels missed by downscaled Pass 1
                full_raw = self.recognize_raw(base_img, max_width_override=0)
                matches = self.find_all_matches(base_img, query, exact=exact, region=region, _precomputed_raw=full_raw)
                if matches:
                    raw_used = full_raw

        # Pass 3: If a `region` was given and full-frame OCR missed tiny/low-contrast text (e.g. white on peach),
        # crop directly to `region`, upscale 2x, and run OCR + white-text mask!
        if not matches and region is not None:
            base_img = Image.open(img_or_path).convert("RGB") if isinstance(img_or_path, (str, Path)) else img_or_path.convert("RGB")
            bw, bh = base_img.size
            rx1, ry1, rx2, ry2 = region
            px1 = max(0, int(rx1 * bw / 1000))
            py1 = max(0, int(ry1 * bh / 1000))
            px2 = min(bw, int(rx2 * bw / 1000))
            py2 = min(bh, int(ry2 * bh / 1000))
            if px2 > px1 + 10 and py2 > py1 + 10:
                crop = base_img.crop((px1, py1, px2, py2))
                crop_up = crop.resize((crop.width * 2, crop.height * 2), Image.Resampling.BICUBIC)
                for candidate_img in (crop_up, _extract_white_text_image(crop_up, threshold=225)):
                    c_raw = self.recognize_raw(candidate_img)
                    c_matches = self.find_all_matches(candidate_img, query, exact=exact, region=None, _precomputed_raw=c_raw)
                    if c_matches:
                        remapped: List[TextMatch] = []
                        rw = rx2 - rx1
                        rh = ry2 - ry1
                        for cm in c_matches:
                            nx1 = rx1 + int(round(cm.x1 * rw / 1000.0))
                            ny1 = ry1 + int(round(cm.y1 * rh / 1000.0))
                            nx2 = rx1 + int(round(cm.x2 * rw / 1000.0))
                            ny2 = ry1 + int(round(cm.y2 * rh / 1000.0))
                            remapped.append(
                                TextMatch(
                                    text=cm.text,
                                    line_text=cm.line_text,
                                    x1=nx1, y1=ny1, x2=nx2, y2=ny2,
                                    cx=int(round((nx1 + nx2) / 2.0)),
                                    cy=int(round((ny1 + ny2) / 2.0)),
                                    px_box=(int(nx1 * bw / 1000), int(ny1 * bh / 1000), int(nx2 * bw / 1000), int(ny2 * bh / 1000)),
                                )
                            )
                        matches = remapped
                        break

        if not matches:
            return None

        if near:
            anchors = self.find_all_matches(img_or_path, near, exact=False, _precomputed_raw=raw_used)
            if not anchors and fallback_white_text:
                base_img = Image.open(img_or_path).convert("RGB") if isinstance(img_or_path, (str, Path)) else img_or_path.convert("RGB")
                wt_img = _extract_white_text_image(base_img, threshold=215)
                wt_raw = self.recognize_raw(wt_img)
                anchors = self.find_all_matches(wt_img, near, exact=False, _precomputed_raw=wt_raw)
            if anchors:
                anc = anchors[0]
                if near_same_row:
                    matches.sort(key=lambda m: (abs(m.cy - anc.cy) * 5.0 + abs(m.cx - anc.cx)))
                else:
                    matches.sort(key=lambda m: math.hypot(m.cx - anc.cx, m.cy - anc.cy))
                return matches[0]
            if strict_near:
                return None

        if 0 <= index < len(matches):
            return matches[index]
        return matches[0]

    def find_all_matches(
        self,
        img_or_path: Union[str, Path, Image.Image],
        query: str,
        *,
        exact: bool = False,
        region: Optional[Tuple[int, int, int, int]] = None,
        _precomputed_raw: Optional[dict] = None,
    ) -> List[TextMatch]:
        q_norm = _norm_text(query)
        if not q_norm:
            return []

        data = _precomputed_raw if _precomputed_raw is not None else self.recognize_raw(img_or_path)
        w = max(1, int(data.get("width") or 1))
        h = max(1, int(data.get("height") or 1))
        scale = float(data.get("scale") or 1.0)
        angle_deg = float(data.get("angle") or 0.0)
        results: List[TextMatch] = []

        for ln in data.get("lines") or []:
            words = ln.get("words") or []
            if not words:
                continue
            # Build character -> word index map on normalized text so we can compute exact tight bbox!
            char_to_word: List[int] = []
            norm_chars: List[str] = []
            for wi, wd in enumerate(words):
                wt = _norm_text(str(wd.get("t") or ""))
                for ch in wt:
                    norm_chars.append(ch)
                    char_to_word.append(wi)
            joined = "".join(norm_chars)
            if not joined:
                continue

            if exact:
                if joined != q_norm:
                    continue
                span_starts = [0]
            else:
                span_starts = []
                pos = 0
                while True:
                    idx = joined.find(q_norm, pos)
                    if idx < 0:
                        break
                    span_starts.append(idx)
                    pos = idx + len(q_norm)

            for st in span_starts:
                ed = st + len(q_norm) - 1
                used_wids = set(char_to_word[st : ed + 1])
                matched_words = [words[wi] for wi in sorted(used_wids)]
                bx1 = min(float(wd["x"]) for wd in matched_words)
                by1 = min(float(wd["y"]) for wd in matched_words)
                bx2 = max(float(wd["x"]) + float(wd["w"]) for wd in matched_words)
                by2 = max(float(wd["y"]) + float(wd["h"]) for wd in matched_words)
                bx1, by1, bx2, by2 = _unrotate_box(bx1, by1, bx2, by2, w, h, angle_deg)
                m = self._make_match(query, re.sub(r"\s+", "", str(ln.get("t") or "")), bx1, by1, bx2, by2, w, h, scale)
                if region is not None:
                    rx1, ry1, rx2, ry2 = region
                    if not (rx1 <= m.cx <= rx2 and ry1 <= m.cy <= ry2):
                        continue
                results.append(m)

        # Fuzzy fallback for stylized game art fonts (substitutions like '开始游观'->'开始游戏',
        # '超佰礼包'->'超值礼包', AND 1-char drops like '钓具心抽'->'钓具随心抽', '付删档'->'付费删档').
        # Strictly disabled for `exact=True` and numeric-like strings (e.g. '100' must NEVER match '200').
        if not results and not exact and len(q_norm) >= 3 and not _is_numeric_like(q_norm):
            q_len = len(q_norm)
            max_edits = 1 if q_len <= 5 else 2
            best_score = 0.0
            best_match: Optional[TextMatch] = None
            for ln in data.get("lines") or []:
                words = ln.get("words") or []
                if not words:
                    continue
                char_to_word = []
                norm_chars = []
                for wi, wd in enumerate(words):
                    for ch in _norm_text(str(wd.get("t") or "")):
                        norm_chars.append(ch)
                        char_to_word.append(wi)
                joined = "".join(norm_chars)
                j_len = len(joined)
                min_w = max(2, q_len - max_edits)
                if j_len < min_w:
                    continue
                max_w = min(j_len, q_len + max_edits)
                for win_len in range(min_w, max_w + 1):
                    for st in range(0, j_len - win_len + 1):
                        win = joined[st : st + win_len]
                        dist = _edit_distance_bounded(win, q_norm, max_dist=max_edits)
                        if dist > max_edits:
                            continue
                        denom = float(max(q_len, win_len))
                        score = 1.0 - (dist / denom)
                        # Require >=0.75 similarity (or >=0.66 for 3-char queries with exactly 1 substitution)
                        min_score = 0.66 if (q_len == 3 and win_len == 3 and dist == 1) else 0.75
                        if score >= min_score and score > best_score:
                            used_wids = set(char_to_word[st : st + win_len])
                            matched_words = [words[wi] for wi in sorted(used_wids)]
                            bx1 = min(float(wd["x"]) for wd in matched_words)
                            by1 = min(float(wd["y"]) for wd in matched_words)
                            bx2 = max(float(wd["x"]) + float(wd["w"]) for wd in matched_words)
                            by2 = max(float(wd["y"]) + float(wd["h"]) for wd in matched_words)
                            bx1, by1, bx2, by2 = _unrotate_box(bx1, by1, bx2, by2, w, h, angle_deg)
                            cand = self._make_match(query, re.sub(r"\s+", "", str(ln.get("t") or "")), bx1, by1, bx2, by2, w, h, scale)
                            if region is not None:
                                rx1, ry1, rx2, ry2 = region
                                if not (rx1 <= cand.cx <= rx2 and ry1 <= cand.cy <= ry2):
                                    continue
                            best_score = score
                            best_match = cand
            if best_match is not None:
                results.append(best_match)

        # Sort top-to-bottom, left-to-right for deterministic index ordering
        results.sort(key=lambda m: (m.cy // 20, m.cx))
        return results

    @staticmethod
    def _make_match(
        text: str,
        line_text: str,
        bx1: float,
        by1: float,
        bx2: float,
        by2: float,
        w: int,
        h: int,
        scale: float,
    ) -> TextMatch:
        nx1 = max(0, min(1000, int(round(bx1 * 1000.0 / w))))
        ny1 = max(0, min(1000, int(round(by1 * 1000.0 / h))))
        nx2 = max(0, min(1000, int(round(bx2 * 1000.0 / w))))
        ny2 = max(0, min(1000, int(round(by2 * 1000.0 / h))))
        cx = int(round((nx1 + nx2) / 2.0))
        cy = int(round((ny1 + ny2) / 2.0))
        inv = 1.0 / scale if scale > 0 else 1.0
        px_box = (int(round(bx1 * inv)), int(round(by1 * inv)), int(round(bx2 * inv)), int(round(by2 * inv)))
        return TextMatch(text=text, line_text=line_text, x1=nx1, y1=ny1, x2=nx2, y2=ny2, cx=cx, cy=cy, px_box=px_box)


_DEFAULT_OCR: Optional[LocalOcrEngine] = None


def get_ocr_engine() -> LocalOcrEngine:
    global _DEFAULT_OCR
    if _DEFAULT_OCR is None:
        _DEFAULT_OCR = LocalOcrEngine()
    return _DEFAULT_OCR


def tap_text(
    driver,
    query: str,
    *,
    timeout: float = 4.0,
    poll: float = 0.5,
    wait_after: float = 0.8,
    near: Optional[str] = None,
    region: Optional[Tuple[int, int, int, int]] = None,
    index: int = 0,
    exact: bool = False,
    offset: Tuple[int, int] = (0, 0),
) -> TextMatch:
    """Pure black-box dynamic tap: find text on live device screen via local OCR and tap its center."""
    m = wait_text(driver, query, timeout=timeout, poll=poll, near=near, region=region, index=index, exact=exact)
    if m is None:
        raise LookupError(f"tap_text 未在屏幕上找到目标文字: '{query}' (near={near}, region={region})")
    tx = max(0, min(1000, m.cx + int(offset[0])))
    ty = max(0, min(1000, m.cy + int(offset[1])))
    driver.tap_norm(tx, ty)
    if wait_after > 0:
        time.sleep(wait_after)
    return m


def wait_text(
    driver,
    query: Union[str, Sequence[str]],
    *,
    timeout: float = 12.0,
    poll: float = 0.6,
    near: Optional[str] = None,
    region: Optional[Tuple[int, int, int, int]] = None,
    index: int = 0,
    exact: bool = False,
) -> Optional[TextMatch]:
    """Poll live device screen until target text (or any of a list of texts) appears."""
    ocr = get_ocr_engine()
    queries = [query] if isinstance(query, str) else list(query)
    deadline = time.time() + max(0.0, timeout)
    first = True
    while True:
        img = driver.screencap(max_age_sec=0.45 if first else 0.0)
        first = False
        raw = ocr.recognize_raw(img)
        for q in queries:
            m = ocr.find_text(img, q, exact=exact, region=region, near=near, index=index, _precomputed_raw=raw)
            if m is not None:
                return m
        if time.time() >= deadline:
            return None
        time.sleep(poll)


def assert_text(
    driver,
    query: str,
    *,
    should_exist: bool = True,
    timeout: float = 3.0,
    region: Optional[Tuple[int, int, int, int]] = None,
) -> Tuple[bool, Optional[TextMatch]]:
    """Verify whether target text exists (or does NOT exist) on the current screen."""
    if should_exist:
        m = wait_text(driver, query, timeout=timeout, poll=0.5, region=region)
        return (m is not None), m
    else:
        img = driver.screencap()
        m = get_ocr_engine().find_text(img, query, region=region)
        return (m is None), m


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Local WinRT OCR CLI for pure black-box UI text locating")
    ap.add_argument("--image", required=True, help="Screenshot path")
    ap.add_argument("--find", action="append", default=[], help="Target text to find (repeatable)")
    ap.add_argument("--near", default=None, help="Optional anchor text for disambiguation (e.g. '200次')")
    ap.add_argument("--list-all", action="store_true", help="List all detected text lines")
    args = ap.parse_args()

    eng = LocalOcrEngine()
    t0 = time.time()
    raw = eng.recognize_raw(args.image)
    elapsed_ms = (time.time() - t0) * 1000.0
    print(f"[LocalOCR] lang={eng.lang} | {args.image} | {elapsed_ms:.0f}ms")
    if args.list_all or not args.find:
        for ln in eng.find_all_lines(args.image):
            print(f"  ({ln.cx:4d}, {ln.cy:4d})  {ln.text}")
    for q in args.find:
        m = eng.find_text(args.image, q, near=args.near, _precomputed_raw=raw)
        print(f"  find({q!r}, near={args.near!r}) => {m.to_dict() if m else None}")
    eng.close()
