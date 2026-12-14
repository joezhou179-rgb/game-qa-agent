"""Version issue-fingerprint baseline & new-vs-known regression diff.

Separates newly introduced P0/P1 issues from pre-existing known/noise issues across runs
using normalized message + stack-frame fingerprints (zero game-specific hardcoding).
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


_TS_PREFIX_RE = re.compile(r"^(?:\[P[012]\]\[[^\]]+\]\s*)?\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\.\d{3}\s+\d+\s+\d+\s+[VDIWEFA]\s+[^:]+:\s*")
_BRIEF_PREFIX_RE = re.compile(r"^(?:\[P[012]\]\[[^\]]+\]\s*)?[VDIWEFA]/[^:(]+\(\s*\d+\s*\):\s*")
_URL_HOST_RE = re.compile(r"https?://[^/\s]+", re.I)
_HEX_RE = re.compile(r"\b0x[0-9a-fA-F]+\b")
_UUID_RE = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
_NUM_RE = re.compile(r"\b\d{2,}\b")


def normalize_issue_text(raw: str) -> str:
    """Strip volatile timestamps, PIDs, hosts, hex addresses, UUIDs, and dynamic IDs."""
    s = str(raw or "").strip()
    s = _TS_PREFIX_RE.sub("", s)
    s = _BRIEF_PREFIX_RE.sub("", s)
    s = _URL_HOST_RE.sub("<HOST>", s)
    s = _UUID_RE.sub("<UUID>", s)
    s = _HEX_RE.sub("<HEX>", s)
    s = _NUM_RE.sub("<N>", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s[:220]


def _extract_first_stack_frame(issue: Dict[str, Any]) -> str:
    snippet = issue.get("log_snippet") or []
    if not isinstance(snippet, list):
        return ""
    for line in snippet[1:8]:
        cleaned = normalize_issue_text(str(line))
        if ":" in cleaned or "(" in cleaned:
            return cleaned[:120]
    return ""


def compute_issue_fingerprint(issue: Dict[str, Any]) -> str:
    """Compute a stable 12-char fingerprint for any logcat/pixel/VLM/assertion issue."""
    source = str(issue.get("source") or "unknown").strip().lower()
    category = str(issue.get("category") or "other").strip().lower()
    snippet = issue.get("log_snippet") or []
    primary = str(snippet[0]) if (isinstance(snippet, list) and snippet) else str(issue.get("description") or issue.get("title") or "")
    norm_msg = normalize_issue_text(primary)
    stack_frame = _extract_first_stack_frame(issue) if source == "logcat" else ""
    key = f"{source}|{category}|{norm_msg}|{stack_frame}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]


def load_baseline(baseline_path: Optional[Path]) -> Dict[str, Dict[str, Any]]:
    """Load `{fingerprint: entry}` mapping from baseline JSON (empty dict if file missing)."""
    if baseline_path is None or not baseline_path.exists():
        return {}
    try:
        data = json.loads(baseline_path.read_text(encoding="utf-8-sig"))
    except Exception:
        return {}
    entries = data.get("known_issues") if isinstance(data, dict) else None
    if not isinstance(entries, dict):
        return {}
    return {str(k): v for k, v in entries.items() if isinstance(v, dict)}


def classify_issues_against_baseline(
    issues: Sequence[Dict[str, Any]],
    baseline_path: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Annotate every issue with `fingerprint` and `baseline_status` ('NEW' | 'KNOWN')."""
    known_map = load_baseline(baseline_path)
    new_list: List[Dict[str, Any]] = []
    known_list: List[Dict[str, Any]] = []

    for it in issues:
        item = dict(it)
        fp = str(item.get("fingerprint") or "").strip() or compute_issue_fingerprint(item)
        item["fingerprint"] = fp
        hit = known_map.get(fp)
        if hit is not None:
            item["baseline_status"] = "KNOWN"
            item["known_ticket"] = str(hit.get("ticket") or "")
            item["known_note"] = str(hit.get("note") or "")
            known_list.append(item)
        else:
            item["baseline_status"] = "NEW"
            new_list.append(item)

    stats = {
        "baseline_path": str(baseline_path) if baseline_path else "",
        "baseline_loaded": bool(known_map),
        "baseline_entries": len(known_map),
        "total_issues": len(issues),
        "new_count": len(new_list),
        "known_count": len(known_list),
    }
    return new_list, known_list, stats


def save_issues_to_baseline(
    issues: Sequence[Dict[str, Any]],
    baseline_path: Path,
    *,
    ticket: str = "",
    note: str = "",
    version: str = "",
) -> Dict[str, Any]:
    """Merge issues into `baseline_path` JSON without clobbering existing ticket bindings."""
    existing = load_baseline(baseline_path)
    added = 0
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for it in issues:
        fp = str(it.get("fingerprint") or "").strip() or compute_issue_fingerprint(it)
        if fp not in existing:
            added += 1
            existing[fp] = {
                "fingerprint": fp,
                "source": str(it.get("source") or ""),
                "category": str(it.get("category") or ""),
                "severity": str(it.get("severity") or "P2"),
                "title": str(it.get("title") or "")[:120],
                "sample": normalize_issue_text(str(it.get("description") or it.get("title") or ""))[:160],
                "ticket": ticket.strip(),
                "note": note.strip(),
                "version": version.strip(),
                "first_seen": now_str,
                "last_seen": now_str,
            }
        else:
            existing[fp]["last_seen"] = now_str
            if ticket.strip() and not existing[fp].get("ticket"):
                existing[fp]["ticket"] = ticket.strip()
            if note.strip() and not existing[fp].get("note"):
                existing[fp]["note"] = note.strip()

    payload = {
        "schema_version": "1.0",
        "updated_at": now_str,
        "count": len(existing),
        "known_issues": existing,
    }
    baseline_path.parent.mkdir(parents=True, exist_ok=True)
    baseline_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"baseline_path": str(baseline_path), "added": added, "total": len(existing)}
