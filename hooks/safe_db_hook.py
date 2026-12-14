"""Safe Test-DB Precondition Hook Runner (MySQL via PyMySQL + optional Redis cache clear).

Enforces 6 hard code-level guardrails so an automated QA workflow can NEVER corrupt
production data, other players' accounts, or bulk tables:
  1. Env-only credentials (QA_DB_HOST / QA_DB_PORT / QA_DB_USER / QA_DB_PASSWORD / QA_DB_NAME).
  2. Strict host & UID whitelists read from config.json (`allowed_db_hosts`, `allowed_test_uids`).
  3. SQL grammar firewall: blocks DROP/TRUNCATE/ALTER/multi-statement; requires WHERE + %(uid)s.
  4. Automatic pre-change SELECT snapshot saved to `runs/db_backups/` before any write.
  5. Transaction row-count circuit breaker: auto-ROLLBACK if rowcount > max_affected_rows (default 5).
  6. Dry-run by default: only reads and previews unless `--apply` is explicitly passed.

Usage:
  # Preview only (read-only SELECT snapshot + show planned SQL):
  python hooks/safe_db_hook.py --recipe example.json --uid 1000018

  # Apply inside a protected transaction (requires whitelisted host + whitelisted uid):
  python hooks/safe_db_hook.py --recipe example.json --uid 1000018 --apply
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import re
import socket
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.project import ProjectError, add_project_arg, get_runs_dir, load_settings, resolve_recipe_path
FORBIDDEN_SQL_PAT = re.compile(
    r"\b(DROP|TRUNCATE|ALTER|CREATE|GRANT|REVOKE|LOAD_FILE|OUTFILE|INTO\s+DUMPFILE)\b",
    re.I,
)


class DbSafetyError(RuntimeError):
    """Raised when any database safety guardrail blocks execution."""


def load_local_env_file(env_path: Path) -> None:
    """Load simple KEY=VALUE lines from local .env.local without overriding existing env vars."""
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in ('"', "'"):
            v = v[1:-1]
        if k and k not in os.environ:
            os.environ[k] = v


def load_safety_cfg(config_path: Path) -> Dict[str, Any]:
    if not config_path.exists():
        return {}
    return (json.loads(config_path.read_text(encoding="utf-8")) or {}).get("safety") or {}


def _is_private_or_local_host(host: str) -> bool:
    low = host.strip().lower()
    if low in ("localhost", "127.0.0.1", "::1") or low.endswith((".local", ".internal", ".lan")):
        return True
    try:
        ip = ipaddress.ip_address(low)
        return ip.is_private or ip.is_loopback
    except ValueError:
        return False


def validate_db_host_only(host: str, safety_cfg: Dict[str, Any]) -> None:
    if not host:
        raise DbSafetyError("缺少测试库地址，请设置环境变量 QA_DB_HOST。")
    allowed_hosts = [str(h).strip().lower() for h in (safety_cfg.get("allowed_db_hosts") or []) if str(h).strip()]
    if not allowed_hosts:
        raise DbSafetyError("安全拦截：config.json 未配置测试库白名单 safety.allowed_db_hosts，禁止连库！")
    if host.strip().lower() not in allowed_hosts:
        raise DbSafetyError(
            f"安全拦截：目标库地址 '{host}' 不在白名单 allowed_db_hosts={allowed_hosts} 内，拒绝连接！"
        )
    if not _is_private_or_local_host(host) and not safety_cfg.get("allow_non_private_db_host", False):
        raise DbSafetyError(f"安全拦截：目标库地址 '{host}' 疑似非内网地址，默认拒绝连接！")


def validate_db_target(host: str, uid: str, safety_cfg: Dict[str, Any]) -> None:
    validate_db_host_only(host, safety_cfg)
    if not uid:
        raise DbSafetyError("缺少目标测试账号 --uid。")

    allowed_uids = [str(u).strip() for u in (safety_cfg.get("allowed_test_uids") or []) if str(u).strip()]
    if not allowed_uids:
        raise DbSafetyError("安全拦截：config.json 未配置专属测试号白名单 safety.allowed_test_uids，禁止操作！")
    if uid.strip() not in allowed_uids:
        raise DbSafetyError(
            f"安全拦截：目标账号 '{uid}' 不在专属测试号白名单 allowed_test_uids={allowed_uids} 内，已硬拦截！"
        )


def inspect_tables_readonly(conn: Any, table_patterns: List[str]) -> Dict[str, Any]:
    """Read-only schema discovery: prints ONLY column names/types/comments (zero row data, zero secrets)."""
    cur = conn.cursor()
    report: Dict[str, Any] = {}
    try:
        for pat in table_patterns:
            raw = pat.strip()
            if not raw:
                continue
            like_pat = raw.replace("_X", "_%") if raw.endswith("_X") else raw
            cur.execute("SHOW TABLES LIKE %s", (like_pat,))
            matched = [row[0] for row in cur.fetchall()]
            if not matched:
                report[raw] = {"matched_count": 0, "sample_table": None, "columns": []}
                continue
            sample_tbl = matched[0]
            if not re.fullmatch(r"[A-Za-z0-9_]+", sample_tbl):
                continue
            cur.execute(f"SHOW FULL COLUMNS FROM `{sample_tbl}`")
            cols = [
                {"field": r[0], "type": r[1], "key": r[4], "comment": r[8] if len(r) > 8 else ""}
                for r in cur.fetchall()
            ]
            report[raw] = {
                "matched_count": len(matched),
                "sample_table": sample_tbl,
                "columns": cols,
            }
        return report
    finally:
        cur.close()


def _resolve_dynamic_shard(
    cur: Any,
    recipe: Dict[str, Any],
    params: Dict[str, Any],
    adapt_fn: Any,
) -> str:
    """Optionally query t_player to auto-discover shard suffix `{shard}` (digits only)."""
    lookup = recipe.get("shard_lookup")
    if not lookup:
        return ""
    sql = str(lookup.get("sql") or "")
    col_name = str(lookup.get("column") or "")
    validate_sql_statement(sql, is_write=False)
    adapted_sql, bound = adapt_fn(sql)
    cur.execute(adapted_sql, bound)
    row = cur.fetchone()
    if not row:
        raise DbSafetyError(f"分表查询未找到账号 {params['uid']} 的记录，已停止执行。")
    cols = [d[0] for d in (cur.description or [])]
    row_dict = dict(zip(cols, row))
    raw_val = row_dict.get(col_name) if col_name else row[0]
    shard_str = str(raw_val).strip()
    if not re.fullmatch(r"[0-9]+", shard_str):
        raise DbSafetyError(f"安全拦截：动态分表值 '{shard_str}' 非纯数字，拒绝拼入表名！")
    # Also expose any extra columns returned by shard_lookup (e.g. numeric player_id)
    for k, v in row_dict.items():
        params.setdefault(f"lookup_{k}", v)
    params["shard"] = shard_str
    return shard_str


def validate_sql_statement(sql: str, is_write: bool) -> None:
    cleaned = sql.strip().rstrip(";").strip()
    if not cleaned:
        raise DbSafetyError("SQL 语句为空。")
    if ";" in cleaned:
        raise DbSafetyError(f"安全拦截：禁止单条配置中包含多条分号 SQL：{cleaned[:120]}")
    if FORBIDDEN_SQL_PAT.search(cleaned):
        raise DbSafetyError(f"安全拦截：检测到禁止的高危 DDL/权限语句：{cleaned[:120]}")

    head = cleaned.split(None, 1)[0].upper()
    if not is_write:
        if head != "SELECT":
            raise DbSafetyError(f"安全拦截：快照查询必须为 SELECT 语句，当前为 {head}。")
        return

    if head not in ("UPDATE", "DELETE", "INSERT"):
        raise DbSafetyError(f"安全拦截：写入操作仅允许 UPDATE / DELETE / INSERT，当前为 {head}。")
    if head in ("UPDATE", "DELETE"):
        if not re.search(r"\bWHERE\b", cleaned, re.I):
            raise DbSafetyError(f"安全拦截：{head} 语句缺少 WHERE 条件，严禁全表操作！")
        if "%(uid)s" not in cleaned:
            raise DbSafetyError(f"安全拦截：{head} 语句必须绑定参数化 %(uid)s 锁定单个测试号！")


def build_template_params(uid: str, days_ago: float) -> Dict[str, Any]:
    now = datetime.now()
    target_dt = now - timedelta(days=days_ago)
    return {
        "uid": uid,
        "uid_int": int(uid) if uid.isdigit() else 0,
        "target_datetime": target_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "target_ts_sec": int(target_dt.timestamp()),
        "target_ts_ms": int(target_dt.timestamp() * 1000),
        "now_datetime": now.strftime("%Y-%m-%d %H:%M:%S"),
        "now_ts_sec": int(now.timestamp()),
        "now_ts_ms": int(now.timestamp() * 1000),
    }


def _redis_del_keys(host: str, port: int, password: str, db: int, keys: List[str], safety_cfg: Dict[str, Any]) -> List[str]:
    """Minimal zero-dependency Redis RESP client for optional test-cache clearing."""
    allowed_redis = [str(h).strip().lower() for h in (safety_cfg.get("allowed_redis_hosts") or []) if str(h).strip()]
    if host.strip().lower() not in allowed_redis:
        raise DbSafetyError(f"安全拦截：Redis 主机 '{host}' 不在白名单 allowed_redis_hosts={allowed_redis} 内！")

    def _send(sock: socket.socket, *parts: str) -> str:
        payload = f"*{len(parts)}\r\n" + "".join(f"${len(p.encode('utf-8'))}\r\n{p}\r\n" for p in parts)
        sock.sendall(payload.encode("utf-8"))
        return sock.recv(4096).decode("utf-8", "replace").strip()

    results: List[str] = []
    with socket.create_connection((host, port), timeout=5) as sock:
        if password:
            auth_resp = _send(sock, "AUTH", password)
            if not auth_resp.startswith("+OK"):
                raise DbSafetyError(f"Redis AUTH 失败: {auth_resp}")
        if db:
            sel_resp = _send(sock, "SELECT", str(db))
            if not sel_resp.startswith("+OK"):
                raise DbSafetyError(f"Redis SELECT {db} 失败: {sel_resp}")
        for key in keys:
            resp = _send(sock, "DEL", key)
            results.append(f"DEL {key} -> {resp}")
    return results


def _execute_recipe_on_connection(
    conn: Any,
    recipe: Dict[str, Any],
    params: Dict[str, Any],
    apply_changes: bool,
    backup_dir: Path,
    param_style: str = "pyformat",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Run SELECT snapshots first, then transactional writes with rowcount circuit breaker."""
    max_rows = int(recipe.get("max_affected_rows", 5))
    snapshots: List[Dict[str, Any]] = []
    write_results: List[Dict[str, Any]] = []

    def _adapt(sql: str) -> Tuple[str, Any]:
        if param_style == "pyformat":
            return sql, params
        # Convert %(key)s to :key for sqlite3 self-testing
        return re.sub(r"%\(([a-zA-Z0-9_]+)\)s", r":\1", sql), params

    cur = conn.cursor()
    try:
        shard_val = _resolve_dynamic_shard(cur, recipe, params, _adapt)
        if shard_val:
            print(f"[SafeDB] 已从主表自动解析分表后缀: shard={shard_val}")

        def _render_table_shard(sql_text: str) -> str:
            return sql_text.replace("{shard}", shard_val) if shard_val else sql_text

        # 1. Pre-change read-only SELECT snapshots
        for idx, item in enumerate(recipe.get("snapshot_queries") or [], start=1):
            sql = _render_table_shard(str(item.get("sql") or ""))
            label = str(item.get("name") or f"snapshot_{idx}")
            validate_sql_statement(sql, is_write=False)
            adapted_sql, bound = _adapt(sql)
            cur.execute(adapted_sql, bound)
            cols = [d[0] for d in (cur.description or [])]
            rows = [dict(zip(cols, r)) for r in cur.fetchall()]
            snapshots.append({"name": label, "sql": sql, "row_count": len(rows), "rows": rows})

        backup_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_file = backup_dir / f"backup_uid_{params['uid']}_{ts}.json"
        backup_file.write_text(
            json.dumps(
                {"uid": params["uid"], "recipe": recipe.get("name"), "params": params, "snapshots": snapshots},
                ensure_ascii=False,
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )
        print(f"[SafeDB] 改前快照已保存: {backup_file}（共 {len(snapshots)} 组查询）")
        for s in snapshots:
            print(f"  - {s['name']}: {s['row_count']} 行 -> {json.dumps(s['rows'][:3], ensure_ascii=False, default=str)}")

        write_stmts = recipe.get("write_statements") or []
        rendered_writes = []
        for item in write_stmts:
            r_sql = _render_table_shard(str(item.get("sql") or ""))
            validate_sql_statement(r_sql, is_write=True)
            rendered_writes.append((item, r_sql))

        if not apply_changes:
            print("\n[SafeDB] 当前为 --dry-run 只读预览模式，未执行任何写入。计划写入如下：")
            for idx, (item, r_sql) in enumerate(rendered_writes, start=1):
                print(f"  {idx}. [{item.get('name', 'write')}] {r_sql}")
            print("  >>> 核对无误后，加 --apply 参数才会真正执行事务提交。")
            return snapshots, write_results

        # 2. Protected transactional writes with rowcount circuit breaker
        for idx, (item, r_sql) in enumerate(rendered_writes, start=1):
            label = str(item.get("name") or f"write_{idx}")
            step_max = int(item.get("max_rows", max_rows))
            adapted_sql, bound = _adapt(r_sql)
            cur.execute(adapted_sql, bound)
            affected = cur.rowcount
            if affected > step_max:
                conn.rollback()
                raise DbSafetyError(
                    f"熔断回滚！语句 '{label}' 影响了 {affected} 行（超过安全上限 {step_max} 行），已强制 ROLLBACK，数据库零变更！"
                )
            write_results.append({"name": label, "affected_rows": affected})
            print(f"  [Write OK] {label}: 影响 {affected} 行（上限 {step_max}）")

        conn.commit()
        print("[SafeDB] 事务已安全提交！")
        return snapshots, write_results
    except Exception:
        try:
            conn.rollback()
        except Exception:
            pass
        raise
    finally:
        cur.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="安全测试库前置造数钩子（6道硬锁 + 动态分表 + 只读查结构 + 改前快照 + 自动回滚）")
    parser.add_argument("--list-dbs", action="store_true", help="纯只读列出当前账号可见的数据库名")
    parser.add_argument("--inspect-tables", default="", help="纯只读查表结构模式（逗号分隔，支持 _X 分表通配，如 t_player,t_player_activity_X）")
    parser.add_argument("--recipe", default="", help="造数配方 JSON 路径（支持传项目包 recipes/ 下的短名）")
    parser.add_argument("--uid", default="", help="目标专属测试号 UID（必须在 allowed_test_uids 白名单中）")
    parser.add_argument("--days-ago", type=float, default=1.0, help="相对当前时间往前拨的天数（默认 1.0 = 昨天）")
    parser.add_argument("--config", default=str(ROOT / "config.json"), help="框架 config.json 路径")
    add_project_arg(parser)
    parser.add_argument("--apply", action="store_true", help="显式提交写入（不传此参数默认只读预览 --dry-run）")
    args = parser.parse_args()

    try:
        cfg, project = load_settings(Path(args.config), cli_project=args.project, required=True)
    except ProjectError as e:
        print(f"[错误] {e}", file=sys.stderr)
        return 1
    safety_cfg = cfg.get("safety") or {}
    db_host = os.environ.get("QA_DB_HOST", "").strip()
    db_port = int(os.environ.get("QA_DB_PORT", "3306").strip() or "3306")
    db_user = os.environ.get("QA_DB_USER", "").strip()
    db_pass = os.environ.get("QA_DB_PASSWORD", "")

    if args.list_dbs:
        try:
            validate_db_host_only(db_host, safety_cfg)
            if not db_user:
                raise DbSafetyError("缺少环境变量 QA_DB_USER。")
            import pymysql  # noqa: PLC0415

            conn = pymysql.connect(host=db_host, port=db_port, user=db_user, password=db_pass, charset="utf8mb4", autocommit=True, connect_timeout=8)
            try:
                cur = conn.cursor()
                cur.execute("SHOW DATABASES")
                dbs = [r[0] for r in cur.fetchall()]
                cur.close()
            finally:
                conn.close()
            print(json.dumps({"databases": dbs}, ensure_ascii=False, indent=2))
            return 0
        except DbSafetyError as e:
            print(f"[安全拦截] {e}", file=sys.stderr)
            return 2
        except Exception as e:
            print(f"[查询失败] {e}", file=sys.stderr)
            return 1

    if args.inspect_tables:
        db_name = os.environ.get("QA_DB_NAME", "game").strip()
        try:
            validate_db_host_only(db_host, safety_cfg)
            if not db_user:
                raise DbSafetyError("缺少环境变量 QA_DB_USER。")
            import pymysql  # noqa: PLC0415

            conn = pymysql.connect(
                host=db_host,
                port=db_port,
                user=db_user,
                password=db_pass,
                database=db_name,
                charset="utf8mb4",
                autocommit=True,
                connect_timeout=8,
            )
            try:
                schema = inspect_tables_readonly(conn, args.inspect_tables.split(","))
            finally:
                conn.close()
            print(json.dumps(schema, ensure_ascii=False, indent=2))
            return 0
        except DbSafetyError as e:
            print(f"[安全拦截] {e}", file=sys.stderr)
            return 2
        except Exception as e:
            print(f"[查询失败] {e}", file=sys.stderr)
            return 1

    if not args.recipe:
        print("[错误] 请提供 --recipe 或使用 --inspect-tables 只读查表结构。", file=sys.stderr)
        return 1

    try:
        recipe_path = resolve_recipe_path(args.recipe, project)
    except FileNotFoundError as e:
        print(f"[错误] {e}", file=sys.stderr)
        return 1

    recipe = json.loads(recipe_path.read_text(encoding="utf-8-sig"))
    db_name = os.environ.get("QA_DB_NAME", recipe.get("default_db_name", "game")).strip()

    try:
        validate_db_target(db_host, args.uid, safety_cfg)
        if not db_user:
            raise DbSafetyError("缺少环境变量 QA_DB_USER。")

        import pymysql  # noqa: PLC0415

        params = build_template_params(args.uid, args.days_ago)
        conn = pymysql.connect(
            host=db_host,
            port=db_port,
            user=db_user,
            password=db_pass,
            database=db_name,
            charset="utf8mb4",
            autocommit=False,
            connect_timeout=8,
        )
        try:
            _execute_recipe_on_connection(
                conn=conn,
                recipe=recipe,
                params=params,
                apply_changes=args.apply,
                backup_dir=get_runs_dir(cfg) / "db_backups",
                param_style="pyformat",
            )
        finally:
            conn.close()

        redis_keys_tpl = recipe.get("redis_clear_keys") or []
        if args.apply and redis_keys_tpl:
            r_host = os.environ.get("QA_REDIS_HOST", "").strip()
            r_port = int(os.environ.get("QA_REDIS_PORT", "6379").strip() or "6379")
            r_pass = os.environ.get("QA_REDIS_PASSWORD", "")
            r_db = int(os.environ.get("QA_REDIS_DB", "0").strip() or "0")
            if r_host:
                keys = [k.format(**params) for k in redis_keys_tpl]
                res = _redis_del_keys(r_host, r_port, r_pass, r_db, keys, safety_cfg)
                print("[SafeDB] Redis 清理结果:", "; ".join(res))
        return 0
    except DbSafetyError as e:
        print(f"[安全拦截] {e}", file=sys.stderr)
        return 2
    except Exception as e:
        print(f"[执行失败] {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
