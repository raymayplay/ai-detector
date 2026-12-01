"""User accounts, subscription plans and usage quotas.

Storage:
  * ``DATABASE_URL`` set (postgres://...)  -> PostgreSQL (use this when hosting, e.g. a free Neon DB).
  * otherwise                             -> local SQLite file at ``DATABASE_PATH`` (default data/app.db).

Free hosts such as Render wipe local files on every restart/deploy, so accounts
and subscriptions only persist there when DATABASE_URL points at Postgres.
"""

from __future__ import annotations

import json
import os
import secrets
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Optional

from werkzeug.security import check_password_hash, generate_password_hash

try:
    import psycopg
    from psycopg.rows import dict_row
except ImportError:  # pragma: no cover - only needed for Postgres
    psycopg = None

DB_PATH = os.environ.get("DATABASE_PATH", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "app.db"))
DATABASE_URL = os.environ.get("DATABASE_URL", "")

# scans = quick heuristic checks, deep = Claude agent investigations (per calendar month)
PLANS = {
    "anonymous": {"name": "Guest", "price": 0, "scans": 3, "deep": 0},
    "free": {"name": "Free", "price": 0, "scans": 15, "deep": 3},
    "creator": {"name": "Creator", "price": 9, "scans": 300, "deep": 100},
    "studio": {"name": "Studio", "price": 29, "scans": 2000, "deep": 600},
}
PAID_PLANS = ("creator", "studio")
ACTIVE_STATUSES = ("active", "trialing", "past_due")

_init_lock = threading.Lock()
_initialized_for: Optional[str] = None

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id {id_type},
    email TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    plan TEXT NOT NULL DEFAULT 'free',
    subscription_status TEXT,
    stripe_customer_id TEXT UNIQUE,
    stripe_subscription_id TEXT,
    current_period_end BIGINT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS usage (
    subject TEXT NOT NULL,
    period TEXT NOT NULL,
    kind TEXT NOT NULL,
    count INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (subject, period, kind)
);
CREATE TABLE IF NOT EXISTS processed_events (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS scans (
    id TEXT PRIMARY KEY,
    user_id BIGINT,
    created_at TEXT NOT NULL,
    filename TEXT,
    source TEXT,
    is_ai INTEGER NOT NULL,
    score REAL NOT NULL,
    deep INTEGER NOT NULL DEFAULT 0,
    result_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS scans_user_created ON scans (user_id, created_at);
"""


class _Conn:
    """Tiny adapter so the same SQL (with ``?`` placeholders) runs on SQLite and Postgres."""

    def __init__(self, raw, is_pg: bool):
        self.raw = raw
        self.is_pg = is_pg

    def execute(self, sql: str, params: tuple = ()):
        if self.is_pg:
            sql = sql.replace("?", "%s")
        return self.raw.execute(sql, params)

    def one(self, sql: str, params: tuple = ()) -> Optional[dict]:
        row = self.execute(sql, params).fetchone()
        return dict(row) if row is not None else None

    def all(self, sql: str, params: tuple = ()) -> list:
        return [dict(r) for r in self.execute(sql, params).fetchall()]


def _use_postgres() -> bool:
    return DATABASE_URL.startswith(("postgres://", "postgresql://"))


def _integrity_errors() -> tuple:
    errs = [sqlite3.IntegrityError]
    if psycopg is not None:
        errs.append(psycopg.errors.IntegrityError)
    return tuple(errs)


def _open() -> _Conn:
    if _use_postgres():
        if psycopg is None:
            raise RuntimeError("DATABASE_URL is set but psycopg is not installed.")
        return _Conn(psycopg.connect(DATABASE_URL, row_factory=dict_row, connect_timeout=10), True)
    os.makedirs(os.path.dirname(DB_PATH) or ".", exist_ok=True)
    raw = sqlite3.connect(DB_PATH, timeout=15)
    raw.row_factory = sqlite3.Row
    return _Conn(raw, False)


def _ensure_schema(conn: _Conn) -> None:
    global _initialized_for
    key = DATABASE_URL if _use_postgres() else DB_PATH
    if _initialized_for == key:
        return
    with _init_lock:
        if _initialized_for == key:
            return
        ddl = _SCHEMA.format(
            id_type="BIGSERIAL PRIMARY KEY" if conn.is_pg else "INTEGER PRIMARY KEY AUTOINCREMENT"
        )
        for stmt in filter(None, (s.strip() for s in ddl.split(";"))):
            conn.execute(stmt)
        conn.raw.commit()
        _initialized_for = key


@contextmanager
def _db():
    """Connection that commits on success, rolls back on error and is always closed."""
    conn = _open()
    try:
        _ensure_schema(conn)
        yield conn
        conn.raw.commit()
    except Exception:
        conn.raw.rollback()
        raise
    finally:
        conn.raw.close()


def set_db_path(path: str) -> None:
    """Use a local SQLite file (used by tests)."""
    global DB_PATH, DATABASE_URL, _initialized_for
    DB_PATH, DATABASE_URL, _initialized_for = path, "", None


def set_database_url(url: str) -> None:
    """Use a Postgres database (used by tests)."""
    global DATABASE_URL, _initialized_for
    DATABASE_URL, _initialized_for = url, None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def current_period() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m")


# ---------------------------------------------------------------- users
def create_user(email: str, password: str) -> dict:
    email = (email or "").strip().lower()
    if "@" not in email or "." not in email.split("@")[-1] or len(email) > 254:
        raise ValueError("Enter a valid email address.")
    if len(password or "") < 8:
        raise ValueError("Password must be at least 8 characters.")
    try:
        with _db() as conn:
            row = conn.one(
                "INSERT INTO users (email, password_hash, created_at) VALUES (?, ?, ?) RETURNING *",
                (email, generate_password_hash(password), _now()),
            )
    except _integrity_errors():
        raise ValueError("An account with this email already exists.")
    return _public(row)


def authenticate(email: str, password: str) -> Optional[dict]:
    email = (email or "").strip().lower()
    with _db() as conn:
        row = conn.one("SELECT * FROM users WHERE email = ?", (email,))
    if row and check_password_hash(row["password_hash"], password or ""):
        return _public(row)
    return None


def get_user(user_id) -> Optional[dict]:
    if user_id is None:
        return None
    with _db() as conn:
        row = conn.one("SELECT * FROM users WHERE id = ?", (int(user_id),))
    return _public(row) if row else None


def find_user_by_customer(customer_id: str) -> Optional[dict]:
    with _db() as conn:
        row = conn.one("SELECT * FROM users WHERE stripe_customer_id = ?", (customer_id,))
    return _public(row) if row else None


def _public(row: dict) -> dict:
    d = dict(row)
    d.pop("password_hash", None)
    d["effective_plan"] = effective_plan(d)
    return d


def effective_plan(user: Optional[dict]) -> str:
    if not user:
        return "anonymous"
    plan = user.get("plan") or "free"
    if plan in PAID_PLANS and user.get("subscription_status") not in ACTIVE_STATUSES:
        return "free"
    return plan if plan in PLANS else "free"


def set_stripe_customer(user_id: int, customer_id: str) -> None:
    with _db() as conn:
        conn.execute("UPDATE users SET stripe_customer_id = ? WHERE id = ?", (customer_id, user_id))


def update_subscription(user_id: int, *, plan: str, status: Optional[str],
                        subscription_id: Optional[str], period_end: Optional[int],
                        customer_id: Optional[str] = None) -> None:
    if plan not in PLANS:
        plan = "free"
    with _db() as conn:
        conn.execute(
            """UPDATE users SET plan = ?, subscription_status = ?, stripe_subscription_id = ?,
               current_period_end = ?, stripe_customer_id = COALESCE(?, stripe_customer_id)
               WHERE id = ?""",
            (plan, status, subscription_id, period_end, customer_id, user_id),
        )


def mark_event_processed(event_id: str) -> bool:
    """Record a webhook event id. Returns False if it was already processed."""
    with _db() as conn:
        row = conn.one(
            "INSERT INTO processed_events (id, created_at) VALUES (?, ?) ON CONFLICT (id) DO NOTHING RETURNING id",
            (event_id, _now()),
        )
    return row is not None


# ---------------------------------------------------------------- usage
def usage_for(subject: str) -> dict:
    with _db() as conn:
        rows = conn.all(
            "SELECT kind, count FROM usage WHERE subject = ? AND period = ?",
            (subject, current_period()),
        )
    out = {"scans": 0, "deep": 0}
    out.update({r["kind"]: r["count"] for r in rows})
    return out


def try_consume(subject: str, plan: str, kind: str) -> bool:
    """Atomically use one unit of quota. Returns False when the limit is reached.

    A single upsert with a WHERE guard keeps this correct across several server
    processes without any application-level lock.
    """
    limit = PLANS.get(plan, PLANS["anonymous"])[kind]
    if limit <= 0:
        return False
    with _db() as conn:
        row = conn.one(
            """INSERT INTO usage (subject, period, kind, count) VALUES (?, ?, ?, 1)
               ON CONFLICT (subject, period, kind) DO UPDATE SET count = usage.count + 1
               WHERE usage.count < ?
               RETURNING count""",
            (subject, current_period(), kind, limit),
        )
    return row is not None


def refund(subject: str, kind: str) -> None:
    """Give a unit back (used when an analysis fails for reasons outside the user's control)."""
    with _db() as conn:
        conn.execute(
            """UPDATE usage SET count = CASE WHEN count > 0 THEN count - 1 ELSE 0 END
               WHERE subject = ? AND period = ? AND kind = ?""",
            (subject, current_period(), kind),
        )


# ---------------------------------------------------------------- saved scans
def save_scan(user_id: Optional[int], data: dict, source: str) -> str:
    """Store a finished result. Returns an unguessable id used in share links."""
    scan_id = secrets.token_urlsafe(9)
    with _db() as conn:
        conn.execute(
            """INSERT INTO scans (id, user_id, created_at, filename, source, is_ai, score, deep, result_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (scan_id, user_id, _now(), str(data.get("filename") or "")[:300], source,
             1 if data.get("is_ai") else 0, float(data.get("score") or 0),
             1 if data.get("agent") else 0, json.dumps(data)),
        )
    return scan_id


def get_scan(scan_id: str) -> Optional[dict]:
    with _db() as conn:
        row = conn.one("SELECT * FROM scans WHERE id = ?", (scan_id,))
    if not row:
        return None
    return {"id": row["id"], "created_at": row["created_at"], "source": row["source"],
            "data": json.loads(row["result_json"])}


def list_scans(user_id: int, limit: int = 50) -> list:
    with _db() as conn:
        return conn.all(
            """SELECT id, created_at, filename, source, is_ai, score, deep FROM scans
               WHERE user_id = ? ORDER BY created_at DESC LIMIT ?""",
            (user_id, limit),
        )


def delete_scan(user_id: int, scan_id: str) -> bool:
    with _db() as conn:
        row = conn.one("DELETE FROM scans WHERE id = ? AND user_id = ? RETURNING id", (scan_id, user_id))
    return row is not None
