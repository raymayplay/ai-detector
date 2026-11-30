"""User accounts, subscription plans and usage quotas (SQLite)."""

from __future__ import annotations

import os
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Optional

from werkzeug.security import check_password_hash, generate_password_hash

DB_PATH = os.environ.get("DATABASE_PATH", os.path.join(os.path.dirname(__file__), "data", "app.db"))

# scans = quick heuristic checks, deep = Claude agent investigations (per calendar month)
PLANS = {
    "anonymous": {"name": "Guest", "price": 0, "scans": 3, "deep": 0},
    "free": {"name": "Free", "price": 0, "scans": 15, "deep": 3},
    "creator": {"name": "Creator", "price": 9, "scans": 300, "deep": 100},
    "studio": {"name": "Studio", "price": 29, "scans": 2000, "deep": 600},
}
PAID_PLANS = ("creator", "studio")
ACTIVE_STATUSES = ("active", "trialing", "past_due")

_lock = threading.Lock()
_db_path_initialized: Optional[str] = None


def _connect() -> sqlite3.Connection:
    global _db_path_initialized
    path = DB_PATH
    if _db_path_initialized != path:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row
    if _db_path_initialized != path:
        _init(conn)
        _db_path_initialized = path
    return conn


@contextmanager
def _db():
    """Connection that commits on success and is always closed."""
    conn = _connect()
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def _init(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            plan TEXT NOT NULL DEFAULT 'free',
            subscription_status TEXT,
            stripe_customer_id TEXT UNIQUE,
            stripe_subscription_id TEXT,
            current_period_end INTEGER,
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
        """
    )
    conn.commit()


def set_db_path(path: str) -> None:
    """Point the module at another database (used by tests)."""
    global DB_PATH
    DB_PATH = path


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
    with _lock, _db() as conn:
        try:
            cur = conn.execute(
                "INSERT INTO users (email, password_hash, created_at) VALUES (?, ?, ?)",
                (email, generate_password_hash(password), _now()),
            )
        except sqlite3.IntegrityError:
            raise ValueError("An account with this email already exists.")
        return get_user(cur.lastrowid, conn)


def authenticate(email: str, password: str) -> Optional[dict]:
    email = (email or "").strip().lower()
    with _db() as conn:
        row = conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
    if row and check_password_hash(row["password_hash"], password or ""):
        return _public(row)
    return None


def get_user(user_id, conn: Optional[sqlite3.Connection] = None) -> Optional[dict]:
    if user_id is None:
        return None
    own = conn is None
    conn = conn or _connect()
    try:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return _public(row) if row else None
    finally:
        if own:
            conn.close()


def find_user_by_customer(customer_id: str) -> Optional[dict]:
    with _db() as conn:
        row = conn.execute("SELECT * FROM users WHERE stripe_customer_id = ?", (customer_id,)).fetchone()
    return _public(row) if row else None


def _public(row: sqlite3.Row) -> dict:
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
    with _lock, _db() as conn:
        conn.execute("UPDATE users SET stripe_customer_id = ? WHERE id = ?", (customer_id, user_id))


def update_subscription(user_id: int, *, plan: str, status: Optional[str],
                        subscription_id: Optional[str], period_end: Optional[int],
                        customer_id: Optional[str] = None) -> None:
    if plan not in PLANS:
        plan = "free"
    with _lock, _db() as conn:
        conn.execute(
            """UPDATE users SET plan = ?, subscription_status = ?, stripe_subscription_id = ?,
               current_period_end = ?, stripe_customer_id = COALESCE(?, stripe_customer_id)
               WHERE id = ?""",
            (plan, status, subscription_id, period_end, customer_id, user_id),
        )


def mark_event_processed(event_id: str) -> bool:
    """Record a webhook event id. Returns False if it was already processed."""
    with _lock, _db() as conn:
        try:
            conn.execute("INSERT INTO processed_events (id, created_at) VALUES (?, ?)", (event_id, _now()))
            return True
        except sqlite3.IntegrityError:
            return False


# ---------------------------------------------------------------- usage
def usage_for(subject: str) -> dict:
    with _db() as conn:
        rows = conn.execute(
            "SELECT kind, count FROM usage WHERE subject = ? AND period = ?",
            (subject, current_period()),
        ).fetchall()
    out = {"scans": 0, "deep": 0}
    out.update({r["kind"]: r["count"] for r in rows})
    return out


def try_consume(subject: str, plan: str, kind: str) -> bool:
    """Atomically use one unit of quota. Returns False when the limit is reached."""
    limit = PLANS.get(plan, PLANS["anonymous"])[kind]
    period = current_period()
    with _lock, _db() as conn:
        row = conn.execute(
            "SELECT count FROM usage WHERE subject = ? AND period = ? AND kind = ?",
            (subject, period, kind),
        ).fetchone()
        used = row["count"] if row else 0
        if used >= limit:
            return False
        conn.execute(
            """INSERT INTO usage (subject, period, kind, count) VALUES (?, ?, ?, 1)
               ON CONFLICT(subject, period, kind) DO UPDATE SET count = count + 1""",
            (subject, period, kind),
        )
        return True


def refund(subject: str, kind: str) -> None:
    """Give a unit back (used when an analysis fails for reasons outside the user's control)."""
    with _lock, _db() as conn:
        conn.execute(
            "UPDATE usage SET count = MAX(count - 1, 0) WHERE subject = ? AND period = ? AND kind = ?",
            (subject, current_period(), kind),
        )
