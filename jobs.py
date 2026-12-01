"""Background analysis jobs with live progress.

Scans run in a small thread pool so the browser can poll for progress
instead of holding one long HTTP request open. Job state lives in memory,
which is fine for the single-process deployment in the Dockerfile; finished
results are also saved to the database (see ``accounts.save_scan``).
"""

from __future__ import annotations

import secrets
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Optional

MAX_WORKERS = 2
JOB_TTL_SECONDS = 3600

_executor = ThreadPoolExecutor(max_workers=MAX_WORKERS, thread_name_prefix="scan")
_jobs: dict[str, dict] = {}
_lock = threading.Lock()


class Job:
    """Handle passed to the work function so it can report progress."""

    def __init__(self, job_id: str):
        self.id = job_id

    def step(self, text: str) -> None:
        with _lock:
            job = _jobs.get(self.id)
            if job is not None:
                job["steps"].append({"t": round(time.time() - job["created"], 1), "text": text})


def _cleanup() -> None:
    cutoff = time.time() - JOB_TTL_SECONDS
    for jid in [j for j, v in _jobs.items() if v["created"] < cutoff]:
        _jobs.pop(jid, None)


def submit(work: Callable[[Job], dict], on_error: Optional[Callable[[], None]] = None) -> str:
    """Run ``work(job)`` in the background. It returns the success payload dict.

    If it raises, the job is marked failed with a user-safe message (an
    exception's message is shown only for ``UserFacingError``) and
    ``on_error`` runs (used to refund quota).
    """
    job_id = secrets.token_urlsafe(16)
    with _lock:
        _cleanup()
        _jobs[job_id] = {"status": "queued", "steps": [], "created": time.time(), "result": None, "error": None}

    def run():
        with _lock:
            _jobs[job_id]["status"] = "running"
        try:
            result = work(Job(job_id))
            with _lock:
                _jobs[job_id].update(status="done", result=result)
        except Exception as exc:
            traceback.print_exc()
            message = str(exc) if isinstance(exc, UserFacingError) else "Could not analyze this video. Is it a valid video file?"
            if on_error:
                try:
                    on_error()
                except Exception:
                    traceback.print_exc()
            with _lock:
                _jobs[job_id].update(status="error", error=message)

    _executor.submit(run)
    return job_id


def get(job_id: str) -> Optional[dict]:
    with _lock:
        job = _jobs.get(job_id)
        if job is None:
            return None
        return {
            "status": job["status"],
            "steps": list(job["steps"]),
            "result": job["result"],
            "error": job["error"],
            "elapsed": round(time.time() - job["created"], 1),
        }


def wait(job_id: str, timeout: float = 120.0) -> Optional[dict]:
    """Block until a job finishes (used by tests)."""
    end = time.time() + timeout
    while time.time() < end:
        job = get(job_id)
        if job is None or job["status"] in ("done", "error"):
            return job
        time.sleep(0.05)
    return get(job_id)


class UserFacingError(Exception):
    """An error whose message is safe and useful to show to the user."""
