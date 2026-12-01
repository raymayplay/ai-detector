import hashlib
import hmac
import io
import json
import os
import time

import pytest

import accounts
import app as app_module
import jobs
from jobs import UserFacingError


def upload(client, path, name="clip.mp4", deep=False):
    with open(path, "rb") as fh:
        data = {"video": (io.BytesIO(fh.read()), name), "deep": "1" if deep else "0"}
    return client.post("/api/analyze", data=data, content_type="multipart/form-data")


def finish(resp):
    """Wait for a queued scan and return the finished job."""
    body = resp.get_json()
    assert resp.status_code == 202, body
    job = jobs.wait(body["job_id"])
    assert job is not None
    return job


def signup(client, email="a@example.com", password="password123"):
    return client.post("/api/auth/signup", json={"email": email, "password": password})


def test_index_and_health(app_client):
    assert app_client.get("/").status_code == 200
    assert app_client.get("/health").get_json()["status"] == "ok"


def test_upload_analysis_and_cleanup(app_client, videos):
    before = set(os.listdir(app_module.UPLOAD_FOLDER))
    r = upload(app_client, videos["ai_tagged"], "clip.mp4")
    assert r.get_json()["account"]["usage"]["scans"] == 1
    job = finish(r)
    assert job["status"] == "done", job
    assert job["result"]["data"]["is_ai"] is True
    assert job["result"]["scan_id"]
    assert any("metadata" in st["text"].lower() for st in job["steps"])
    assert set(os.listdir(app_module.UPLOAD_FOLDER)) == before, "uploads must be deleted"


def test_rejects_bad_extension(app_client):
    r = app_client.post("/api/analyze", data={"video": (io.BytesIO(b"x"), "a.txt")},
                        content_type="multipart/form-data")
    assert r.status_code == 400


def test_guest_quota(app_client, videos):
    for _ in range(accounts.PLANS["anonymous"]["scans"]):
        assert finish(upload(app_client, videos["short"]))["status"] == "done"
    r = upload(app_client, videos["short"])
    assert r.status_code == 402 and r.get_json()["code"] == "quota_exceeded"


def test_failed_analysis_refunds_quota(app_client, videos, monkeypatch):
    def boom(*a, **k):
        raise ValueError("broken")
    monkeypatch.setattr(app_module, "analyze_video_characteristics", boom)
    job = finish(upload(app_client, videos["short"]))
    assert job["status"] == "error" and "valid video" in job["error"]
    assert app_client.get("/api/me").get_json()["account"]["usage"]["scans"] == 0


def test_deep_scan_requires_configuration_and_account(app_client, videos, monkeypatch):
    assert upload(app_client, videos["short"], deep=True).status_code == 503
    monkeypatch.setattr(app_module, "agent_available", lambda: True)
    r = upload(app_client, videos["short"], deep=True)
    assert r.status_code == 402 and r.get_json()["code"] == "upgrade_required"


def test_deep_scan_with_agent(app_client, videos, monkeypatch):
    monkeypatch.setattr(app_module, "agent_available", lambda: True)
    monkeypatch.setattr(app_module, "run_agent", lambda path, heuristic=None, context=None, on_step=None: on_step("Looking at frames") or {
        "verdict": "ai_generated", "ai_probability": 0.88, "confidence": "High",
        "ai_evidence": ["warping hands"], "authentic_evidence": [], "summary": "AI.",
        "steps": [{"tool": "view_frames", "input": {}}], "model": "claude-opus-5-5"})
    signup(app_client)
    job = finish(upload(app_client, videos["camera"], deep=True))
    data = job["result"]["data"]
    assert data["agent"]["verdict"] == "ai_generated"
    assert data["is_ai"] is True and data["score"] == pytest.approx(0.88)
    assert "Looking at frames" in [st["text"] for st in job["steps"]]
    assert app_client.get("/api/me").get_json()["account"]["usage"] == {"scans": 1, "deep": 1}


def test_agent_failure_falls_back_and_refunds_deep(app_client, videos, monkeypatch):
    monkeypatch.setattr(app_module, "agent_available", lambda: True)

    def fail(*a, **k):
        raise RuntimeError("api down")
    monkeypatch.setattr(app_module, "run_agent", fail)
    signup(app_client)
    job = finish(upload(app_client, videos["short"], deep=True))
    assert job["status"] == "done" and "agent_error" in job["result"]["data"]
    assert app_client.get("/api/me").get_json()["account"]["usage"] == {"scans": 1, "deep": 0}


def test_auth_flow(app_client):
    assert signup(app_client).get_json()["account"]["plan"] == "free"
    assert signup(app_client).status_code == 400  # duplicate
    app_client.post("/api/auth/logout")
    assert app_client.get("/api/me").get_json()["account"]["logged_in"] is False
    assert app_client.post("/api/auth/login", json={"email": "a@example.com", "password": "nope"}).status_code == 401
    r = app_client.post("/api/auth/login", json={"email": "A@example.com", "password": "password123"})
    assert r.get_json()["account"]["email"] == "a@example.com"
    assert signup(app_client, "bad", "password123").status_code == 400
    assert signup(app_client, "b@example.com", "short").status_code == 400


@pytest.mark.parametrize("url", [
    "http://169.254.169.254/latest/meta-data", "file:///etc/passwd",
    "https://evil.com/watch?v=x", "https://youtube.com.evil.com/x", "not a url",
])
def test_url_analysis_only_accepts_youtube(app_client, url):
    r = app_client.post("/api/analyze-url", json={"url": url})
    assert r.status_code == 400


def test_url_analysis_requires_json(app_client):
    assert app_client.post("/api/analyze-url", data="x").status_code == 400


def test_youtube_metadata_scoring():
    made = app_module.score_youtube_metadata({"title": "Epic dragon battle | AI generated with Sora",
                                              "tags": ["sora", "ai video"]})
    talk = app_module.score_youtube_metadata({"title": "Sora review: is AI video good?", "duration": 1800})
    plain = app_module.score_youtube_metadata({"title": "My trip to Rome", "categories": ["Travel & Events"]})
    assert made[0] >= 0.65 > talk[0]
    assert plain[0] == 0
    assert plain[2]


def test_checkout_requires_login_and_configuration(app_client):
    r = app_client.post("/api/create-checkout", json={"plan": "creator"})
    assert r.status_code == 401 and r.get_json()["code"] == "login_required"
    signup(app_client)
    assert app_client.post("/api/create-checkout", json={"plan": "creator"}).status_code == 503
    assert app_client.post("/api/create-checkout", json={"plan": "gold"}).status_code == 400


def _signed(payload: bytes, secret: str) -> str:
    ts = int(time.time())
    sig = hmac.new(secret.encode(), f"{ts}.".encode() + payload, hashlib.sha256).hexdigest()
    return f"t={ts},v1={sig}"


def test_stripe_webhook_updates_plan(app_client, monkeypatch):
    secret = "whsec_test"
    monkeypatch.setenv("STRIPE_WEBHOOK_SECRET", secret)
    monkeypatch.setenv("STRIPE_PRICE_CREATOR", "price_creator")
    monkeypatch.setenv("STRIPE_PRICE_STUDIO", "price_studio")
    uid = signup(app_client).get_json() and accounts.authenticate("a@example.com", "password123")["id"]
    accounts.set_stripe_customer(uid, "cus_123")

    def event(eid, etype, status):
        return json.dumps({"id": eid, "object": "event", "type": etype, "data": {"object": {
            "id": "sub_1", "object": "subscription", "customer": "cus_123", "status": status,
            "current_period_end": 1900000000,
            "items": {"data": [{"price": {"id": "price_creator"}}]}}}}).encode()

    p = event("evt_1", "customer.subscription.updated", "active")
    r = app_client.post("/api/stripe/webhook", data=p, headers={"Stripe-Signature": _signed(p, secret)})
    assert r.status_code == 200, r.get_json()
    acct = app_client.get("/api/me").get_json()["account"]
    assert acct["plan"] == "creator" and acct["limits"]["deep"] == accounts.PLANS["creator"]["deep"]

    # Replayed event is ignored.
    r = app_client.post("/api/stripe/webhook", data=p, headers={"Stripe-Signature": _signed(p, secret)})
    assert r.get_json()["result"] == "duplicate"

    # Bad signature is rejected.
    p2 = event("evt_2", "customer.subscription.deleted", "canceled")
    assert app_client.post("/api/stripe/webhook", data=p2,
                           headers={"Stripe-Signature": _signed(p2, "wrong")}).status_code == 400

    # Cancellation drops the user back to free.
    r = app_client.post("/api/stripe/webhook", data=p2, headers={"Stripe-Signature": _signed(p2, secret)})
    assert r.status_code == 200
    assert app_client.get("/api/me").get_json()["account"]["plan"] == "free"


def test_lapsed_subscription_is_free():
    assert accounts.effective_plan({"plan": "studio", "subscription_status": "canceled"}) == "free"
    assert accounts.effective_plan({"plan": "studio", "subscription_status": "active"}) == "studio"
    assert accounts.effective_plan(None) == "anonymous"


def test_feedback_is_saved(app_client):
    assert app_client.post("/api/feedback", json={"message": ""}).status_code == 400
    r = app_client.post("/api/feedback", json={"message": "<b>hi</b>", "rating": "5"})
    assert r.status_code == 200


def test_results_are_saved_shared_and_deletable(app_client, videos):
    signup(app_client)
    scan_id = finish(upload(app_client, videos["ai_tagged"], "promo.mp4"))["result"]["scan_id"]

    history = app_client.get("/api/scans").get_json()["scans"]
    assert [h["id"] for h in history] == [scan_id] and history[0]["filename"] == "promo.mp4"

    page = app_client.get(f"/r/{scan_id}")
    assert page.status_code == 200 and b"Likely AI-generated: promo.mp4" in page.data
    assert app_client.get("/r/doesnotexist").status_code == 404

    # Anyone with the link can view; only the owner can delete.
    other = app_client.application.test_client()
    assert other.get(f"/api/scans/{scan_id}").get_json()["scan"]["data"]["filename"] == "promo.mp4"
    other.post("/api/auth/signup", json={"email": "b@example.com", "password": "password123"})
    assert other.delete(f"/api/scans/{scan_id}").status_code == 404
    assert app_client.delete(f"/api/scans/{scan_id}").status_code == 200
    assert app_client.get(f"/api/scans/{scan_id}").status_code == 404


def test_guest_scans_are_not_in_anyones_history(app_client, videos):
    finish(upload(app_client, videos["short"]))
    assert app_client.get("/api/scans").status_code == 401
    signup(app_client)
    assert app_client.get("/api/scans").get_json()["scans"] == []


def test_unknown_job(app_client):
    assert app_client.get("/api/jobs/nope").status_code == 404


def test_youtube_job_error_is_shown_and_refunded(app_client, monkeypatch):
    def blocked(url):
        raise UserFacingError("YouTube is blocking requests from this server right now.")
    monkeypatch.setattr(app_module, "_fetch_info", blocked)
    job = finish(app_client.post("/api/analyze-url", json={"url": "https://youtu.be/abc"}))
    assert job["status"] == "error" and "blocking" in job["error"]
    assert app_client.get("/api/me").get_json()["account"]["usage"]["scans"] == 0


def test_youtube_job_success(app_client, monkeypatch, videos, tmp_path):
    import shutil as _sh
    monkeypatch.setattr(app_module, "_fetch_info", lambda url: {
        "title": "Dragon city | AI generated with Sora", "tags": ["sora"], "duration": 20})

    def fake_download(url, tmpdir):
        dest = os.path.join(tmpdir, "video.mp4")
        _sh.copy(videos["short"], dest)
        return dest
    monkeypatch.setattr(app_module, "download_for_analysis", fake_download)
    job = finish(app_client.post("/api/analyze-url", json={"url": "https://www.youtube.com/watch?v=abc"}))
    assert job["status"] == "done", job
    data = job["result"]["data"]
    assert data["filename"].startswith("Dragon city") and data["is_ai"] is True
    assert "frame" in data["analysis_method"]


def test_free_mode_and_site_pages(app_client):
    assert app_client.get("/api/me").get_json()["account"]["free_mode"] is True
    home = app_client.get("/")
    assert b'name="description"' in home.data and b"og:title" in home.data
    assert app_client.get("/privacy").status_code == 200
    assert b"Disallow: /api/" in app_client.get("/robots.txt").data
    assert b"<urlset" in app_client.get("/sitemap.xml").data
