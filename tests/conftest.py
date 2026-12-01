import os
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


def _ffmpeg(*args):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *args], check=True)


@pytest.fixture(scope="session")
def videos(tmp_path_factory):
    """Small synthetic clips that exercise each detector signal."""
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    d = tmp_path_factory.mktemp("videos")
    v = {}

    # Camera-like: moving noisy scene, audio track, phone make/model tags.
    v["camera"] = str(d / "IMG_0042.mov")
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30:duration=3",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
            "-vf", "noise=alls=25:allf=t", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
            "-metadata", "com.apple.quicktime.make=Apple",
            "-metadata", "com.apple.quicktime.model=iPhone 15",
            "-movflags", "use_metadata_tags", v["camera"])

    # Encoder tag from an AI tool.
    v["ai_tagged"] = str(d / "clip.mp4")
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=320x240:rate=24:duration=2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-metadata", "comment=Generated with Runway Gen-3",
            v["ai_tagged"])

    # Plain clip with an AI-sounding filename only.
    v["named_sora"] = str(d / "my_sora_video.mp4")
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=320x240:rate=24:duration=2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", v["named_sora"])

    # C2PA manifest naming an AI generator appended to the file.
    v["c2pa"] = str(d / "export.mp4")
    shutil.copy(v["named_sora"], v["c2pa"])
    with open(v["c2pa"], "ab") as fh:
        fh.write(b"\x00\x00\x01\x00uuidjumbc2pa.manifest claim_generator OpenAI Sora "
                 b"digitalSourceType trainedAlgorithmicMedia\x00")

    # Very short clip (regression: frame sampling used to skip clips under ~5 s).
    v["short"] = str(d / "short.mp4")
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=320x240:rate=30:duration=1",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", v["short"])
    return v


@pytest.fixture()
def app_client(tmp_path, monkeypatch):
    import accounts
    import app as app_module

    pg_url = os.environ.get("TEST_DATABASE_URL")
    if pg_url:
        # Run the same suite against Postgres: start each test from empty tables.
        import psycopg
        accounts.set_database_url(pg_url)
        accounts.get_user(0)  # creates the schema
        with psycopg.connect(pg_url) as conn:
            conn.execute("TRUNCATE users, usage, processed_events, scans RESTART IDENTITY")
    else:
        accounts.set_db_path(str(tmp_path / "test.db"))
    monkeypatch.setattr(app_module, "FEEDBACK_LOG", str(tmp_path / "feedback.log"))
    monkeypatch.delenv("RESEND_API_KEY", raising=False)
    for key in ("STRIPE_SECRET_KEY", "STRIPE_WEBHOOK_SECRET", "STRIPE_PRICE_CREATOR", "STRIPE_PRICE_STUDIO"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(app_module, "agent_available", lambda: False)
    app_module.app.config["TESTING"] = True
    with app_module.app.test_client() as client:
        yield client
