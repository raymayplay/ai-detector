from detect_ai_video import analyze_video_characteristics, classify_score, scan_content_credentials
from frame_analyzer import analyze_frames, sample_timestamps


def test_sample_timestamps_stay_inside_short_clips():
    ts = sample_timestamps(1.0, 8)
    assert len(ts) == 8
    assert all(0 < t < 1.0 for t in ts)
    assert sample_timestamps(0, 8) == []


def test_frame_analysis_runs_on_one_second_clip(videos):
    r = analyze_frames(videos["short"])
    assert r["details"]["frames_analyzed"] >= 3
    assert "interframe_diff_mean" in r["details"]


def test_ai_encoder_tag_is_flagged(videos):
    r = analyze_video_characteristics(videos["ai_tagged"])
    assert r["is_ai_generated"] is True
    assert any("runway" in f.lower() for f in r["detection_factors"])


def test_c2pa_ai_manifest_is_flagged(videos):
    cc = scan_content_credentials(videos["c2pa"])
    assert cc["present"] and cc["ai_markers"]
    r = analyze_video_characteristics(videos["c2pa"])
    assert r["is_ai_generated"] is True
    assert r["confidence"] == "High"


def test_camera_metadata_counts_as_authentic(videos):
    r = analyze_video_characteristics(videos["camera"])
    assert r["is_ai_generated"] is False
    assert any("Camera device metadata" in f for f in r["authenticity_factors"])
    assert r["metadata"]["has_audio"] is True


def test_filename_alone_does_not_convict(videos):
    r = analyze_video_characteristics(videos["named_sora"])
    assert any("Filename" in f for f in r["detection_factors"])
    assert r["is_ai_generated"] is False


def test_original_filename_overrides_stored_name(videos):
    r = analyze_video_characteristics(videos["short"], original_filename="deepfake_demo.mp4")
    assert r["file"] == "deepfake_demo.mp4"
    assert any("deepfake" in f for f in r["detection_factors"])


def test_classify_score_thresholds():
    assert classify_score(0.9) == (True, "High")
    assert classify_score(0.7) == (True, "Medium")
    assert classify_score(0.5) == (False, "Low")
    assert classify_score(0.05, True) == (False, "High")
    assert classify_score(0.2) == (False, "Medium")
