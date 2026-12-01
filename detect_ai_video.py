import argparse
import json
import os
import re
import subprocess
from typing import Optional

try:
    from frame_analyzer import analyze_frames
    _FRAME_ANALYSIS_AVAILABLE = True
except ImportError:
    _FRAME_ANALYSIS_AVAILABLE = False


KNOWN_AI_ENCODER_SIGNATURES = [
    'sora', 'runway', 'pika', 'kling', 'luma', 'dream machine',
    'midjourney', 'stable video', 'animatediff', 'modelscope',
    'gen-2', 'gen-3', 'gen2', 'gen3', 'wan2', 'cogvideo',
    'hunyuanvideo', 'mochi', 'ltx-video', 'veo', 'imagen video',
    'haiper', 'genmo',
]

_BL = r'(?<![a-z])'  # boundary: not preceded by a letter (digits/_/-/. all OK)
_BR = r'(?![a-z])'   # boundary: not followed by a letter

AI_FILENAME_PATTERNS = [
    rf'{_BL}ai[_\-\s]?generated{_BR}',
    rf'{_BL}deepfake{_BR}',
    rf'{_BL}synthetic{_BR}',
    rf'{_BL}sora{_BR}',
    rf'{_BL}runway{_BR}',
    rf'{_BL}pika{_BR}',
    rf'{_BL}kling{_BR}',
    rf'{_BL}midjourney{_BR}',
    rf'{_BL}stable[_\-\s]?diffusion{_BR}',
    rf'{_BL}veo{_BR}',
    rf'{_BL}imagen{_BR}',
    rf'{_BL}dall[_\-\s]?e{_BR}',
    rf'{_BL}generative{_BR}',
    rf'{_BL}llm[_\-\s]?video{_BR}',
]


AI_THRESHOLD = 0.65

# Strings found inside C2PA / Content Credentials manifests written by AI tools.
C2PA_AI_GENERATORS = [
    b'openai', b'sora', b'dall-e', b'dall\xc2\xb7e', b'adobe firefly', b'firefly',
    b'google veo', b'veo', b'imagen', b'runway', b'midjourney', b'trainedalgorithmicmedia',
    b'compositesynthetic', b'algorithmicmedia',
]

# Container tags that phones/cameras write and AI generators normally do not.
CAMERA_DEVICE_TAG_KEYS = (
    'com.apple.quicktime.make', 'com.apple.quicktime.model',
    'com.apple.quicktime.location.iso6709', 'com.android.version',
    'com.android.manufacturer', 'com.android.model', 'location', 'make', 'model',
)

CAMERA_ENCODER_MARKERS = ['apple', 'gopro', 'sony', 'canon', 'nikon', 'samsung', 'iphone',
                          'android', 'dji', 'panasonic', 'fujifilm', 'insta360']
EDITOR_ENCODER_MARKERS = ['adobe', 'davinci', 'premiere', 'final cut', 'finalcut', 'imovie',
                          'shotcut', 'capcut', 'handbrake', 'lavf', 'x264', 'x265']


def probe_video_metadata(video_path: str) -> dict:
    """Run ffprobe to extract encoder, codec, and stream metadata."""
    try:
        cmd = [
            'ffprobe', '-v', 'quiet', '-print_format', 'json',
            '-show_format', '-show_streams', video_path
        ]
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=30
        )
        if result.returncode != 0:
            return {}
        return json.loads(result.stdout)
    except (subprocess.TimeoutExpired, json.JSONDecodeError, FileNotFoundError, OSError):
        return {}


def scan_content_credentials(video_path: str, chunk: int = 4 * 1024 * 1024) -> dict:
    """Look for an embedded C2PA (Content Credentials) manifest.

    Sora, Firefly, some Veo exports and many editors embed C2PA manifests in a
    JUMBF box. We do not cryptographically verify the manifest here; we only
    report its presence and any generator names / AI source types it mentions.
    """
    found = {"present": False, "ai_markers": []}
    try:
        size = os.path.getsize(video_path)
        with open(video_path, 'rb') as fh:
            head = fh.read(chunk)
            tail = b''
            if size > chunk:
                fh.seek(max(size - chunk, chunk))
                tail = fh.read(chunk)
    except OSError:
        return found
    blob = (head + tail).lower()
    if b'c2pa' in blob or b'jumbf' in blob:
        found["present"] = True
        for marker in C2PA_AI_GENERATORS:
            idx = blob.find(marker)
            # Only count generator names that sit near the manifest data.
            if idx != -1 and (b'c2pa' in blob[max(0, idx - 65536): idx + 65536]):
                found["ai_markers"].append(marker.decode('utf-8', 'ignore'))
    return found


def summarize_metadata(metadata: dict) -> dict:
    """Flatten ffprobe output into the fields the detector and agent care about."""
    fmt = metadata.get('format', {}) or {}
    fmt_tags = {str(k).lower(): str(v) for k, v in (fmt.get('tags', {}) or {}).items()}
    video = next((s for s in metadata.get('streams', []) or [] if s.get('codec_type') == 'video'), {})
    audio = next((s for s in metadata.get('streams', []) or [] if s.get('codec_type') == 'audio'), None)
    stream_tags = {}
    for stream in metadata.get('streams', []) or []:
        for k, v in (stream.get('tags', {}) or {}).items():
            stream_tags[str(k).lower()] = str(v)
    fps = None
    rate = video.get('avg_frame_rate') or video.get('r_frame_rate')
    if rate and '/' in rate:
        num, den = rate.split('/', 1)
        try:
            fps = round(float(num) / float(den), 3) if float(den) else None
        except ValueError:
            fps = None
    try:
        duration = round(float(fmt.get('duration', 0) or 0), 3)
    except ValueError:
        duration = 0.0
    return {
        "container": fmt.get('format_name'),
        "duration_s": duration,
        "bit_rate": fmt.get('bit_rate'),
        "video_codec": video.get('codec_name'),
        "width": video.get('width'),
        "height": video.get('height'),
        "fps": fps,
        "pix_fmt": video.get('pix_fmt'),
        "has_audio": audio is not None,
        "audio_codec": (audio or {}).get('codec_name'),
        "format_tags": fmt_tags,
        "stream_tags": stream_tags,
    }


def analyze_video_characteristics(video_path: str, debug: bool = False,
                                  original_filename: Optional[str] = None,
                                  run_frames: bool = True) -> dict:
    """
    Fast, local heuristic screen for AI-generation indicators.

    Signals (strongest first):
      1. C2PA / Content Credentials manifest naming an AI generator.
      2. Encoder / metadata tags naming a known AI video tool.
      3. Camera-device tags (make/model/GPS) that point to a real capture.
      4. Frame statistics (grain, palette, motion) — weak, heuristic.
      5. Explicit AI words in the original filename — weak, easily faked.
    """
    file_size_mb = round(os.path.getsize(video_path) / (1024 * 1024), 2)
    display_name = original_filename or os.path.basename(video_path)

    result = {
        "file": display_name,
        "size_mb": file_size_mb,
        "ai_score": 0.0,
        "is_ai_generated": False,
        "confidence": "Low",
        "detection_factors": [],
        "authenticity_factors": [],
        "metadata": {},
        "content_credentials": {},
    }

    score = 0.0
    factors = result["detection_factors"]
    auth_factors = result["authenticity_factors"]

    # ---- Factor 1: C2PA content credentials ----
    c2pa = scan_content_credentials(video_path)
    result["content_credentials"] = c2pa
    if c2pa["ai_markers"]:
        score += 0.9
        factors.append(
            "Content Credentials (C2PA) manifest references an AI generator: "
            + ', '.join(sorted(set(c2pa["ai_markers"])))
        )
    elif c2pa["present"]:
        auth_factors.append("Content Credentials (C2PA) manifest present without AI generator markers")

    # ---- Factor 2: Encoder / metadata signatures ----
    metadata = probe_video_metadata(video_path)
    summary = summarize_metadata(metadata) if metadata else {}
    result["metadata"] = summary
    tag_values = list((summary.get("format_tags") or {}).values()) + \
        list((summary.get("stream_tags") or {}).values())
    metadata_blob = ' | '.join(v.lower() for v in tag_values)

    matched_signatures = [
        sig for sig in KNOWN_AI_ENCODER_SIGNATURES
        if re.search(rf'(?<![a-z]){re.escape(sig)}(?![a-z])', metadata_blob)
    ]
    if matched_signatures:
        score += 0.85
        factors.append(
            f"AI tool signature found in video metadata: {', '.join(matched_signatures)}"
        )

    # ---- Factor 3: Camera / device provenance ----
    all_tags = {**(summary.get("format_tags") or {}), **(summary.get("stream_tags") or {})}
    device_keys = [k for k in CAMERA_DEVICE_TAG_KEYS if k in all_tags]
    if device_keys and not matched_signatures:
        score -= 0.25
        auth_factors.append(
            "Camera device metadata present (" + ', '.join(device_keys[:4]) + ")"
        )
    elif metadata_blob and not matched_signatures:
        if any(m in metadata_blob for m in CAMERA_ENCODER_MARKERS):
            score -= 0.1
            auth_factors.append("Encoder/handler matches a camera or phone vendor")
        elif any(m in metadata_blob for m in EDITOR_ENCODER_MARKERS):
            auth_factors.append("Encoded by a standard editor/encoder (provenance unknown)")

    if summary and not summary.get("has_audio"):
        # Many generators output silent clips; plenty of real clips are silent too.
        score += 0.05
        factors.append("No audio track (weak indicator)")

    # ---- Factor 4: Filename markers (weak: filenames are user-controlled) ----
    filename = display_name.lower()
    filename_matches = set()
    for pattern in AI_FILENAME_PATTERNS:
        match = re.search(pattern, filename)
        if match:
            filename_matches.add(match.group(0))
    if filename_matches:
        score += 0.25
        factors.append(
            f"Filename mentions AI terms (weak, user-controlled): {', '.join(sorted(filename_matches))}"
        )

    if not metadata_blob and not matched_signatures and not c2pa["present"]:
        score += 0.05
        factors.append("Video metadata is missing or stripped (weak indicator)")

    # ---- Factor 5: Visual frame analysis ----
    if run_frames and _FRAME_ANALYSIS_AVAILABLE:
        try:
            frame_result = analyze_frames(video_path)
            score += frame_result.get("score", 0.0)
            result["frame_score"] = frame_result.get("score", 0.0)
            for f in frame_result.get("factors", []):
                factors.append(f"Visual: {f}")
            for f in frame_result.get("authenticity_factors", []):
                auth_factors.append(f"Visual: {f}")
            result["frame_details"] = frame_result.get("details", {})
        except Exception as e:
            if debug:
                print(f"[DEBUG] Frame analysis failed: {e}")

    # ---- Final scoring ----
    # Without hard provenance evidence, weak signals alone stay below the AI threshold.
    if not matched_signatures and not c2pa["ai_markers"]:
        score = min(score, AI_THRESHOLD - 0.05)
    score = max(0.0, min(score, 1.0))
    result["ai_score"] = round(score, 4)
    result["is_ai_generated"], result["confidence"] = classify_score(score, bool(auth_factors))

    if not factors:
        factors.append("No AI markers detected")

    if debug:
        print(f"[DEBUG] Metadata blob: {metadata_blob!r}")
        print(f"[DEBUG] Final score: {result['ai_score']} (threshold {AI_THRESHOLD})")

    return result


def classify_score(score: float, has_authenticity_signals: bool = False):
    """Map a 0..1 AI score to (is_ai, confidence)."""
    if score >= AI_THRESHOLD:
        return True, ("High" if score >= 0.85 else "Medium")
    if score >= 0.35:
        return False, "Low"
    return False, ("High" if has_authenticity_signals and score < 0.15 else "Medium")


def detect_video_local(video_path: str, save_json: Optional[str] = None, debug: bool = False) -> int:
    """Local video analysis without external APIs or services."""

    if not os.path.isfile(video_path):
        print(f"File not found: {video_path}")
        return 2

    print(f"\nAnalyzing video: {os.path.basename(video_path)}")
    print("=" * 60)

    result = analyze_video_characteristics(video_path, debug=debug)

    print("\nDETECTION RESULTS:")
    print(f"   File: {result['file']}")
    print(f"   Size: {result['size_mb']} MB")
    print(f"   AI Score: {result['ai_score']:.4f} (threshold: {AI_THRESHOLD})")
    print(f"   Confidence: {result['confidence']}")
    print(f"   Status: {'AI GENERATED' if result['is_ai_generated'] else 'AUTHENTIC'}")

    if result["detection_factors"]:
        print("\nDetection Factors:")
        for factor in result["detection_factors"]:
            print(f"   - {factor}")

    if result["authenticity_factors"]:
        print("\nAuthenticity Indicators:")
        for factor in result["authenticity_factors"]:
            print(f"   - {factor}")

    print("=" * 60)

    if save_json:
        try:
            with open(save_json, "w", encoding="utf-8") as fh:
                json.dump(result, fh, indent=2)
            print(f"\nSaved result to {save_json}")
        except Exception as e:
            print(f"Failed to save JSON: {e}")

    return 0


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Local video AI detection (no external APIs)."
    )
    parser.add_argument("video", nargs="?", default=None, help="Path to video file to analyze")
    parser.add_argument("--save-json", help="Path to save analysis result")
    parser.add_argument("--debug", action="store_true", help="Enable debug output")

    args = parser.parse_args(argv)

    video_path = args.video
    if not video_path:
        print("Please provide a video file path.")
        return 1

    return detect_video_local(video_path, save_json=args.save_json, debug=bool(args.debug))


if __name__ == "__main__":
    raise SystemExit(main())
