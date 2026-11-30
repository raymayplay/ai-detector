"""
Frame-level video analysis for AI detection.

Extracts a handful of frames using ffmpeg and computes visual statistics
that often differ between AI-generated and real-world video:

  - Color saturation uniformity   (AI tends to be uniformly saturated)
  - Edge density variance         (AI often lacks fine natural detail)
  - Temporal smoothness           (AI motion is often unnaturally smooth or jittery)
  - High-frequency content        (Laplacian variance — AI often lacks grain)
  - Color palette concentration   (AI tends to use a narrower palette)

These are heuristics, not a trained model. They contribute to a combined score.
"""
import os
import subprocess
import tempfile
import shutil

try:
    import numpy as np
    from PIL import Image
    _LIBS_OK = True
except ImportError:
    _LIBS_OK = False


def _probe_duration(video_path: str) -> float:
    try:
        probe = subprocess.run(
            ['ffprobe', '-v', 'quiet', '-show_entries', 'format=duration',
             '-of', 'default=noprint_wrappers=1:nokey=1', video_path],
            capture_output=True, text=True, timeout=15
        )
        return float(probe.stdout.strip())
    except (ValueError, AttributeError, subprocess.TimeoutExpired, FileNotFoundError, OSError):
        return 0.0


def sample_timestamps(duration: float, num_frames: int, analyze_until: float = 60.0) -> list:
    """Evenly spaced timestamps strictly inside the clip (works for very short clips)."""
    if duration <= 0:
        return []
    window = min(duration, analyze_until)
    step = window / (num_frames + 1)
    return [round(step * (i + 1), 3) for i in range(num_frames)]


def extract_frame_at(video_path: str, ts: float, max_dim: int = 320, count: int = 1) -> list:
    """Extract ``count`` consecutive frames starting at ``ts`` seconds."""
    if not _LIBS_OK:
        return []
    tmpdir = tempfile.mkdtemp(prefix="frames_")
    try:
        out_pattern = os.path.join(tmpdir, "f%03d.png")
        cmd = [
            'ffmpeg', '-loglevel', 'error', '-y',
            '-ss', f'{max(ts, 0):.3f}', '-i', video_path,
            '-frames:v', str(count),
            '-vf', f"scale='min({max_dim},iw)':-2",
            out_pattern,
        ]
        try:
            subprocess.run(cmd, capture_output=True, timeout=20)
        except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
            return []
        frames = []
        for name in sorted(os.listdir(tmpdir)):
            try:
                img = Image.open(os.path.join(tmpdir, name)).convert('RGB')
                img.load()
                frames.append(img)
            except Exception:
                pass
        return frames
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def extract_frames(video_path: str, num_frames: int = 8, max_dim: int = 320,
                   with_pairs: bool = False):
    """Extract evenly spaced frames from a video.

    Returns a list of PIL Images. With ``with_pairs=True`` returns a list of
    (frame, next_frame_or_None) tuples, where next_frame is the frame directly
    after it — used to measure real short-term motion rather than comparing
    frames several seconds apart.
    """
    if not _LIBS_OK:
        return []
    duration = _probe_duration(video_path)
    out = []
    for ts in sample_timestamps(duration, num_frames):
        got = extract_frame_at(video_path, ts, max_dim=max_dim, count=2 if with_pairs else 1)
        if not got:
            continue
        if with_pairs:
            out.append((got[0], got[1] if len(got) > 1 else None))
        else:
            out.append(got[0])
    return out


def _laplacian_variance(gray: 'np.ndarray') -> float:
    """Approximate Laplacian variance (a measure of high-frequency detail / grain)."""
    g = gray.astype(np.float32)
    lap = (
        -4 * g
        + np.roll(g, 1, axis=0) + np.roll(g, -1, axis=0)
        + np.roll(g, 1, axis=1) + np.roll(g, -1, axis=1)
    )
    return float(lap.var())


def _saturation(rgb: 'np.ndarray') -> float:
    """Mean saturation in [0, 1] using HSV-like calculation."""
    mx = np.max(rgb, axis=-1).astype(np.float32) / 255.0
    mn = np.min(rgb, axis=-1).astype(np.float32) / 255.0
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    return float(sat.mean())


def _edge_density(gray: 'np.ndarray') -> float:
    """Fraction of pixels considered 'edges' via simple gradient threshold."""
    g = gray.astype(np.float32)
    dx = np.abs(np.diff(g, axis=1))
    dy = np.abs(np.diff(g, axis=0))
    edges_x = (dx > 25).mean()
    edges_y = (dy > 25).mean()
    return float((edges_x + edges_y) / 2.0)


def _palette_concentration(rgb: 'np.ndarray') -> float:
    """
    Concentration of the color histogram in the top buckets.
    Higher = narrower palette (typical of AI generation).
    Range roughly 0..1.
    """
    quant = (rgb // 32).astype(np.int32)  # 8 bins per channel → 512 buckets
    keys = quant[..., 0] * 64 + quant[..., 1] * 8 + quant[..., 2]
    flat = keys.flatten()
    counts = np.bincount(flat, minlength=512).astype(np.float32)
    counts.sort()
    total = counts.sum()
    if total <= 0:
        return 0.0
    top16 = counts[-16:].sum()
    return float(top16 / total)


def analyze_frames(video_path: str) -> dict:
    """
    Run frame-level analysis on a video and return:
      - factors:   list of human-readable AI-suggesting findings
      - score:     additional score contribution in [0, 1]
      - details:   raw measurements for debugging
    """
    result = {
        "factors": [],
        "authenticity_factors": [],
        "score": 0.0,
        "details": {},
    }

    if not _LIBS_OK:
        return result

    pairs = extract_frames(video_path, num_frames=8, max_dim=320, with_pairs=True)
    if len(pairs) < 3:
        return result
    frames = [p[0] for p in pairs]

    arrays = [np.asarray(f) for f in frames]
    grays = [np.asarray(f.convert('L')) for f in frames]

    # Per-frame measurements
    sats = [_saturation(a) for a in arrays]
    edges = [_edge_density(g) for g in grays]
    laps = [_laplacian_variance(g) for g in grays]
    palette = [_palette_concentration(a) for a in arrays]

    # Temporal: mean absolute difference between each frame and the frame right after it.
    diffs = []
    for frame, nxt in pairs:
        if nxt is None or nxt.size != frame.size:
            continue
        a = np.asarray(frame.convert('L')).astype(np.int16)
        b = np.asarray(nxt.convert('L')).astype(np.int16)
        diffs.append(float(np.abs(a - b).mean()))

    sat_mean = float(np.mean(sats))
    sat_std = float(np.std(sats))
    edge_mean = float(np.mean(edges))
    edge_std = float(np.std(edges))
    lap_mean = float(np.mean(laps))
    palette_mean = float(np.mean(palette))
    diff_mean = float(np.mean(diffs)) if diffs else 0.0
    diff_std = float(np.std(diffs)) if diffs else 0.0

    result["details"] = {
        "frames_analyzed": len(frames),
        "saturation_mean": round(sat_mean, 4),
        "saturation_std": round(sat_std, 4),
        "edge_mean": round(edge_mean, 4),
        "edge_std": round(edge_std, 4),
        "laplacian_mean": round(lap_mean, 2),
        "palette_top16_share": round(palette_mean, 4),
        "interframe_diff_mean": round(diff_mean, 3),
        "interframe_diff_std": round(diff_std, 3),
    }

    score = 0.0

    # AI tells:

    # 1. Very narrow palette + high uniform saturation = stylized look
    if palette_mean > 0.55 and sat_mean > 0.35:
        score += 0.20
        result["factors"].append(
            f"Narrow color palette with high saturation (palette={palette_mean:.2f}, sat={sat_mean:.2f})"
        )

    # 2. Very low high-frequency detail = lacks natural grain (AI tends to be smooth)
    if lap_mean < 80:
        score += 0.20
        result["factors"].append(
            f"Very low natural detail/grain (laplacian variance={lap_mean:.0f})"
        )
    elif lap_mean > 600:
        result["authenticity_factors"].append(
            f"Strong natural detail/grain (laplacian variance={lap_mean:.0f})"
        )

    # 3. Suspicious motion characteristics: too smooth or weirdly inconsistent
    # (adjacent-frame differences; static shots are common in real footage too,
    # so this is a weak signal)
    if 0 < diff_mean < 0.6:
        score += 0.05
        result["factors"].append(
            f"Almost no frame-to-frame change (mean diff={diff_mean:.2f})"
        )
    if len(diffs) >= 3 and diff_std > diff_mean * 1.5 and diff_mean > 2:
        score += 0.10
        result["factors"].append(
            f"Inconsistent motion / temporal flicker (diff std={diff_std:.2f})"
        )

    # 4. Edge density unusually uniform across frames (AI tends to be consistent)
    if edge_std < 0.005 and edge_mean > 0:
        score += 0.10
        result["factors"].append(
            "Unnaturally consistent edge density across frames"
        )

    # 5. Very high palette concentration alone (single tone scenes)
    if palette_mean > 0.85:
        score += 0.10
        result["factors"].append(
            f"Extremely concentrated color palette ({palette_mean:.0%} of pixels in 16 buckets)"
        )

    # Soft authenticity hints
    if 1 < diff_mean < 30 and 0.05 < edge_mean < 0.4 and lap_mean > 200:
        result["authenticity_factors"].append(
            "Natural motion, detail, and edge variation across frames"
        )

    # Frame statistics are weak evidence; cap them so they can never produce an
    # "AI" verdict on their own (that needs provenance evidence or the agent).
    result["score"] = round(min(score, 0.3), 4)
    return result
