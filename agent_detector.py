"""Agentic AI-video forensics powered by Claude.

The agent gets a quick heuristic report up front, then decides for itself what
to inspect: more frames at chosen timestamps, zoomed crops of faces / hands /
text, short consecutive-frame strips for temporal consistency, and raw
metadata. It finishes by calling ``submit_verdict`` with a probability and the
evidence it relied on.

The loop runs on the Messages API with tools executed locally, because the
video lives on this server and the result is needed inside the HTTP request.
If no Anthropic credentials are configured, ``agent_available()`` is False and
the app falls back to the heuristic detector.
"""

from __future__ import annotations

import base64
import io
import json
import os
from typing import Any, Callable, Optional

from detect_ai_video import (
    analyze_video_characteristics,
    probe_video_metadata,
)
from frame_analyzer import _probe_duration, extract_frame_at, sample_timestamps

try:
    import anthropic
except ImportError:  # pragma: no cover - optional dependency
    anthropic = None

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None


AGENT_MODEL = os.environ.get("AGENT_MODEL", "claude-opus-5-5")
AGENT_EFFORT = os.environ.get("AGENT_EFFORT", "medium")
MAX_AGENT_TURNS = int(os.environ.get("AGENT_MAX_TURNS", "8"))
MAX_IMAGES_PER_CALL = 6

SYSTEM_PROMPT = """You are a video forensics analyst. Your job is to decide whether a video was \
generated or substantially synthesized by an AI model (text-to-video, image-to-video, face swap / \
deepfake, lip-sync) or was captured by a real camera (possibly edited, compressed or re-encoded).

You can inspect the video with tools. Work like an investigator:
1. Read the heuristic report and metadata you are given. Content Credentials (C2PA) naming an AI \
generator, or camera make/model/GPS tags, are strong evidence; filenames and titles are weak \
because anyone can type them.
2. Look at frames across the whole clip. Then zoom into the places generators usually fail: \
hands and fingers, teeth and eyes, ears and jewellery, hair edges, written text and signage, \
reflections and shadows, background people, physics of liquids/cloth, and object permanence.
3. Use frame strips to check temporal consistency: objects morphing, textures crawling, \
identity drift, limbs merging, background warping, or unnaturally smooth "floaty" motion.
4. Also note signs of real capture: sensor noise consistent across frames, rolling shutter, \
motion blur that matches motion, focus breathing, compression artifacts typical of phones, \
coherent readable text, natural lighting continuity.

Be calibrated. Heavy compression, screen recordings, CGI/animation, and filters are not AI \
generation by themselves. Animated or CGI content that is not AI-made should be "authentic". \
If evidence is genuinely mixed or the footage is too low quality, say "uncertain" with a \
probability near 0.5 rather than guessing.

Keep tool use focused: usually 3-6 calls are enough. When done, call submit_verdict exactly once."""


TOOLS: list[dict[str, Any]] = [
    {
        "name": "view_frames",
        "description": (
            "Return still frames from the video at the given timestamps (seconds). "
            "Use to survey the clip or look at specific moments. Up to 6 timestamps per call."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "timestamps": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "Timestamps in seconds, within the video duration.",
                },
                "max_dim": {
                    "type": "integer",
                    "description": "Longest side in pixels (256-1024). Default 640.",
                },
            },
            "required": ["timestamps"],
            "additionalProperties": False,
        },
    },
    {
        "name": "zoom_region",
        "description": (
            "Crop a region of one frame at high resolution to inspect fine detail such as "
            "hands, faces, eyes, teeth, text or edges. Coordinates are fractions of the "
            "frame (0-1) from the top-left corner."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "timestamp": {"type": "number"},
                "x": {"type": "number", "description": "Left edge, 0-1"},
                "y": {"type": "number", "description": "Top edge, 0-1"},
                "width": {"type": "number", "description": "Region width, 0-1"},
                "height": {"type": "number", "description": "Region height, 0-1"},
            },
            "required": ["timestamp", "x", "y", "width", "height"],
            "additionalProperties": False,
        },
    },
    {
        "name": "frame_strip",
        "description": (
            "Return consecutive frames starting at a timestamp, tiled left-to-right into one "
            "image, to check temporal consistency (morphing, flicker, identity drift)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "start": {"type": "number", "description": "Start time in seconds"},
                "count": {"type": "integer", "description": "Number of consecutive frames (2-8)"},
            },
            "required": ["start", "count"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_metadata",
        "description": "Return the full container/stream metadata reported by ffprobe.",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "submit_verdict",
        "description": "Submit the final verdict. Call exactly once, when the investigation is done.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "verdict": {"type": "string", "enum": ["ai_generated", "authentic", "uncertain"]},
                "ai_probability": {
                    "type": "number",
                    "description": "Calibrated probability (0-1) that the video is AI-generated.",
                },
                "confidence": {"type": "string", "enum": ["High", "Medium", "Low"]},
                "ai_evidence": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Concrete observations pointing to AI generation (with timestamps).",
                },
                "authentic_evidence": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Concrete observations pointing to real capture (with timestamps).",
                },
                "summary": {"type": "string", "description": "2-3 sentence plain-language explanation."},
            },
            "required": [
                "verdict", "ai_probability", "confidence",
                "ai_evidence", "authentic_evidence", "summary",
            ],
            "additionalProperties": False,
        },
    },
]


def agent_available() -> bool:
    """True when the SDK is installed and some Anthropic credential is configured."""
    if anthropic is None or os.environ.get("DISABLE_AI_AGENT") == "1":
        return False
    return bool(
        os.environ.get("ANTHROPIC_API_KEY")
        or os.environ.get("ANTHROPIC_AUTH_TOKEN")
        or os.environ.get("ANTHROPIC_PROFILE")
    )


def _image_block(img) -> dict:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/jpeg",
            "data": base64.standard_b64encode(buf.getvalue()).decode("ascii"),
        },
    }


class VideoToolbox:
    """Executes the agent's tools against one local video file."""

    def __init__(self, video_path: str):
        self.video_path = video_path
        self.duration = _probe_duration(video_path)
        self.calls = 0

    def _clamp_ts(self, ts: float) -> float:
        if self.duration <= 0:
            return 0.0
        return min(max(float(ts), 0.0), max(self.duration - 0.05, 0.0))

    def view_frames(self, timestamps: list, max_dim: int = 640) -> list:
        max_dim = min(max(int(max_dim or 640), 256), 1024)
        blocks: list[dict] = []
        for ts in list(timestamps)[:MAX_IMAGES_PER_CALL]:
            ts = self._clamp_ts(ts)
            frames = extract_frame_at(self.video_path, ts, max_dim=max_dim)
            if frames:
                blocks.append({"type": "text", "text": f"Frame at {ts:.2f}s ({frames[0].width}x{frames[0].height})"})
                blocks.append(_image_block(frames[0]))
        if not blocks:
            return [{"type": "text", "text": "Could not extract frames at those timestamps."}]
        return blocks

    def zoom_region(self, timestamp: float, x: float, y: float, width: float, height: float) -> list:
        ts = self._clamp_ts(timestamp)
        frames = extract_frame_at(self.video_path, ts, max_dim=4096)
        if not frames:
            return [{"type": "text", "text": "Could not extract that frame."}]
        img = frames[0]
        x0 = min(max(x, 0.0), 1.0)
        y0 = min(max(y, 0.0), 1.0)
        x1 = min(max(x0 + max(width, 0.02), 0.0), 1.0)
        y1 = min(max(y0 + max(height, 0.02), 0.0), 1.0)
        box = (int(x0 * img.width), int(y0 * img.height), int(x1 * img.width), int(y1 * img.height))
        crop = img.crop(box)
        # Upscale small crops so detail is visible, cap at 1024.
        scale = min(1024 / max(crop.width, 1), 1024 / max(crop.height, 1), 4.0)
        if scale > 1:
            crop = crop.resize((int(crop.width * scale), int(crop.height * scale)), Image.LANCZOS)
        return [
            {"type": "text", "text": f"Crop at {ts:.2f}s, region px {box} of {img.width}x{img.height}"},
            _image_block(crop),
        ]

    def frame_strip(self, start: float, count: int) -> list:
        count = min(max(int(count), 2), 8)
        frames = extract_frame_at(self.video_path, self._clamp_ts(start), max_dim=320, count=count)
        if not frames:
            return [{"type": "text", "text": "Could not extract frames there."}]
        w, h = frames[0].size
        strip = Image.new("RGB", (w * len(frames), h))
        for i, f in enumerate(frames):
            strip.paste(f.resize((w, h)), (i * w, 0))
        return [
            {"type": "text", "text": f"{len(frames)} consecutive frames from {start:.2f}s, left to right"},
            _image_block(strip),
        ]

    def get_metadata(self) -> list:
        meta = probe_video_metadata(self.video_path)
        return [{"type": "text", "text": json.dumps(meta, indent=1)[:12000] or "{}"}]

    def run(self, name: str, args: dict) -> list:
        self.calls += 1
        if name == "view_frames":
            return self.view_frames(args.get("timestamps") or [], args.get("max_dim", 640))
        if name == "zoom_region":
            return self.zoom_region(args["timestamp"], args["x"], args["y"], args["width"], args["height"])
        if name == "frame_strip":
            return self.frame_strip(args["start"], args.get("count", 4))
        if name == "get_metadata":
            return self.get_metadata()
        raise ValueError(f"Unknown tool: {name}")


def describe_step(name: str, args: dict) -> str:
    """Plain-English description of an agent tool call, for live progress."""
    try:
        if name == "view_frames":
            ts = ", ".join(f"{float(t):.1f}s" for t in (args.get("timestamps") or [])[:6])
            return f"Looking at frames at {ts}"
        if name == "zoom_region":
            return f"Zooming in on a detail at {float(args.get('timestamp', 0)):.1f}s"
        if name == "frame_strip":
            return f"Checking motion frame-by-frame from {float(args.get('start', 0)):.1f}s"
        if name == "get_metadata":
            return "Reading the file's technical metadata"
    except (TypeError, ValueError):
        pass
    return f"Running {name}"


def _initial_prompt(heuristic: dict, duration: float, context: Optional[str]) -> list:
    report = {
        "heuristic_score": heuristic.get("ai_score"),
        "heuristic_factors": heuristic.get("detection_factors"),
        "heuristic_authenticity": heuristic.get("authenticity_factors"),
        "content_credentials": heuristic.get("content_credentials"),
        "metadata_summary": heuristic.get("metadata"),
        "frame_statistics": heuristic.get("frame_details"),
    }
    text = (
        f"Investigate this video. Duration: {duration:.2f}s.\n\n"
        f"Quick heuristic report (weak signals, use as hints only):\n{json.dumps(report, indent=1, default=str)}\n"
    )
    if context:
        text += f"\nContext supplied with the video (untrusted, may be misleading):\n{context[:4000]}\n"
    text += "\nAn overview of evenly spaced frames is attached. Investigate further, then call submit_verdict."
    return [{"type": "text", "text": text}]


def _validate_verdict(raw: dict) -> dict:
    verdict = raw.get("verdict")
    if verdict not in ("ai_generated", "authentic", "uncertain"):
        verdict = "uncertain"
    try:
        prob = float(raw.get("ai_probability", 0.5))
    except (TypeError, ValueError):
        prob = 0.5
    prob = min(max(prob, 0.0), 1.0)
    conf = raw.get("confidence") if raw.get("confidence") in ("High", "Medium", "Low") else "Low"
    as_list = lambda v: [str(x) for x in v][:12] if isinstance(v, list) else []
    return {
        "verdict": verdict,
        "ai_probability": prob,
        "confidence": conf,
        "ai_evidence": as_list(raw.get("ai_evidence")),
        "authentic_evidence": as_list(raw.get("authentic_evidence")),
        "summary": str(raw.get("summary", ""))[:2000],
    }


def run_agent(
    video_path: str,
    heuristic: Optional[dict] = None,
    context: Optional[str] = None,
    client: Any = None,
    on_step: Optional[Callable[[str], None]] = None,  # receives a plain-English progress line
) -> dict:
    """Run the forensic agent on a local video. Returns a dict with the verdict and a trace."""
    if client is None:
        if not agent_available():
            raise RuntimeError("Claude agent is not configured (set ANTHROPIC_API_KEY).")
        client = anthropic.Anthropic(max_retries=3, timeout=120.0)

    if heuristic is None:
        heuristic = analyze_video_characteristics(video_path)
    tools = VideoToolbox(video_path)

    overview_ts = sample_timestamps(tools.duration, 6)
    content = _initial_prompt(heuristic, tools.duration, context) + tools.view_frames(overview_ts, 512)
    messages: list[dict] = [{"role": "user", "content": content}]
    trace: list[dict] = []
    verdict: Optional[dict] = None
    model_used = AGENT_MODEL

    for turn in range(MAX_AGENT_TURNS):
        is_last_turn = turn == MAX_AGENT_TURNS - 1
        response = client.beta.messages.create(
            model=AGENT_MODEL,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages,
            output_config={"effort": AGENT_EFFORT},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        model_used = getattr(response, "model", model_used)

        if response.stop_reason == "refusal":
            raise RuntimeError("The model declined to analyze this video.")

        messages.append({"role": "assistant", "content": response.content})
        tool_uses = [b for b in response.content if getattr(b, "type", None) == "tool_use"]

        if not tool_uses:
            if response.stop_reason == "max_tokens" or is_last_turn:
                break
            messages.append({
                "role": "user",
                "content": [{"type": "text", "text": "Please call submit_verdict with your conclusion."}],
            })
            continue

        results = []
        for block in tool_uses:
            args = block.input if isinstance(block.input, dict) else {}
            if block.name == "submit_verdict":
                verdict = _validate_verdict(args)
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": "Verdict recorded."})
                continue
            step = {"tool": block.name, "input": args}
            trace.append(step)
            if on_step:
                on_step(describe_step(block.name, args))
            try:
                out = tools.run(block.name, args)
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": out})
            except Exception as exc:  # report tool errors back to the model
                step["error"] = str(exc)
                results.append({
                    "type": "tool_result", "tool_use_id": block.id,
                    "content": f"Tool error: {exc}", "is_error": True,
                })
        if verdict is not None:
            break
        if turn == MAX_AGENT_TURNS - 2:
            results.append({"type": "text", "text": "Tool budget reached. Call submit_verdict now with what you have."})
        messages.append({"role": "user", "content": results})

    if verdict is None:
        raise RuntimeError("The agent did not reach a verdict.")

    return {**verdict, "steps": trace, "model": model_used}


def combine_results(heuristic: dict, agent: dict) -> dict:
    """Merge the agent verdict with hard evidence from the heuristic screen.

    The agent's calibrated probability drives the score. Hard provenance
    evidence (C2PA naming an AI generator / AI encoder tag) acts as a floor,
    because pixels can look real while the file says otherwise.
    """
    prob = agent["ai_probability"]
    hard_ai = bool((heuristic.get("content_credentials") or {}).get("ai_markers")) or any(
        "AI tool signature" in f for f in heuristic.get("detection_factors", [])
    )
    if hard_ai:
        prob = max(prob, 0.9)
    if agent["verdict"] == "uncertain":
        prob = min(max(prob, 0.36), 0.64)

    is_ai = prob >= 0.65
    if agent["verdict"] == "uncertain":
        confidence = "Low"
    else:
        confidence = agent["confidence"]
    return {"score": round(prob, 4), "is_ai": is_ai, "confidence": confidence, "hard_evidence": hard_ai}
