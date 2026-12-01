from types import SimpleNamespace

import pytest

import agent_detector
from agent_detector import combine_results, run_agent


def _tool_use(id_, name, inp):
    return SimpleNamespace(type="tool_use", id=id_, name=name, input=inp)


def _resp(blocks, stop="tool_use"):
    return SimpleNamespace(content=blocks, stop_reason=stop, model="claude-opus-5-5")


class FakeClient:
    """Scripted stand-in for anthropic.Anthropic that records requests."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        return self.responses.pop(0)


VERDICT = {
    "verdict": "ai_generated", "ai_probability": 0.92, "confidence": "High",
    "ai_evidence": ["Fingers merge at 1.2s"], "authentic_evidence": [],
    "summary": "Hands deform between frames.",
}


def test_agent_investigates_then_submits(videos):
    client = FakeClient([
        _resp([_tool_use("t1", "view_frames", {"timestamps": [0.2, 0.8]}),
               _tool_use("t2", "zoom_region", {"timestamp": 0.5, "x": 0.25, "y": 0.25, "width": 0.5, "height": 0.5})]),
        _resp([_tool_use("t3", "frame_strip", {"start": 0.1, "count": 4}),
               _tool_use("t4", "get_metadata", {})]),
        _resp([_tool_use("t5", "submit_verdict", VERDICT)]),
    ])
    out = run_agent(videos["short"], client=client)
    assert out["verdict"] == "ai_generated"
    assert out["ai_probability"] == pytest.approx(0.92)
    assert [s["tool"] for s in out["steps"]] == ["view_frames", "zoom_region", "frame_strip", "get_metadata"]

    first = client.requests[0]
    assert first["model"] == agent_detector.AGENT_MODEL
    assert any(b["type"] == "image" for b in first["messages"][0]["content"]), "overview frames attached"
    # Tool results of one turn go back together, with images, matched by id.
    results = client.requests[1]["messages"][-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["t1", "t2"]
    assert any(c["type"] == "image" for c in results[0]["content"])
    assert any(c["type"] == "image" for c in results[1]["content"])


def test_agent_reports_tool_errors_and_continues(videos):
    client = FakeClient([
        _resp([_tool_use("t1", "no_such_tool", {})]),
        _resp([_tool_use("t2", "submit_verdict", {**VERDICT, "verdict": "authentic", "ai_probability": 0.1})]),
    ])
    out = run_agent(videos["short"], client=client)
    assert out["verdict"] == "authentic"
    err = client.requests[1]["messages"][-1]["content"][0]
    assert err["is_error"] is True
    assert out["steps"][0]["error"]


def test_agent_nudges_when_model_answers_in_text(videos):
    client = FakeClient([
        _resp([SimpleNamespace(type="text", text="Looks real.")], stop="end_turn"),
        _resp([_tool_use("t1", "submit_verdict", VERDICT)]),
    ])
    assert run_agent(videos["short"], client=client)["verdict"] == "ai_generated"
    assert "submit_verdict" in client.requests[1]["messages"][-1]["content"][0]["text"]


def test_agent_without_verdict_raises(videos, monkeypatch):
    monkeypatch.setattr(agent_detector, "MAX_AGENT_TURNS", 2)
    client = FakeClient([_resp([_tool_use("t1", "view_frames", {"timestamps": [0.5]})])] * 2)
    with pytest.raises(RuntimeError):
        run_agent(videos["short"], client=client)


def test_agent_refusal_raises(videos):
    client = FakeClient([_resp([], stop="refusal")])
    with pytest.raises(RuntimeError):
        run_agent(videos["short"], client=client)


def test_invalid_verdict_fields_are_sanitised(videos):
    client = FakeClient([_resp([_tool_use("t1", "submit_verdict", {
        "verdict": "banana", "ai_probability": 7, "confidence": "??", "ai_evidence": "x",
        "authentic_evidence": [], "summary": "s"})])])
    out = run_agent(videos["short"], client=client)
    assert out["verdict"] == "uncertain" and out["ai_probability"] == 1.0 and out["confidence"] == "Low"


def test_combine_hard_evidence_sets_floor():
    heuristic = {"content_credentials": {"ai_markers": ["openai"]}, "detection_factors": []}
    agent = {"verdict": "authentic", "ai_probability": 0.1, "confidence": "Medium"}
    out = combine_results(heuristic, agent)
    assert out["is_ai"] is True and out["score"] >= 0.9


def test_combine_uncertain_is_never_a_confident_call():
    out = combine_results({"detection_factors": []},
                          {"verdict": "uncertain", "ai_probability": 0.95, "confidence": "High"})
    assert out["is_ai"] is False and out["confidence"] == "Low"
