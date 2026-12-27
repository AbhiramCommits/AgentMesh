"""Behaviour that only matters once a real model answers."""

from __future__ import annotations

import json
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from agentmesh.agents.analyst import MAX_TURNS, AnalystAgent
from agentmesh.agents.base import RunContext
from agentmesh.agents.verifier import VerifierAgent
from agentmesh.engine.graph import load_graph
from agentmesh.engine.runtime import Runtime
from agentmesh.llm import FakeModelProvider, ModelResponse, OpenAIProvider
from agentmesh.tools.runtime import get_registry


class Scripted:
    """Returns prepared replies and keeps the requests."""

    def __init__(self, *replies: ModelResponse) -> None:
        self.replies, self.requests = list(replies), []

    async def complete(self, messages: Any, **kwargs: Any) -> ModelResponse:
        self.requests.append({"messages": [dict(m) for m in messages], **kwargs})
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


def context(provider: Any, node: str, **changes: Any) -> RunContext:
    return RunContext(
        run_id=uuid.uuid4(), node=load_graph("demo").get(node), step_id=None,  # type: ignore[arg-type]
        run_input={"request": "How many tickets are open?"}, provider=provider,
        registry=get_registry(), model="m", **changes,
    )


async def test_verifier_does_not_pass_an_unreadable_reply() -> None:
    with pytest.raises(ValueError, match="no valid verdict"):
        await VerifierAgent().run(context(Scripted(ModelResponse(text="Looks good!")), "verify"))


@pytest.mark.parametrize(("revision", "expected"), [(0, "revise"), (1, "revise"), (2, "fail")])
async def test_verifier_stops_after_two_revisions(revision: int, expected: str) -> None:
    reply = ModelResponse(text='{"reasons": ["wrong number"], "verdict": "revise"}')
    result = await VerifierAgent().run(
        context(Scripted(reply), "verify", iterations={"verify": revision})
    )
    assert result.verdict == expected


async def test_verifier_sees_the_tool_results() -> None:
    provider = Scripted(ModelResponse(text='{"reasons": [], "verdict": "pass"}'))
    outputs = {"analyze": {"answer": "Five.", "tool_results": ["sql_query -> 5 rows"]}}
    await VerifierAgent().run(context(provider, "verify", outputs=outputs))
    assert "sql_query -> 5 rows" in provider.requests[0]["messages"][1]["content"]


async def test_analyst_answers_a_tool_call_by_id_and_stops_offering_tools() -> None:
    call = {"id": "call_9", "name": "sql_query", "arguments": {"query": "DROP TABLE x"}}
    provider = Scripted(ModelResponse(tool_calls=[call]))
    await AnalystAgent().run(context(provider, "analyze"))
    assistant, tool = provider.requests[1]["messages"][-2:]
    assert assistant["tool_calls"][0]["id"] == tool["tool_call_id"] == "call_9"
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == call["arguments"]
    assert "error" in tool["content"]
    assert len(provider.requests) == MAX_TURNS and provider.requests[-1]["tools"] is None


async def test_analyst_gets_the_reviewer_reasons() -> None:
    provider = Scripted(ModelResponse(text="Fixed."))
    outputs = {
        "analyze": {"answer": "Six."},
        "verify": {"verdict": "revise", "reasons": ["The count is five."]},
    }
    await AnalystAgent().run(context(provider, "analyze", outputs=outputs))
    prompt = provider.requests[0]["messages"][1]["content"]
    assert "Six." in prompt and "The count is five." in prompt


def test_workflow_model_names_are_resolved() -> None:
    runtime = Runtime.build(provider=FakeModelProvider())
    runtime.default_model, runtime.fallback_model = "small", "large"
    assert runtime.model_names(["default", "fallback", "other"]) == ["small", "large", "other"]
    assert runtime.model_names([]) == ["small"]


async def test_openai_provider_sends_extra_options_and_counts_cached_tokens() -> None:
    sent: dict[str, Any] = {}

    async def create(**kwargs: Any) -> Any:
        sent.update(kwargs)
        usage = SimpleNamespace(
            prompt_tokens=10, completion_tokens=2,
            prompt_tokens_details=SimpleNamespace(cached_tokens=8),
        )
        message = SimpleNamespace(content="hi", tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)

    provider = OpenAIProvider("key", "http://localhost", "m", {"thinking": {"type": "disabled"}})
    provider._client = SimpleNamespace(  # type: ignore[assignment]
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    reply = await provider.complete([{"role": "user", "content": "hi"}])
    assert reply.cached_tokens == 8
    assert sent["extra_body"] == {"thinking": {"type": "disabled"}}
