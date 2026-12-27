"""Analyst agent: bounded tool-calling loop over the shared registry."""

from __future__ import annotations

import json
import time

from agentmesh.agents.base import RunContext, StepResult
from agentmesh.llm.provider import ChatMessage
from agentmesh.tools.base import ToolContext, ToolError

MAX_TURNS = 4


class AnalystAgent:
    """Iteratively calls tools until the model produces a final answer."""

    name = "analyst"
    capabilities: tuple[str, ...] = ("analyze", "revise")

    async def run(self, ctx: RunContext) -> StepResult:
        start = time.perf_counter()
        request = str(ctx.run_input.get("request", "")).strip()
        evidence = ctx.evidence()
        evidence_text = "\n".join(
            f"- [{e.get('title', 'doc')}] {e.get('content', '')}" for e in evidence[:5]
        )
        feedback = ""
        if objections := ctx.objections():
            feedback = (
                f"\n\nA reviewer rejected this draft: {ctx.latest_answer()}\nReasons: "
                + " ".join(objections)
                + "\nWrite a corrected answer."
            )
        messages: list[ChatMessage] = [
            {
                "role": "system",
                "content": (
                    "[ANALYZE] You are an analyst with access to tools. "
                    "Use the evidence for company policy and sql_query for ticket data. "
                    "Then answer the request in one to three sentences, using only facts from the "
                    "evidence and tool results. If they do not contain the answer, say so."
                ),
            },
            {
                "role": "user",
                "content": f"REQUEST: {request}\n\nEVIDENCE:\n{evidence_text}{feedback}",
            },
        ]
        tool_results: list[str] = []

        prompt_tokens = 0
        completion_tokens = 0
        model_used = ctx.model
        used_tools = 0

        for turn in range(1, MAX_TURNS + 1):
            response = await ctx.provider.complete(
                messages,
                model=ctx.model,
                tools=ctx.registry.list_descriptors() if turn < MAX_TURNS else None,
            )
            prompt_tokens += response.prompt_tokens
            completion_tokens += response.completion_tokens
            model_used = response.model

            if response.tool_calls:
                messages.append(
                    {
                        "role": "assistant",
                        "content": response.text or "calling tool",
                        "tool_calls": [
                            {
                                "id": call["id"],
                                "type": "function",
                                "function": {
                                    "name": call["name"],
                                    "arguments": json.dumps(call.get("arguments", {})),
                                },
                            }
                            for call in response.tool_calls
                        ],
                    }
                )
                for call in response.tool_calls:
                    used_tools += 1
                    try:
                        result = await ctx.registry.invoke(
                            call["name"],
                            call.get("arguments", {}),
                            step_id=ctx.step_id,
                            ctx=ToolContext(
                                run_id=ctx.run_id,
                                step_id=ctx.step_id,
                                sandbox_dir=ctx.sandbox_dir,
                            ),
                        )
                    except ToolError as exc:
                        result = {"error": str(exc)}
                    content = json.dumps(result, default=str)[:2000]
                    arguments = json.dumps(call.get("arguments", {}), default=str)
                    tool_results.append(f"{call['name']} {arguments} -> {content}")
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call["id"],
                            "content": f"TOOL_RESULT {call['name']}: {content}",
                        }
                    )
                continue

            latency_ms = int((time.perf_counter() - start) * 1000)
            return StepResult(
                output={
                    "answer": response.text,
                    "turns": turn,
                    "tool_calls": used_tools,
                    "tool_results": tool_results,
                },
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                model_used=model_used,
                latency_ms=latency_ms,
            )

        latency_ms = int((time.perf_counter() - start) * 1000)
        return StepResult(
            output={"answer": "", "turns": MAX_TURNS, "truncated": True, "tool_calls": used_tools},
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model_used=model_used,
            latency_ms=latency_ms,
        )
