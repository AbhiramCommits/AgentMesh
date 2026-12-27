"""Verifier agent: checks the draft answer against retrieved evidence."""

from __future__ import annotations

import time

from agentmesh.agents.base import RunContext, StepResult, extract_json

VALID_VERDICTS = {"pass", "revise", "fail"}
MAX_REVISIONS = 2


class VerifierAgent:
    """Returns a pass/revise/fail verdict with reasons."""

    name = "verifier"
    capabilities: tuple[str, ...] = ("verify",)

    async def run(self, ctx: RunContext) -> StepResult:
        start = time.perf_counter()
        draft = ctx.latest_answer()
        evidence = ctx.evidence()
        evidence_text = "\n".join(
            f"- [{e.get('title', 'doc')}] {e.get('content', '')}" for e in evidence[:5]
        )
        request = str(ctx.run_input.get("request", "")).strip()
        tool_text = "\n".join(ctx.latest_tool_results()) or "none"
        revision = ctx.iterations.get(ctx.node_id, 0)
        revise_once = "revise_once" if ctx.node.params.get("revise_once") else ""
        messages = [
            {
                "role": "system",
                "content": (
                    "[VERIFY] You verify a draft answer against documents and tool results. "
                    "Check every number, name and rule in the draft. Return pass when the draft "
                    "answers the request and each claim is supported. A draft that correctly says "
                    "the sources do not contain the answer also passes. Return revise when a claim "
                    "is wrong or unsupported, or part of the request is missed. Return fail only "
                    "when the draft cannot be repaired. "
                    'Reply with JSON only: {"reasons": ["..."], "verdict": "pass|revise|fail"}. '
                    "Write the reasons first and let the verdict follow from them. "
                    f"revision_index:{revision} {revise_once}".strip()
                ),
            },
            {
                "role": "user",
                "content": (
                    f"REQUEST: {request}\n\nDRAFT:\n{draft}\n\nEVIDENCE:\n{evidence_text}"
                    f"\n\nTOOL RESULTS:\n{tool_text}"
                ),
            },
        ]
        response = await ctx.provider.complete(messages, model=ctx.model)
        data = extract_json(response.text) or {}
        verdict = str(data.get("verdict", "")).lower()
        if verdict not in VALID_VERDICTS:
            raise ValueError(f"verifier reply has no valid verdict: {response.text[:200]!r}")
        if verdict == "revise" and revision >= int(
            ctx.node.params.get("max_revisions", MAX_REVISIONS)
        ):
            verdict = "fail"
        reasons = data.get("reasons") or []
        latency_ms = int((time.perf_counter() - start) * 1000)
        return StepResult(
            output={"verdict": verdict, "reasons": reasons, "checked_draft": draft[:500]},
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
            model_used=response.model,
            latency_ms=latency_ms,
            verdict=verdict,
        )
