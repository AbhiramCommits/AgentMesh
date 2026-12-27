"""Run the demo workflow on questions with known answers and save what happened.

    python scripts/evaluate.py --name fake            # AGENTMESH_PROVIDER decides the model
    python scripts/evaluate.py --name live --repeats 2 --faults 0.1 0.3 --crashes 12 --verifier

Costs come from the token counts in the API replies and the --price-* arguments.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import sys
import time
import uuid
from contextvars import ContextVar
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sqlalchemy import select  # noqa: E402

from agentmesh.agents.analyst import AnalystAgent  # noqa: E402
from agentmesh.agents.base import RunContext, StepResult  # noqa: E402
from agentmesh.agents.verifier import VerifierAgent  # noqa: E402
from agentmesh.config import get_settings  # noqa: E402
from agentmesh.db import session_scope  # noqa: E402
from agentmesh.engine.executor import CrashInjected, execute_run, resume_run  # noqa: E402
from agentmesh.engine.graph import load_graph  # noqa: E402
from agentmesh.engine.policies import RunPaused  # noqa: E402
from agentmesh.engine.registry import HealthTracker, build_default_agent_registry  # noqa: E402
from agentmesh.engine.runtime import Runtime  # noqa: E402
from agentmesh.llm import get_embedder, get_provider  # noqa: E402
from agentmesh.models import Run, RunStatus, Step, ToolCall  # noqa: E402
from agentmesh.retrieval.ingest import DOCS_DIR, ingest_directory  # noqa: E402
from agentmesh.retrieval.labels import evaluate as evaluate_retrieval  # noqa: E402
from agentmesh.tools.runtime import get_registry  # noqa: E402

QUESTIONS = json.loads((ROOT / "data" / "eval_questions.json").read_text())
USAGE: ContextVar[dict[str, int]] = ContextVar("usage")


class InjectedError(RuntimeError):
    """A model call that the evaluation made fail on purpose."""


class MeteredProvider:
    """Counts tokens per run and makes a share of the calls fail."""

    def __init__(self, base: Any, fault_rate: float = 0.0, seed: int = 7) -> None:
        self.base, self.fault_rate, self.rng = base, fault_rate, random.Random(seed)

    async def complete(self, messages: Any, **kwargs: Any) -> Any:
        usage = USAGE.get()
        if self.rng.random() < self.fault_rate:
            usage["injected"] += 1
            raise InjectedError("injected model error")
        response = await self.base.complete(messages, **kwargs)
        usage["calls"] += 1
        usage["prompt"] += response.prompt_tokens
        usage["cached"] += response.cached_tokens
        usage["completion"] += response.completion_tokens
        return response


def plant_error(question: dict[str, Any], answer: str) -> str:
    pattern, wrong = question["planted_error"]
    return re.sub(rf"(?<![\w.,-]){pattern}(?![\w-])", wrong, answer, flags=re.IGNORECASE)


class WrongFirstDraft(AnalystAgent):
    """The normal analyst, except that its first draft gets one fact changed."""

    async def run(self, ctx: RunContext) -> StepResult:
        result = await super().run(ctx)
        if not ctx.iterations.get(ctx.node_id):
            request = ctx.run_input["request"]
            question = next(q for q in QUESTIONS if q["request"] == request)
            result.output["answer"] = plant_error(question, result.output["answer"])
        return result


def new_usage() -> dict[str, int]:
    usage = dict.fromkeys(("calls", "injected", "prompt", "cached", "completion"), 0)
    USAGE.set(usage)
    return usage


def right(question: dict[str, Any], answer: str) -> bool:
    text = answer.replace("*", "").replace("\u2019", "'")
    return bool(text) and all(re.search(fact, text, re.IGNORECASE) for fact in question["facts"])


async def run_question(question: dict[str, Any], runtime: Runtime, crash: str | None = None) -> dict[str, Any]:
    async with session_scope() as session:
        run = Run(
            workflow_name="demo",
            status=RunStatus.PENDING.value,
            input={"request": question["request"]},
            attempt_budget=3,
        )
        session.add(run)
        await session.flush()
        run_id = run.id
    usage, start, error = new_usage(), time.perf_counter(), None
    before_crash = 0
    try:
        try:
            await execute_run(run_id, runtime=runtime, crash_at_node=crash)
        except CrashInjected:
            before_crash = usage["prompt"] + usage["completion"]
            await resume_run(run_id, runtime=runtime)
    except RunPaused:
        pass
    except Exception as exc:  # noqa: BLE001 - one broken run must not stop the evaluation
        error = f"{type(exc).__name__}: {exc}"[:300]
    seconds = time.perf_counter() - start
    async with session_scope() as session:
        status = (await session.get(Run, run_id)).status  # type: ignore[union-attr]
        steps = (
            await session.execute(select(Step).where(Step.run_id == run_id).order_by(Step.created_at))
        ).scalars().all()
        calls = (
            await session.execute(
                select(ToolCall).where(ToolCall.step_id.in_([step.id for step in steps]))
            )
        ).scalars().all()
        drafts = [
            str((s.output or {}).get("answer", "")) for s in steps
            if s.node_id == "analyze" and s.status == "completed"
        ]
        verdicts = [
            {"verdict": s.output.get("verdict"), "reasons": s.output.get("reasons", [])}
            for s in steps if s.node_id == "verify" and s.output
        ]
        failed_steps = sum(s.status == "failed" for s in steps)
        nodes_done = [s.node_id for s in steps if s.status == "completed"]
    answer = drafts[-1] if drafts else ""
    return {
        "id": question["id"],
        "kind": question["kind"],
        "status": status,
        "answer": answer,
        "right": right(question, answer),
        "success": status == RunStatus.COMPLETED.value and right(question, answer),
        "first_draft_right": right(question, drafts[0]) if drafts else False,
        "drafts": len(drafts),
        "verdicts": verdicts,
        "failed_steps": failed_steps,
        "nodes_done": nodes_done,
        "tool_calls": len(calls),
        "tool_errors": sum(not call.ok for call in calls),
        "seconds": round(seconds, 3),
        "tokens_before_crash": before_crash,
        "error": error,
        **usage,
    }


async def run_suite(
    jobs: list[tuple[dict[str, Any], str | None]], fault_rate: float, width: int, wrong_first: bool = False
) -> list[dict[str, Any]]:
    agents = build_default_agent_registry()
    if wrong_first:
        agents.register(WrongFirstDraft())
    runtime = Runtime.build(
        provider=MeteredProvider(get_provider(), fault_rate), health=HealthTracker(), agents=agents
    )
    gate = asyncio.Semaphore(width)

    async def one(question: dict[str, Any], crash: str | None) -> dict[str, Any]:
        async with gate:
            return {**await run_question(question, runtime, crash), "crash_at": crash}

    return list(await asyncio.gather(*(one(*job) for job in jobs)))


async def verifier_suite(runs: list[dict[str, Any]], width: int) -> list[dict[str, Any]]:
    """Show the verifier each right answer again, once untouched and once with a planted error."""

    from agentmesh.retrieval.search import search

    provider = MeteredProvider(get_provider())
    by_id = {q["id"]: q for q in QUESTIONS}
    node = load_graph("demo").get("verify")
    model = get_settings().model
    cases = []
    for run in runs:
        question = by_id[run["id"]]
        if not run["success"] or not question["planted_error"]:
            continue
        broken = plant_error(question, run["answer"])
        if broken != run["answer"]:
            cases += [(question, run["answer"], False), (question, broken, True)]
    gate = asyncio.Semaphore(width)

    async def one(question: dict[str, Any], draft: str, planted: bool) -> dict[str, Any]:
        async with gate:
            usage = new_usage()
            evidence = [hit.to_dict() for hit in await search(question["request"], k=5)]
            rows = []
            if question["kind"] != "policy":
                rows = await get_registry().invoke(
                    "sql_query", {"query": "SELECT * FROM support_tickets"}, step_id=None,
                )
            context = RunContext(
                run_id=uuid.uuid4(), node=node, step_id=uuid.uuid4(),
                run_input={"request": question["request"]}, provider=provider,
                registry=get_registry(), model=model,
                outputs={
                    "retrieve": {"evidence": evidence},
                    "analyze": {
                        "answer": draft,
                        "tool_results": [f"sql_query -> {json.dumps(rows, default=str)}"] if rows else [],
                    },
                },
            )
            result = await VerifierAgent().run(context)
            return {
                "id": question["id"], "planted_error": planted, "draft": draft,
                "verdict": result.verdict, "reasons": result.output["reasons"], **usage,
            }

    return list(await asyncio.gather(*(one(*case) for case in cases)))


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


def summarize(rows: list[dict[str, Any]], prices: tuple[float, float, float]) -> dict[str, Any]:
    n = len(rows)
    cost = [
        ((r["prompt"] - r["cached"]) * prices[0] + r["cached"] * prices[1] + r["completion"] * prices[2]) / 1e6
        for r in rows
    ]
    kinds = sorted({r["kind"] for r in rows})
    return {
        "runs": n,
        "success": sum(r["success"] for r in rows),
        "success_by_kind": {
            k: [sum(r["success"] for r in rows if r["kind"] == k), sum(r["kind"] == k for r in rows)]
            for k in kinds
        },
        "first_draft_right": sum(r["first_draft_right"] for r in rows),
        "sent_to_a_person": sum(r["status"] == "awaiting_human" for r in rows),
        "failed": sum(r["status"] == "failed" for r in rows),
        "completed_but_wrong": sum(r["status"] == "completed" and not r["right"] for r in rows),
        "runs_the_verifier_sent_back": sum(
            any(v["verdict"] != "pass" for v in r["verdicts"]) for r in rows
        ),
        "injected_errors": sum(r["injected"] for r in rows),
        "failed_steps": sum(r["failed_steps"] for r in rows),
        "tool_calls": sum(r["tool_calls"] for r in rows),
        "tool_errors": sum(r["tool_errors"] for r in rows),
        "tokens_per_run": round(sum(r["prompt"] + r["completion"] for r in rows) / n),
        "usd_per_1000_runs": round(sum(cost) / n * 1000, 3),
        "usd_total": round(sum(cost), 4),
        "seconds_p50": percentile([r["seconds"] for r in rows], 0.5),
        "seconds_p95": percentile([r["seconds"] for r in rows], 0.95),
    }


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--faults", type=float, nargs="*", default=[])
    parser.add_argument("--crashes", type=int, default=0)
    parser.add_argument("--verifier", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument("--price-input", type=float, default=0.0, help="dollars per million tokens")
    parser.add_argument("--price-cached", type=float, default=0.0)
    parser.add_argument("--price-output", type=float, default=0.0)
    args = parser.parse_args()
    settings = get_settings()
    prices = (args.price_input, args.price_cached, args.price_output)
    questions = QUESTIONS[: args.limit]

    await ingest_directory(DOCS_DIR, reset=True)
    out: dict[str, Any] = {
        "model": "fake" if settings.use_fake_provider else settings.model,
        "embeddings": get_embedder().name,
        "usd_per_million_tokens": dict(zip(("input", "cached_input", "output"), prices, strict=True)),
        "retrieval": {f"k={k}": await evaluate_retrieval(k=k) for k in (1, 5)},
        "suites": {},
        "runs": {},
    }

    async def suite(name: str, jobs: list[tuple[dict[str, Any], str | None]], rate: float = 0.0, wrong_first: bool = False) -> None:
        rows = await run_suite(jobs, rate, args.width, wrong_first)
        out["runs"][name] = rows
        out["suites"][name] = summarize(rows, prices)
        print(name, json.dumps(out["suites"][name]))

    await suite("plain", [(q, None) for _ in range(args.repeats) for q in questions])
    for rate in args.faults:
        await suite(f"model errors {rate:.0%}", [(q, None) for q in questions], rate)
    if args.crashes:
        nodes = load_graph("demo").node_ids()
        step = max(1, len(questions) // args.crashes)
        picked = questions[::step][: args.crashes]
        await suite("crash and resume", [(q, nodes[i % len(nodes)]) for i, q in enumerate(picked)])
    if args.verifier:
        planted = [q for q in questions if q["planted_error"]]
        await suite("wrong first draft", [(q, None) for q in planted], wrong_first=True)
        rows = await verifier_suite(out["runs"]["plain"][: len(questions)], args.width)
        out["runs"]["verifier"] = rows
        out["suites"]["verifier"] = {
            "right_answers": sum(not r["planted_error"] for r in rows),
            "right_answers_passed": sum(not r["planted_error"] and r["verdict"] == "pass" for r in rows),
            "planted_errors": sum(r["planted_error"] for r in rows),
            "planted_errors_caught": sum(r["planted_error"] and r["verdict"] != "pass" for r in rows),
        }
        print("verifier", out["suites"]["verifier"])

    path = ROOT / "results" / f"eval_{args.name}.json"
    path.write_text(json.dumps(out, indent=1, default=str) + "\n")
    print("saved", path.relative_to(ROOT))


if __name__ == "__main__":
    asyncio.run(main())
