# AgentMesh

A workflow engine for several AI agents: plan, search documents, use tools, then check the answer.
Each step is saved in PostgreSQL, so a crashed run continues where it stopped, and failed steps are retried or handed to a person.
Main result: with a real model it answered all 40 test questions correctly, three times in a row, for about $0.27 per 1,000 runs.

Hardware: `deepseek-flash` through its API (`deepseek-v4-pro` as fallback), MiniLM embeddings, PostgreSQL and Redis on a laptop.

## Results with a real model

40 questions about 32 company policies and a 10-row ticket table: 18 need a policy, 10 need SQL, 8 need both, and 4 have no answer in the sources. A run succeeds when it finishes and its answer contains every expected fact. Source: `results/eval_deepseek-flash.json`.

| Test | Runs | Correct | Sent to a person | Finished but wrong | Cost per 1,000 | p50 / p95 |
|---|---|---|---|---|---|---|
| Normal, three passes | 120 | 120 | 0 | 0 | $0.27 | 2.5 s / 3.3 s |
| 10% of model calls fail | 40 | 39 | 1 | 0 | $0.25 | 2.8 s / 5.1 s |
| 30% of model calls fail | 40 | 25 | 15 | 0 | $0.18 | 2.7 s / 4.4 s |
| Crash at one step, then resume | 12 | 12 | 0 | 0 | $0.20 | 2.6 s / 3.3 s |
| First draft made wrong on purpose | 36 | 36 | 0 | 0 | $0.64 | 4.6 s / 5.7 s |

- When model calls fail too often, runs stop and wait for a person. None finished with a wrong answer.
- The first draft was already right in every normal run, so these questions are easy for the model. They show that the pipeline works, not how strong the model is.
- The offline fake model finishes all 40 runs and gets none right. It only tests the engine.

### Does the verifier catch mistakes?

I changed one fact in 36 correct answers and showed the verifier both versions.

| Verifier reply format | Planted errors caught | Correct answers accepted |
|---|---|---|
| Verdict first, then reasons | 30 of 36 | 35 of 36 |
| Reasons first, then verdict (used now) | 35 of 36 | 34 of 36 |

With the verdict first, the model sometimes passed a draft and then explained why it was wrong. Changing the order fixed most of that. The two answers it now rejects are correct, so a few runs will need an extra revision.

## Results for the engine alone

`scripts/benchmark.py` with the fake model, so these numbers leave out model time. Source: `results/RESULTS.md`.

| Test | Result |
|---|---|
| Throughput, 200 runs with 8 at once | 122 runs/s, p95 74 ms |
| Crash at every step, 100 runs | all resumed, one step repeated each |
| 10% / 30% injected failures, 60 runs each | 85% / 63% finished, the rest went to a person |
| Document search, 32 questions | right document first in 97%, in the top 5 in 100% |

MiniLM embeddings gave the same search scores as the simple hash embeddings. The questions share many words with the documents, so this set cannot tell them apart.

## Architecture

```
                     ┌──────────────────────────┐
                     │  workflows/*.yaml        │
                     └────────────┬─────────────┘
                                  ▼
                     ┌──────────────────────────┐
                     │ WorkflowGraph (validated)│
                     └────────────┬─────────────┘
                                  ▼
        ┌────────────────────────────────────────────────────┐
        │ Executor state machine  (checkpoint per node)      │
        │  node → supervisor → agent → persist → checkpoint  │
        └───────┬───────────────────────┬────────────────────┘
                ▼                       ▼
      ┌──────────────────┐    ┌──────────────────────┐
      │ Supervisor       │    │ Recovery policies    │
      │ capability+health│    │ retry / fallback /   │
      └────────┬─────────┘    │ compensate / escalate│
               ▼              └──────────┬───────────┘
      ┌──────────────────┐               │
      │ Agent registry   │               │
      │ planner/retriever│               │
      │ analyst/verifier │               │
      │ summarizer       │               │
      └────────┬─────────┘               │
               ▼                         │
      ┌──────────────────────────┐       │
      │ Tool registry (MCP)      │◄──────┘
      │ sql / http / sandbox     │
      └────────┬─────────────────┘
               ▼
   ┌───────────────────────┐   ┌──────────────────────────┐
   │ PostgreSQL + pgvector │   │ Redis                    │
   │ runs steps tool_calls │   │ agent heartbeats         │
   │ checkpoints retrievals│   │ human-escalation queue    │
   │ escalations docs chks │   └──────────────────────────┘
   └───────────┬───────────┘
               ▼
   ┌───────────────────────┐   ┌──────────────────────────┐
   │ FastAPI  /runs /events│──►│ React + TS run inspector │
   │ SSE, MCP /mcp         │   │ DAG, cost, replay, resume│
   └───────────────────────┘   └──────────────────────────┘
```

More detail is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Validated and not validated

- **Validated:** the four-step workflow on a real model, retries, fallback, hand-over to a person, resume after a crash, and the revise loop.
- **Not validated:** other models, real company data, many workers at once, the six-step workflow on a real model, and the browser inspector beyond its own tests.

## How to run

Needs Python 3.11+, Docker, and Node 20+ for the browser inspector.

```bash
docker compose up -d postgres redis
python -m venv .venv && . .venv/bin/activate && pip install -e ".[dev]"
python scripts/init_db.py && python scripts/seed_docs.py
python scripts/demo.py             # fake model, no key needed
pytest -q
docker compose up --build          # API on :8000, inspector on :5173
```

For the live evaluation, fill in `.env` as shown in `.env.example`, create the tables in an empty database, and run:

```bash
pip install -e ".[local]"
python scripts/evaluate.py --name deepseek-flash --repeats 3 --faults 0.1 0.3 --crashes 12 --verifier \
  --price-input 0.15 --price-cached 0.003 --price-output 0.6      # about $0.10
```

## Limitations

- The policies and tickets are made up. An AI model wrote the 40 questions and the expected facts, and no person checked them.
- Answers are graded by searching for the expected facts, so extra wrong statements could be missed.
- The failures and crashes were injected. No real API error reached the workflow during these runs.
- One process runs the workflows. Two processes could pick up the same run, because there is no lock yet.
- After a person resolves a failed step, the run continues with the next step and does not repeat the failed one.

## What I learned

- TODO
- TODO
- TODO

## License

MIT, see [LICENSE](LICENSE).
