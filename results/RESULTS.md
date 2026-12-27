# AgentMesh Benchmark Results

_Generated 2026-12-27T19:45:36.311923+00:00._

## Environment

- Platform: macOS-27.2.1-arm64-arm-64bit
- CPU: arm (8 cores)
- Python: 3.12.12
- Postgres: PostgreSQL 16.2 on aarch64-apple-darwin23.5.0, compiled by Apple clang version 15.0.0 (clang-1500.0.40.1), 64-bit
- Provider: fake (deterministic, offline)
- Config: runs=200, recovery=100, policies=60, quick=False

## 1. Throughput

| Concurrency | Runs | Wall (s) | Runs/sec | p50 (ms) | p95 (ms) | p99 (ms) | DB commits |
|---|---|---|---|---|---|---|---|
| 1 | 200 | 2.853 | 70.11 | 13.65 | 15.62 | 17.39 | 4000 |
| 8 | 200 | 1.642 | 121.82 | 61.42 | 73.54 | 74.71 | 4000 |
| 32 | 200 | 1.719 | 116.34 | 253.48 | 295.02 | 296.48 | 4000 |

## 2. Crash Recovery

| Metric | Value |
|---|---|
| Runs (crash at each node) | 100 |
| Resume success rate | 1.0 |
| Mean nodes re-executed after resume | 1.0 |
| Max nodes re-executed | 1 |
| Mean wasted work saved vs full restart | 37.5% |

## 3. Failure Policies

| Injected rate | Runs | Completion | Escalation | Retries | Fallbacks | Compensations |
|---|---|---|---|---|---|---|
| 0.0 | 60 | 1.0 | 0.0 | 0 | 0 | 0 |
| 0.1 | 60 | 0.85 | 0.15 | 26 | 8 | 18 |
| 0.3 | 60 | 0.6333 | 0.3667 | 54 | 8 | 39 |

## 4. Retrieval

| Metric | Value |
|---|---|
| Labeled queries | 32 |
| Recall@1 | 0.96875 |
| Recall@5 | 1.0 |
| MRR | 0.984375 |
| Mean search latency (ms) | 0.580 |

## 5. Health-Based Routing

| Metric | Value |
|---|---|
| Runs before marking unhealthy | 20 |
| Runs after marking unhealthy | 20 |
| Fraction of plan steps routed away | 1.0 |

## 6. Test Suite

| Metric | Value |
|---|---|
| Tests passed | 59 |
| Tests skipped | 0 |
| Coverage (agentmesh, excl. api) | 90.9% |
