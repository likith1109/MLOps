# Person 1 integration and faculty evidence

## Implementation evidence

| Project requirement | Evidence |
|---|---|
| Dataset reproducibility and preserved baseline | [B0 verification](B0_BASELINE_VERIFICATION.md) |
| Semantic feature engineering, grouped model selection, ablations and Good-class trade-offs | [Candidate comparison](CANDIDATE_COMPARISON.md) |
| Frozen recipes, final evaluation, governance decision, model cards and bundle integrity | [Reused benchmark and bundle identities](FINAL_REUSED_BENCHMARK.md) |
| Privacy-reviewed historical experiment tracking and Registry status | [W&B publication review](WANDB_PUBLICATION_REVIEW.md) |
| Prediction contract and immutable snapshots | [Person 2 early handoff](PERSON2_TECHNICAL_HANDOFF.md) |
| Authentication, deployment, activation, rollback, persistence and audit | [Person 3 lifecycle handoff](PERSON3_MODEL_LIFECYCLE_HANDOFF.md) |

## PPT and poster evidence

- Show grouped CV, validation and reused historical test macro-F1 alongside each other. On validation, C1 and C2 scored 0.4231 and 0.4594 versus B0's 0.3778. On reused test they scored 0.3476 and 0.3474 versus 0.3925. This comparison supports retaining B0.
- Show the three confusion matrices and annotate the Good true-positive and false-positive trade-off. Both semantic candidates were retained as experimental versions. The system is educational and has no automated hiring validation.
- Diagram the path from verified read-only bundle to pinned runtime, shared prediction executor, telemetry and authenticated management. Show durable SQLite commit before publication and notification. Registry verification and retry run independently of serving.
- Use the observed loopback demo outcomes for activation, restart, 409 rejection, rollback and audit. Identify final dashboard and container screens as team-level evidence until that stack has been run. Do not reuse a mock or historical screen as a live demonstration result.

## Integration boundaries

- The owned backend code includes package verification, local model governance, admin APIs, Registry retry state and an adapter for the actual Person 2 branch contracts. The adapter uses one event for Prometheus and SQLite and preserves the captured snapshot for scheduled execution. Explicit fixture hooks remain available and are not combined with composed callbacks.
- The Person 2 review was against remote `phase-3-monitoring` at `434e514`. Their POSIX worker cannot import `fcntl` on the Windows review host, which has no installed WSL distribution or local Docker. Live integrated logging, simulator runs during a model switch and Grafana need the Linux integration environment. `/metrics` and monitoring routes are mounted when their actual components and reviewed configuration are available.
- The combined Windows dependency check passed without changing the frozen B0 package pins. A component integration check used the real B0 and C1 bundles and Person 2's actual SQLite and Prometheus implementations with an injected scheduler. It recorded exactly three events and three observations: B0 user, C1 user, and B0 simulation using the previously captured snapshot. Full router/scheduler integration remains a separate Linux check.
- Final regression reruns passed 50 tests in the isolated B0 and governance fixture suite and six in the Phase 3 lifecycle, candidate-feature and frontend suite. The fetched feature subset passed 13 tests. The Evidently subset initially had one cold-import failure and nine passes on Windows under the network guard. A separately labeled diagnostic with Evidently pre-imported passed all 10 checks with the guard active during evaluation. No teammate tests were changed. Linux must still verify cold initialization and actual monitoring jobs.
- Person 3 still needs to assemble and run the Linux image and supply private storage, read-only model mounts, reference bindings and service credentials. There is no approved experimental production alias. Neither standalone tests nor the isolated lifecycle demo establish full system integration.
- [PR #2](https://github.com/likith1109/MLOps/pull/2) and [Person 2 PR #3](https://github.com/likith1109/MLOps/pull/3) are open and target `phase-3-integration`. The approved fast-forward updated PR #2 with the remaining governance commits. A merge preview of the two heads found no conflicts. GitHub's `test-and-build` passed on reviewed governance head `6238e43` and monitoring head `434e514`. Recommended order is PR #2 first, then refresh PR #3 against the updated integration branch and rerun checks. The team Linux integration checks remain separate.
