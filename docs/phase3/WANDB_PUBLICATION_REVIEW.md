# W&B publication preparation

The 12 CV recipes and two validation refits have genuine offline run receipts. Private aggregate-only publications now cover all 14 original experiment identities. The original training runs remain offline.

## Privacy audit

The local scan read 99 files under the 14 run directories, including the 14 native run streams, the 14 allowlisted metrics files, SDK logs, receipts, and the other generated files. No heuristic credential marker or exact match to a training or validation text field at least 35 characters long was found. The workstation path scan flagged 29 files, and the workstation username scan flagged 29 files. None of the 14 allowlisted aggregate metrics JSON files was flagged by those scans. The text scan is limited to exact byte matches and the credential scan is heuristic. Binary native streams and SDK-generated logs are not cleared for direct synchronization.

Keep the original evidence local. For public or organization-facing use, review a staging export of allowlisted scalar and aggregate JSON fields only. Exclude usernames, workstation paths, native streams, W&B debug logs, caches, dataset rows, embedding caches, secrets, and raw prediction calls. Compare the staging export to the frozen source digests before uploading. Explicitly label any new W&B entries as **publication of offline experiment evidence** and link the original run IDs and report hashes in reviewed metadata. Avoid implying those new entries are the original training executions.

## Publication proposal

1. Confirm destination project and restricted visibility, account permissions, and the exact allowlist after final review. Publish only the reviewed aggregate evidence for the 14 runs. Preserve the source-to-published-run mapping and any new URLs in a receipt.
2. Treat the candidate bundles as private model artifacts. Review estimator contents and model metadata separately, since the fitted TF-IDF features contain a learned vocabulary. Confirm the redistribution terms of the pinned Apache 2.0 encoder assets and include their licensing notices. If approval is limited to metrics, keep the bundles local.
3. Proposed artifact names are `interview-answer-quality-p3-c1` and `interview-answer-quality-p3-c2`. The release identities are application versions `2.0.0` and `3.0.0`, configuration IDs `P3-C1` and `P3-C2`, and the manifest hashes in the [final benchmark report](FINAL_REUSED_BENCHMARK.md). The exact immutable W&B artifact version and Registry version must be captured from the actual publication receipt. Both are currently unknown and the catalog references are null.
4. For restricted Registry linking, retain the experimental production status and use only reviewed versioned release aliases. B0 remains the approved production baseline. Pin future retrieval to exact artifact and Registry versions, artifact digest, and manifest SHA-256. Download to a clean location and verify the bundle before considering any serving use.

The user approved the private summary and experimental bundle publication subject to privacy review. The artifact transport blocker documented below prevents candidate upload. The local catalog reports `not_configured` for Registry synchronization since it has no approved alias target.

## Verified publication receipts

The W&B project and Registry both reported private access. The 14 summaries below are new historical experiment-summary runs. For each, the remote configuration matched its reviewed aggregate metrics and original offline run ID, and the retrieved config, summary and requirements files passed targeted privacy scans. No original native run streams were synchronized.

| Evidence | Offline run ID | Verified private summary |
|---|---|---|
| c2-mpnet | `e5ufef55` | [`p3r25cf72b09fc483fd1f3c`](https://forge.coreweave.com/wandb/aroramahek21-r-v-c-e/interview-assistant-phase2/runs/p3r25cf72b09fc483fd1f3c) |
| c2-no-lexical | `mrict045` | [`p3sc1dabc8ca4e61bf7aa94`](https://forge.coreweave.com/wandb/aroramahek21-r-v-c-e/interview-assistant-phase2/runs/p3sc1dabc8ca4e61bf7aa94) |
| c2-paired | `vd5nrhuw` | [`p3sa7f1b8db3cb20dfd165a`](https://forge.coreweave.com/wandb/aroramahek21-r-v-c-e/interview-assistant-phase2/runs/p3sa7f1b8db3cb20dfd165a) |
| c2-question | `3tn03vea` | [`p3s80c60ad1eb3fb31449a6`](https://forge.coreweave.com/wandb/aroramahek21-r-v-c-e/interview-assistant-phase2/runs/p3s80c60ad1eb3fb31449a6) |
| c2-scalar | `cgrlzh59` | [`p3s37980adc46a28d88b561`](https://forge.coreweave.com/wandb/aroramahek21-r-v-c-e/interview-assistant-phase2/runs/p3s37980adc46a28d88b561) |
| c2-weighted | `zxl0uzp4` | [`p3sed1a4c4a264a1d69fd59`](https://forge.coreweave.com/wandb/aroramahek21-r-v-c-e/interview-assistant-phase2/runs/p3sed1a4c4a264a1d69fd59) |
| forest-lexical | `m0y8jxor` | [`p3s2b4c8bc1b944ebfc7ad6`](https://forge.coreweave.com/wandb/aroramahek21-r-v-c-e/interview-assistant-phase2/runs/p3s2b4c8bc1b944ebfc7ad6) |
| forest-minilm | `ki54n51u` | [`p3scad07ec6bc15db1b44e7`](https://forge.coreweave.com/wandb/aroramahek21-r-v-c-e/interview-assistant-phase2/runs/p3scad07ec6bc15db1b44e7) |
| logistic-lexical | `zh6ou7fa` | [`p3s3f2f5b206b74e41b14ff`](https://forge.coreweave.com/wandb/aroramahek21-r-v-c-e/interview-assistant-phase2/runs/p3s3f2f5b206b74e41b14ff) |
| logistic-minilm | `mmtuezd7` | [`p3sa342dffdf65fe7e28a0f`](https://forge.coreweave.com/wandb/aroramahek21-r-v-c-e/interview-assistant-phase2/runs/p3sa342dffdf65fe7e28a0f) |
| validation-2.0.0 | `kza2o1no` | [`p3s3c0942d9ed9546acca3d`](https://forge.coreweave.com/wandb/aroramahek21-r-v-c-e/interview-assistant-phase2/runs/p3s3c0942d9ed9546acca3d) |
| validation-3.0.0 | `26nbow8x` | [`p3s5c7813d89a00adb55230`](https://forge.coreweave.com/wandb/aroramahek21-r-v-c-e/interview-assistant-phase2/runs/p3s5c7813d89a00adb55230) |
| xgboost-lexical | `bfbzusrc` | [`p3s6d8e7bb11b2d32744345`](https://forge.coreweave.com/wandb/aroramahek21-r-v-c-e/interview-assistant-phase2/runs/p3s6d8e7bb11b2d32744345) |
| xgboost-minilm | `1d3818s6` | [`p3s4de0324830b2e2c3998a`](https://forge.coreweave.com/wandb/aroramahek21-r-v-c-e/interview-assistant-phase2/runs/p3s4de0324830b2e2c3998a) |

## Artifact transport blocker

The first private summary with an attached artifact was [`p3s25cf72b09fc483fd1f3c`](https://forge.coreweave.com/wandb/aroramahek21-r-v-c-e/interview-assistant-phase2/runs/p3s25cf72b09fc483fd1f3c). Its uploaded summary and configuration were clean in the targeted scans, but its SDK-generated remote artifact manifest contained a workstation marker in the summary file entry. I stopped all artifact uploads when that file was discovered. The MPNet link in the table is the clean aggregate-only replacement. The flagged private run and its artifact `aroramahek21-r-v-c-e/interview-assistant-phase2/phase3-summary-c2-mpnet:v0` still exist. Cleanup requires separate authorization.

Both candidate bundles passed local file-list, hash and targeted privacy scans. C1 and C2 remain experimental and local. Neither has a W&B artifact or Registry version or alias. The reviewed local bundle identities remain in the final benchmark report. Before resuming bundle publication, validate a transport that omits private staging paths from remote manifests.

B0 remains approved at `aroramahek21-r-v-c-e-org/wandb-registry-model/interview-answer-quality:v0` with digest `6ff461f0f861ab0083dfbf1ef036503e`. The unchanged aliases retrieved were `bundle-v1.0.0`, `candidate-b0`, `latest`. No production alias was assigned to either candidate.
