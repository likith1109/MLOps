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

The user approved the private summary and experimental bundle publication subject to privacy review. The Registry sync worker remains `not_configured` in the current catalogs because no serving alias target was approved.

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

## Flagged pilot and cleanup

The first private summary with an attached artifact was [`p3s25cf72b09fc483fd1f3c`](https://forge.coreweave.com/wandb/aroramahek21-r-v-c-e/interview-assistant-phase2/runs/p3s25cf72b09fc483fd1f3c). The flagged field was `contents["summary.json"].local_path` in `artifact/4726713451/wandb_manifest.json`. The SDK's default mutable upload copied the summary to a Windows staging directory, then exposed the absolute staging path and workstation username in this run-side manifest. The targeted scans found no credential or raw answer in that file. The summary and config were clean in those scans. This is exposure of internal workstation information within the private project.

The clean replacement is [`p3r25cf72b09fc483fd1f3c`](https://forge.coreweave.com/wandb/aroramahek21-r-v-c-e/interview-assistant-phase2/runs/p3r25cf72b09fc483fd1f3c). The flagged private run and its artifact `aroramahek21-r-v-c-e/interview-assistant-phase2/phase3-summary-c2-mpnet:v0` were removed on December 1 after explicit approval. A fresh remote client confirmed that both exact objects no longer resolved. All 14 clean summaries, including the replacement, remained accessible. All three immutable Registry references retained their digests and alias sets. The original offline run stream retained its SHA-256.

## Verified transport

The review host had neither a usable Linux/WSL installation nor Docker. On Windows, the harmless ZIP probe used the documented `Artifact.add_file` immutable policy with a generic relative source path, plus disabled run code, console and system metadata capture. An absolute SDK run directory was needed to initialize the SDK, and the successful probe showed that this directory stayed out of the reviewed remote files. The remote run-side artifact manifest contained a generic relative path. The downloaded ZIP matched the original SHA-256. The same transport was used for the frozen candidate ZIPs. It uses the supported SDK and requires no browser upload. [W&B Artifact SDK documentation](https://docs.coreweave.com/products/wandb/ref/python/experiments/artifact)

Harmless probe artifact `aroramahek21-r-v-c-e/interview-assistant-phase2/phase3-private-transport-probe:v0` verified at archive SHA-256 `532e572812f83bc7572903e566e13b590820ff5e02a9424ee5add479d191bcd8`. [Private probe run](https://forge.coreweave.com/wandb/aroramahek21-r-v-c-e/interview-assistant-phase2/runs/p3-transport-probe-v2-20261201)

## Verified Registry release identities

| Application version | Immutable Registry identity | Verified release alias | Production approval |
|---|---|---|---|
| B0 1.0.0 | [`aroramahek21-r-v-c-e-org/wandb-registry-model/interview-answer-quality:v0`](https://forge.coreweave.com/wandb/orgs/aroramahek21-r-v-c-e-org/registry/model?selectionPath=aroramahek21-r-v-c-e-org%2Fwandb-registry-model%2Finterview-answer-quality&view=membership&version=v0) | `bundle-v1.0.0` | Approved |
| P3-C1 2.0.0 | [`aroramahek21-r-v-c-e-org/wandb-registry-model/interview-answer-quality:v1`](https://forge.coreweave.com/wandb/orgs/aroramahek21-r-v-c-e-org/registry/model?selectionPath=aroramahek21-r-v-c-e-org%2Fwandb-registry-model%2Finterview-answer-quality&view=membership&version=v1) | `bundle-v2.0.0` | Experimental |
| P3-C2 3.0.0 | [`aroramahek21-r-v-c-e-org/wandb-registry-model/interview-answer-quality:v2`](https://forge.coreweave.com/wandb/orgs/aroramahek21-r-v-c-e-org/registry/model?selectionPath=aroramahek21-r-v-c-e-org%2Fwandb-registry-model%2Finterview-answer-quality&view=membership&version=v2) | `bundle-v3.0.0` | Experimental |

B0 retained digest `6ff461f0f861ab0083dfbf1ef036503e` and its legacy release aliases. W&B moved its automatic `latest` alias to the newest candidate. Deployment continues to pin Registry `v0` for B0. Neither candidate has a `production` alias.

### P3-C1 2.0.0

- Project artifact [`aroramahek21-r-v-c-e/interview-assistant-phase2/interview-answer-quality-p3-c1:v0`](https://forge.coreweave.com/wandb/aroramahek21-r-v-c-e/interview-assistant-phase2/artifacts/model/interview-answer-quality-p3-c1/v0) with artifact digest `aaeb9718ccdfedb972e9b821a011fe26`.
- Archive SHA-256 `27792900a24d56442790e84715f377fffd1fcda459dd80dccf2374a68b376195` (83,612,666 bytes). Bundle manifest SHA-256 `9e55dcb49e495765046882f6d621fd31befa65ca36978e2bcc3ad5b8c3622577`.
- All 20 extracted files matched the frozen fingerprints. Offline single and batch inference agreed on the same probe. A separate download from the immutable Registry version bypassed the SDK cache and matched the archive SHA-256.
- Retrieved and scanned the source and link run records and files, and verified Registry metadata and manifest entries. [Source run](https://forge.coreweave.com/wandb/aroramahek21-r-v-c-e/interview-assistant-phase2/runs/p3reg-p3-c1-9e55dcb49e49) ? [Registry linking run](https://forge.coreweave.com/wandb/aroramahek21-r-v-c-e/interview-assistant-phase2/runs/p3link-p3-c1-9e55dcb49e49)

### P3-C2 3.0.0

- Project artifact [`aroramahek21-r-v-c-e/interview-assistant-phase2/interview-answer-quality-p3-c2:v0`](https://forge.coreweave.com/wandb/aroramahek21-r-v-c-e/interview-assistant-phase2/artifacts/model/interview-answer-quality-p3-c2/v0) with artifact digest `0ae7553512b30ffba5ec08d9311d5f5a`.
- Archive SHA-256 `cd3ec7de37479fde9e3dd534a8043990c362614fa163da0dc49cd0c6dfbef5d8` (83,612,773 bytes). Bundle manifest SHA-256 `e0904923b0d705b4cd02619185b819be2e0d0588eae712b36b009724a6c35d7b`.
- All 20 extracted files matched the frozen fingerprints. Offline single and batch inference agreed on the same probe. A separate download from the immutable Registry version bypassed the SDK cache and matched the archive SHA-256.
- Retrieved and scanned the source and link run records and files, and verified Registry metadata and manifest entries. [Source run](https://forge.coreweave.com/wandb/aroramahek21-r-v-c-e/interview-assistant-phase2/runs/p3reg-p3-c2-e0904923b0d7) ? [Registry linking run](https://forge.coreweave.com/wandb/aroramahek21-r-v-c-e/interview-assistant-phase2/runs/p3link-p3-c2-e0904923b0d7)

Each candidate is a ZIP containing the original bundle files, including its model card, evaluation, dependency requirements and manifest. The inner manifest remains unchanged. The catalog uses the verified immutable Registry reference as separate evidence. When retrieving, use the private project credentials, download the exact Registry version, verify the archive SHA-256, then extract to a fresh directory and verify the manifest SHA-256 and every listed file. Use that extracted directory as the read-only model mount.

The application catalog field `digest` for candidate releases is the frozen bundle manifest SHA-256. The Registry artifact digest is recorded separately in the release receipt above. Production serves a verified local bundle from its reviewed catalog and persisted SQLite state. The W&B automatic `latest` alias is outside the serving path. The demo has no Registry sync targets.

[Private W&B experiment dashboard](https://forge.coreweave.com/wandb/aroramahek21-r-v-c-e/interview-assistant-phase2/runs)
