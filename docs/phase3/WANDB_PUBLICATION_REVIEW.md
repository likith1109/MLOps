# W&B publication preparation

The 12 CV recipes and two validation refits have genuine offline run receipts. Nothing in this stage has been uploaded, linked to the Registry, or aliased. B0 retains its existing immutable Registry reference.

## Privacy audit

The local scan read 99 files under the 14 run directories, including the 14 native run streams, the 14 allowlisted metrics files, SDK logs, receipts, and the other generated files. No heuristic credential marker or exact match to a training or validation text field at least 35 characters long was found. The workstation path scan flagged 29 files, and the workstation username scan flagged 29 files. None of the 14 allowlisted aggregate metrics JSON files was flagged by those scans. The text scan is limited to exact byte matches and the credential scan is heuristic. Binary native streams and SDK-generated logs are not cleared for direct synchronization.

Keep the original evidence local. For public or organization-facing use, review a staging export of allowlisted scalar and aggregate JSON fields only. Exclude usernames, workstation paths, native streams, W&B debug logs, caches, dataset rows, embedding caches, secrets, and raw prediction calls. Compare the staging export to the frozen source digests before uploading. Explicitly label any new W&B entries as **publication of offline experiment evidence** and link the original run IDs and report hashes in reviewed metadata. Avoid implying those new entries are the original training executions.

## Publication proposal

1. Confirm destination project and restricted visibility, account permissions, and the exact allowlist after final review. Publish only the reviewed aggregate evidence for the 14 runs. Preserve the source-to-published-run mapping and any new URLs in a receipt.
2. Treat the candidate bundles as private model artifacts. Review estimator contents and model metadata separately, since the fitted TF-IDF features contain a learned vocabulary. Confirm the redistribution terms of the pinned Apache 2.0 encoder assets and include their licensing notices. If approval is limited to metrics, keep the bundles local.
3. Proposed artifact names are `interview-answer-quality-p3-c1` and `interview-answer-quality-p3-c2`. The release identities are application versions `2.0.0` and `3.0.0`, configuration IDs `P3-C1` and `P3-C2`, and the manifest hashes in the [final benchmark report](FINAL_REUSED_BENCHMARK.md). The exact immutable W&B artifact version and Registry version must be captured from the actual publication receipt. Both are currently unknown and the catalog references are null.
4. If approved for restricted Registry linking, retain the experimental production status and use versioned release aliases only after alias approval. The production alias stays on B0. Pin future retrieval to exact artifact and Registry versions, artifact digest, and manifest SHA-256. Download to a clean location and verify the bundle before considering any serving use.

This plan requires explicit approval for the destinations, allowlist, artifact uploads, Registry links, and any aliases. The local lifecycle implementation reports `not_configured` for Registry synchronization because these releases have no approved sync target.
