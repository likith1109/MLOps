# Phase 3 pre-training approval

**Status:** Approved for the initial candidate experiments. The [reproduced B0 validation baseline](B0_BASELINE_VERIFICATION.md) anchors the fixed margins. Access to the reused test partition, production approval, and external publication each require a separate checkpoint.

## Workstream checklist

- [x] A. Repository and asset verification.
- [x] B. Baseline regression and lexical weakness analysis. Semantic analysis follows encoder setup.
- [x] C. Approve the protocol, quantitative criteria, budget and dependency plan below.
- [x] D. Early shared inference handoff in PR #2.
- [ ] E–G. Build semantic features, train candidates, freeze selections, evaluate the reused benchmark after approval and package releases.
- [ ] H–I. Implement transactional lifecycle, governance and management APIs with the shared runtime.
- [ ] J–K. Complete regression checks, documentation and teammate handoffs.

## Selection and acceptance

1. Keep the frozen Mohler train, validation, and test partitions and class mapping. Use the existing five shuffled, stratified question-group CV folds and configured seed within training. Check that all compared configurations use identical fold assignments. Fit vocabularies, scalers, weighting and any other learned transforms inside fold training. Keep encoders frozen and exclude all grader scores and labels from predictive inputs.
2. Select one configuration per candidate version on mean grouped-CV macro-F1. Break exact ties by pooled Good F1, then pooled Good recall, then the smaller and simpler recipe. Record fold spread, pooled out-of-fold scores and paired fold differences against the matching historical B0 CV recipe. If historical fold identities cannot be verified, label the historical scores separately. Fit each selected recipe on the full training partition and evaluate each once on validation.
3. Apply every validation gate below to each candidate independently. Recommend the highest validation macro-F1 among eligible candidates, breaking ties by Good F1, Good recall and then smaller footprint. Keep B0 in service if neither qualifies. Treat the small question-group count as a limitation and show per-question error counts in aggregate, without exporting IDs or answer text.
4. Freeze recipes, rankings, and artifact identities before requesting separate approval to score the reused test benchmark. Score the frozen candidates and B0 once there. Use the benchmark for a descriptive comparison and regression review, with no tuning from its results. Bring the full evidence back for the independent production-approval checkpoint.

| Validation measure | Reproduced B0 | Approved eligibility gate |
|---|---:|---|
| Macro-F1 | 0.377762 | At least +0.020 absolute over exact B0 |
| Good recall | 0.181818 (6/33) | At least 9/33 on this fixed validation split |
| Good precision | 0.272727 | At least exact B0 precision |
| Good F1 | 0.218182 | At least 0.280 |
| Each other class F1 | See baseline report | No drop greater than 0.030 absolute versus exact B0 for that class |
| Weighted F1 and balanced accuracy | 0.575408 and 0.388196 | Neither drops by more than 0.020 absolute versus exact B0 |

Report accuracy, per-class support and precision/recall/F1, ordered confusion matrices, and predicted class counts for every configuration. The Good precision and other-class guardrails limit gains through excessive Good predictions. Use full-precision values for comparisons.

For a production recommendation also require a manifest-verified reproducible package, class and feature contract checks, deterministic repeated inference, train/serve preprocessing parity, no runtime downloads, verified local restart and rollback, and a clean frozen B0 regression run. Resource gates are at most **500 MiB** for required bundle contents and **500 ms warm p95** for single-request inference on the demo laptop. Measure B0 and candidates with identical CPU settings and a fixed validation cohort, with ten warmups and 100 timed single predictions per model. Report cold-load time separately.

## CPU experiment budget

Use up to **12 configurations across five folds**, or **60 CV fits**, plus one training refit per candidate. Cap the initial run at four hours on the demo CPU. Record incomplete runs and ask before expanding the budget. Use fixed recipes and a small smoke run to validate feature shapes and resource use. Smoke outcomes do not rank candidates.

| Version | Proposed comparisons |
|---|---|
| `2.0.0` / `P3-C1` | Compare Logistic Regression, Random Forest and XGBoost on two fixed feature sets each. Use lexical/structural features as the control and add MiniLM candidate/reference cosine, distance and embedding interactions in the semantic variant. Select P3-C1 from the semantic variants. |
| `3.0.0` / `P3-C2` | Starting from the selected C1 recipe, compare six variants: question-conditioned similarities, MPNet in place of MiniLM, fold-derived class weighting, removal of high-dimensional interactions while retaining scalar similarities, embeddings without the lexical block, and a paired variant using the two best CV improvements among question context, encoder swap and weighting. Rank only recipes that retain semantic features. If no eligible enhancement beats C1 in CV, preserve the measured result and carry forward the best distinct C2 recipe for comparison. |

Use question text as an input only for the question-conditioned experiments. Train and serve with the same versioned pipeline. Review semantic similarity quartiles by class and compare representation errors with the lexical baseline after the encoder is available. Leave resampling, calibration and decision-threshold tuning outside the initial budget. Any later calibration requires a predeclared grouped out-of-fold procedure and a separate budget change.

The semantic recipe includes reference-segment coverage and missing-information proxies from normalized encoder similarities. The lexical recipe includes reference-token coverage, missing-token fraction and answer-length ratios. Record Good-to-Excellent counts in every confusion matrix. Compare fitted recipe ablations across the approved grid and use mean replacement of individual numeric blocks on held-out predictions as supplementary sensitivity evidence. These features are proxies for aspects of relevance and completeness. They cannot establish factual correctness.

## Dependency and privacy plan

- Keep the recovered Phase 2 API, GX and experiment environments intact. Create a separate ignored Python 3.11 CPU environment for Phase 3 training. Resolve and pin Sentence Transformers, its CPU PyTorch and Transformers dependencies, and XGBoost after checking compatibility. Record exact versions and run dependency checks before fitting. Reuse the existing offline W&B conventions for sanitized aggregate run data.
- Proposed encoder revisions are [all-MiniLM-L6-v2 at `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) and [all-mpnet-base-v2 at `e8c3b32edf5434bc2275fc9bab85f82640a19130`](https://huggingface.co/sentence-transformers/all-mpnet-base-v2/tree/e8c3b32edf5434bc2275fc9bab85f82640a19130). Both model cards declare Apache 2.0. Fetch only required revision-pinned assets, record file hashes, prefer safetensors, and disable remote custom code. Generate embeddings locally. [Sentence Transformers installation documentation](https://www.sbert.net/docs/installation.html)
- Keep embeddings and row-level diagnostics in ignored private storage. Key the cache on data identity, text role and normalization, exact encoder revision, and encoding settings. Track only reviewed aggregate evidence. Keep W&B offline until separately approved publication and privacy review.
- Check new serving dependencies against the exact B0 pins in a disposable environment. Retain the current B0 runtime if compatible. If incompatible, present the smallest isolated candidate-runtime design before changing shared dependencies or packaging. Coordinate shared configuration with its owners and preserve the existing Person 2 interface.
