# Phase 3 candidate comparison and final-evaluation checkpoint

The 12 approved configurations completed five grouped folds each. Both selected recipes were frozen by CV rank before candidate validation. Both improved validation macro-F1 and reduced Good-to-Excellent errors. Both failed the fixed Good precision and F1 gates. B0 remains the production baseline.

This report uses training and validation only. No new access to the reused test partition occurred during this experiment. No candidate was approved, no Registry aliases changed, and the W&B evidence remains offline.

## Grouped cross-validation

Folds use the original train checksum and the existing shuffled stratified question-group splitter. All 12 candidates used the same five assignments. The historical B0 fold positions and question groups matched exactly. The table records held-out fold macro-F1, its mean and sample standard deviation, and pooled Good behavior. All fold-level confusion matrices and per-class and overall metrics are in the local sanitized aggregate evidence. Lexical controls are comparison runs only.

| Recipe | Macro-F1 folds 1 to 5 | Mean | SD | Mean delta vs B0 | Pooled Good F1 | Good correct / Good to Excellent | Wall s |
|---|---|---|---|---|---|---|---|
| B0 (historical matched folds) | 0.422289 / 0.331245 / 0.312728 / 0.365600 / 0.413270 | 0.369026 | 0.048485 | Reference | See Phase 2 evidence | See Phase 2 evidence | Historical |
| logistic-lexical | 0.320262 / 0.296834 / 0.401156 / 0.389824 / 0.419328 | 0.365481 | 0.053670 | -0.003546 | 0.156658 | 30 / 180 | 1.30 |
| logistic-minilm | 0.345098 / 0.401516 / 0.323599 / 0.454653 / 0.395942 | 0.384162 | 0.051485 | +0.015135 | 0.238185 | 63 / 128 | 4.09 |
| forest-lexical | 0.261641 / 0.323853 / 0.287700 / 0.252473 / 0.356431 | 0.296419 | 0.043505 | -0.072607 | 0.006645 | 1 / 248 | 6.88 |
| forest-minilm | 0.197087 / 0.195960 / 0.198355 / 0.188129 / 0.190816 | 0.194069 | 0.004385 | -0.174957 | 0.000000 | 0 / 275 | 19.95 |
| xgboost-lexical | 0.323506 / 0.384492 / 0.338983 / 0.363934 / 0.371669 | 0.356517 | 0.024821 | -0.012510 | 0.136253 | 28 / 175 | 22.62 |
| xgboost-minilm | 0.367271 / 0.326741 / 0.326678 / 0.242334 / 0.385028 | 0.329610 | 0.055053 | -0.039416 | 0.135977 | 24 / 216 | 130.84 |
| c2-question | 0.342275 / 0.398668 / 0.317379 / 0.449564 / 0.394657 | 0.380508 | 0.051831 | +0.011482 | 0.232645 | 62 / 132 | 3.42 |
| c2-mpnet | 0.339674 / 0.317022 / 0.336148 / 0.283184 / 0.414062 | 0.338018 | 0.048054 | -0.031008 | 0.233449 | 67 / 151 | 175.22 |
| c2-weighted | 0.341326 / 0.390955 / 0.316994 / 0.437169 / 0.408871 | 0.379063 | 0.049201 | +0.010036 | 0.242202 | 66 / 118 | 3.51 |
| c2-scalar | 0.324390 / 0.303509 / 0.350439 / 0.407264 / 0.418400 | 0.360801 | 0.050478 | -0.008226 | 0.111959 | 22 / 175 | 1.03 |
| c2-no-lexical | 0.315821 / 0.389876 / 0.319385 / 0.413517 / 0.388497 | 0.365419 | 0.044786 | -0.003607 | 0.212121 | 56 / 135 | 2.15 |
| c2-paired | 0.336468 / 0.391752 / 0.319667 / 0.432173 / 0.391418 | 0.374296 | 0.045724 | +0.005269 | 0.241758 | 66 / 119 | 3.42 |

The frozen C1 recipe is unweighted Logistic Regression with MiniLM, TF-IDF, lexical coverage and length proxies, candidate/reference whole-text similarity, segment-level coverage, and embedding difference/product features. Adding MiniLM features to the three lexical controls improved the Logistic Regression result and reduced the Random Forest and XGBoost results. Selection used the strongest semantic configuration.

The frozen C2 recipe adds question-to-answer and question-to-reference semantic similarity to C1. It led the C2 variants by mean CV macro-F1. Its mean was lower than C1's overall. Question context and class weighting were the two highest CV variants of the three candidate paired components. The paired recipe did not beat either component alone. The encoder swap to MPNet, removing the interaction vectors, and removing the lexical feature block each lowered CV macro-F1 relative to C1. Class weighting reduced the pooled Good-to-Excellent count at a lower overall CV mean, so it did not win selection.

## Held-out validation

Class order is Poor, Needs Improvement, Good, Excellent. Both candidates were fitted once on the frozen training partition before held-out scoring. All models were assessed on the same 229 answers across eight validation question groups.

| Model | Accuracy | Macro-F1 | Weighted F1 | Balanced accuracy | Good correct | Good to Excellent | Predicted Good |
|---|---|---|---|---|---|---|---|
| B0 1.0.0 | 0.576419 | 0.377762 | 0.575408 | 0.388196 | 6 | 19 | 22 |
| P3-C1 2.0.0 | 0.589520 | 0.423062 | 0.605783 | 0.416942 | 10 | 14 | 48 |
| P3-C2 3.0.0 | 0.580786 | 0.459444 | 0.601260 | 0.448104 | 10 | 14 | 50 |

| Model | Class | Support | Precision | Recall | F1 |
|---|---|---|---|---|---|
| B0 1.0.0 | Poor | 8 | 0.200000 | 0.125000 | 0.153846 |
| B0 1.0.0 | Needs Improvement | 38 | 0.344262 | 0.552632 | 0.424242 |
| B0 1.0.0 | Good | 33 | 0.272727 | 0.181818 | 0.218182 |
| B0 1.0.0 | Excellent | 150 | 0.737589 | 0.693333 | 0.714777 |
| P3-C1 2.0.0 | Poor | 8 | 0.400000 | 0.250000 | 0.307692 |
| P3-C1 2.0.0 | Needs Improvement | 38 | 0.365854 | 0.394737 | 0.379747 |
| P3-C1 2.0.0 | Good | 33 | 0.208333 | 0.303030 | 0.246914 |
| P3-C1 2.0.0 | Excellent | 150 | 0.800000 | 0.720000 | 0.757895 |
| P3-C2 3.0.0 | Poor | 8 | 0.600000 | 0.375000 | 0.461538 |
| P3-C2 3.0.0 | Needs Improvement | 38 | 0.372093 | 0.421053 | 0.395062 |
| P3-C2 3.0.0 | Good | 33 | 0.200000 | 0.303030 | 0.240964 |
| P3-C2 3.0.0 | Excellent | 150 | 0.793893 | 0.693333 | 0.740214 |

### B0 1.0.0 confusion matrix

Rows are actual classes and columns are predicted classes.

```text
  1   0   3   4
  1  21   2  14
  1   7   6  19
  2  33  11 104
```

### P3-C1 2.0.0 confusion matrix

Rows are actual classes and columns are predicted classes.

```text
  2   2   1   3
  3  15  10  10
  0   9  10  14
  0  15  27 108
```

### P3-C2 3.0.0 confusion matrix

Rows are actual classes and columns are predicted classes.

```text
  3   1   1   3
  2  16  10  10
  0   9  10  14
  0  17  29 104
```

### Good versus Excellent

Both candidates recovered 10 of 33 Good answers, up from six, and cut the Good-to-Excellent errors from 19 to 14. Their Good prediction totals rose from 22 to 48 and 50. Correct Good predictions increased by four, while false Good predictions increased from 16 to 38 and 40. Excellent-to-Good errors alone rose from 11 for B0 to 27 for C1 and 29 for C2. The recall gain therefore came with a substantial precision cost. C2's higher validation macro-F1 came from gains elsewhere, especially Poor, rather than from better Good classification than C1.

### Numeric block sensitivity

For each fitted candidate, replace one standardized numeric block with its training mean and predict validation again as a diagnostic. The table shows the delta from that candidate's unchanged validation result. These are sensitivity measurements with fixed models. The CV recipes above contain the retrained ablations. Neither set of results was used to revise the frozen configurations.

| Model | Block replaced | Macro-F1 delta | Good F1 delta | Good correct | Good to Excellent |
|---|---|---|---|---|---|
| 2.0.0 | lexical_coverage | +0.039923 | +0.009497 | 10 | 15 |
| 2.0.0 | answer_length | +0.000309 | -0.003011 | 10 | 14 |
| 2.0.0 | similarity | -0.002280 | +0.000000 | 10 | 14 |
| 2.0.0 | concept_coverage | +0.004895 | -0.005950 | 10 | 14 |
| 2.0.0 | interactions | -0.225173 | -0.246914 | 0 | 33 |
| 3.0.0 | lexical_coverage | +0.012861 | +0.012201 | 10 | 16 |
| 3.0.0 | answer_length | -0.000056 | -0.002869 | 10 | 14 |
| 3.0.0 | similarity | +0.008898 | -0.002869 | 10 | 14 |
| 3.0.0 | concept_coverage | +0.005528 | -0.002869 | 10 | 14 |
| 3.0.0 | interactions | -0.261555 | -0.240964 | 0 | 33 |
| 3.0.0 | question_relevance | -0.032553 | +0.000000 | 10 | 14 |

| Model | Class | Semantic cosine Q1 / median / Q3 |
|---|---|---|
| 2.0.0 | Poor | 0.305482 / 0.329855 / 0.364909 |
| 2.0.0 | Needs Improvement | 0.275762 / 0.426556 / 0.499807 |
| 2.0.0 | Good | 0.317736 / 0.494047 / 0.619027 |
| 2.0.0 | Excellent | 0.561205 / 0.663573 / 0.801253 |
| 3.0.0 | Poor | 0.305482 / 0.329855 / 0.364909 |
| 3.0.0 | Needs Improvement | 0.275762 / 0.426556 / 0.499807 |
| 3.0.0 | Good | 0.317736 / 0.494047 / 0.619027 |
| 3.0.0 | Excellent | 0.561205 / 0.663573 / 0.801253 |

The semantic cosine distributions for Good and Excellent overlap. Token coverage, segment alignment, missing-information summaries, answer length and question relevance are only proxies. The comparison does not establish that these models assess factual correctness or answer completeness.

## Fixed acceptance assessment

Gate outcomes use the exact unrounded B0 values and the thresholds recorded before training.

| Gate | P3-C1 | P3-C2 |
|---|---|---|
| Macro-F1 gain at least 0.020 | Pass | Pass |
| At least 9 of 33 Good correct | Pass | Pass |
| Good precision at least B0 | Fail | Fail |
| Good F1 at least 0.280 | Fail | Fail |
| No other class F1 drops by more than 0.030 | Fail | Pass |
| Weighted F1 drops by no more than 0.020 | Pass | Pass |
| Balanced accuracy drops by no more than 0.020 | Pass | Pass |
| Warm p95 at most 500 ms | Pass | Pass |
| Known required payload at most 500 MiB, preliminary | Pass | Pass |

C1 also missed the other-class guardrail on Needs Improvement F1. Both candidate artifacts are retained with their real measured results. Production package integrity, complete bundle size, restart and rollback verification are later gates. Neither candidate qualifies for production promotion on current evidence.

## Resources, frozen identity and offline tracking

| Model | Warm p95 ms | Load verification s | Serialized model bytes | Bundle or known payload MiB | Final fit s |
|---|---|---|---|---|---|
| B0 | 75.118 | 0.361 | Included in bundle | 6.052 | Frozen legacy fit |
| 2.0.0 | 93.044 | 4.393 | 105893 | 87.437 | 1.066 |
| 3.0.0 | 105.141 | 0.273 | 106001 | 87.437 | 0.920 |

The run used two configured CPU threads, 805.39 process CPU seconds and 446.37 wall seconds. The observed training process peak working set reached at least 1.51 GiB. The measured first-pass encoding took 35.78 seconds for MiniLM and 168.77 seconds for MPNet. Warm latency uses ten warmups and 100 timed single predictions on the same validation cohort, with candidate preprocessing and fresh embeddings included. Load measurements are local file verification and model initialization measurements. They may benefit from the host file cache. Candidate payload estimates include the serialized estimator, fitted pipeline and required encoder assets. Release metadata and full bundle verification are still pending.

The separate Python 3.11 CPU training environment resolved the frozen B0 inference pins alongside Torch 2.15.0+cpu, Sentence Transformers 6.3.0, Transformers 5.24.1, XGBoost 3.2.0 and W&B 0.31.0. Dependency checks passed and B0 loaded successfully in that environment for the comparison. Deployment assembly with the monitoring dependencies still needs verification. The existing isolated B0 API environment and the Person 2 handoff were preserved.

Fourteen genuine offline W&B run receipts were written, covering the 12 CV recipes and two validation refits. The private SDK log directories may contain local paths and require review before any external transfer. The explicitly logged metrics and reviewed evidence contain aggregate values. No row-level answers or model binaries were logged as W&B artifacts. No synchronization was run.

Selection manifest SHA-256 is `cad4fa74224bc7d24e5c8f230d4b11fb07b287ba0934016bd51d999f1584fa75`. CV evidence SHA-256 is `641bb14754febd25f9bb659e2c577d5894a4d9ef9b78cd15395e43bf4547d9d6`.

| Version | Frozen recipe | Candidate SHA-256 | Verified encoder receipt SHA-256 |
|---|---|---|---|
| 2.0.0 | logistic-minilm | 0af13c9610816c98588a1464e7d9aad9106cc12d3078da83c0a0ae2df682dced | 1d9c2f113566f23e46aa9b30b89620055c6d91d595254e2bbee31d61b08f1b1b |
| 3.0.0 | c2-question | 4833dda37f1cd78ee5778e1f18f417d9fd1c0ba6989ae2d2902281f4a7df43a0 | 1d9c2f113566f23e46aa9b30b89620055c6d91d595254e2bbee31d61b08f1b1b |

Both saved candidates reloaded locally with the canonical class order. Repeat and single-versus-batch predictions agreed across 12 training probe rows. Verification used the frozen hashes and made no additional fit or held-out validation decision.

## Reproduction and remaining work

The run is in ignored Phase 3 storage under its local experiment ID. Key evidence includes `pre-training-baseline.json`, `cv-results.json`, `selection.json`, `frozen-evidence.json`, and `frozen-checks.json`. Only sanitized aggregate evidence is in this report.

The run used the approved `params.yaml` settings and the [training requirements](../../requirements-phase3-models.txt). From the Phase 3 root, the local commands for the current CPU setup are:

```powershell
python -m venv .venv-phase3
$phase3 = './.venv-phase3/Scripts/python.exe'
& $phase3 -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu'
& $phase3 -m pip install -r requirements-phase3-models.txt
& $phase3 -m pip check
& $phase3 -B src/models/phase3/train_candidates.py --prepare-encoder minilm
& $phase3 -B src/models/phase3/train_candidates.py --prepare-encoder mpnet
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:WANDB_MODE = 'offline'
& $phase3 -B src/models/phase3/train_candidates.py
& $phase3 -m pytest -o addopts= -p no:cacheprovider -q tests/test_phase3_candidate_features.py tests/test_phase3_governance_store.py
```

The separate B0 isolated API run passed 44 tests covering serving, the shared monitoring handoff, and retrieval. Four fixture tests passed for candidate features and SQLite governance. The new SQLite store proves atomic state and audit writes, state recovery, protection from stale transitions, and one winner among concurrent transition attempts. It is not wired to the production API. Catalog, lifecycle API wiring, final bundle construction, restart/rollback integration and the Person 3 handoff remain incomplete.

The next checkpoint is approval for a single descriptive evaluation of the reused test benchmark using the frozen configurations above. Any subsequent production recommendation or publication follows its own approval checkpoint.
