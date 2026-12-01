# Final reused-benchmark comparison

The test partition is a **reused historical benchmark**. It contains 483 answers across 17 question groups. The three frozen models were scored once during this stage, with no training, calibration or threshold changes. The evaluation verified the pinned B0 bundle, both candidate artifact hashes, encoder receipts, feature source and configuration identities and canonical class order before accessing the partition.

**Production decision:** B0 remains approved. Neither experimental candidate passed the predefined validation gates, and both had lower macro-F1 on the reused benchmark. The results did not change the selected recipes or acceptance criteria.

## Three-model comparison

| Model | CV macro-F1 | Validation accuracy / macro-F1 / weighted F1 / balanced accuracy | Reused test accuracy / macro-F1 / weighted F1 / balanced accuracy |
|---|---|---|---|
| 1.0.0 | 0.369026 | 0.576419 / 0.377762 / 0.575408 / 0.388196 | 0.590062 / 0.392525 / 0.554418 / 0.388752 |
| 2.0.0 | 0.384162 | 0.589520 / 0.423062 / 0.605783 / 0.416942 | 0.513458 / 0.347624 / 0.505444 / 0.352677 |
| 3.0.0 | 0.380508 | 0.580786 / 0.459444 / 0.601260 / 0.448104 | 0.517598 / 0.347352 / 0.509467 / 0.352374 |

| Model | Reused test metric | Absolute change vs B0 | Relative change vs B0 |
|---|---|---|---|
| 2.0.0 | accuracy | -0.076605 | -12.98% |
| 2.0.0 | macro_f1 | -0.044901 | -11.44% |
| 2.0.0 | weighted_f1 | -0.048974 | -8.83% |
| 2.0.0 | balanced_accuracy | -0.036075 | -9.28% |
| 3.0.0 | accuracy | -0.072464 | -12.28% |
| 3.0.0 | macro_f1 | -0.045173 | -11.51% |
| 3.0.0 | weighted_f1 | -0.044951 | -8.11% |
| 3.0.0 | balanced_accuracy | -0.036378 | -9.36% |

| Model | Partition | Macro-F1 absolute change vs B0 | Relative change vs B0 |
|---|---|---|---|
| 2.0.0 | Grouped CV | +0.015135 | +4.10% |
| 2.0.0 | Validation | +0.045300 | +11.99% |
| 3.0.0 | Grouped CV | +0.011482 | +3.11% |
| 3.0.0 | Validation | +0.081683 | +21.62% |

Grouped CV uses the 56 training question groups, and the fixed validation and reused test partitions contain different held-out questions with 8 and 17 groups respectively. The phase rankings differ. The data show sensitivity to evaluation partition and class mix and do not establish a causal explanation for the differences. C2 led validation macro-F1, while B0 led the reused benchmark. B0 results reproduce the historical report.

## Per-class reused benchmark results

| Model | Class | Support | Precision | Recall | F1 |
|---|---|---|---|---|---|
| 1.0.0 | Poor | 10 | 0.375000 | 0.300000 | 0.333333 |
| 1.0.0 | Needs Improvement | 99 | 0.423077 | 0.333333 | 0.372881 |
| 1.0.0 | Good | 86 | 0.148936 | 0.081395 | 0.105263 |
| 1.0.0 | Excellent | 288 | 0.691429 | 0.840278 | 0.758621 |
| 2.0.0 | Poor | 10 | 0.250000 | 0.300000 | 0.272727 |
| 2.0.0 | Needs Improvement | 99 | 0.309859 | 0.222222 | 0.258824 |
| 2.0.0 | Good | 86 | 0.150538 | 0.162791 | 0.156425 |
| 2.0.0 | Excellent | 288 | 0.680782 | 0.725694 | 0.702521 |
| 3.0.0 | Poor | 10 | 0.250000 | 0.300000 | 0.272727 |
| 3.0.0 | Needs Improvement | 99 | 0.309859 | 0.222222 | 0.258824 |
| 3.0.0 | Good | 86 | 0.139785 | 0.151163 | 0.145251 |
| 3.0.0 | Excellent | 288 | 0.690554 | 0.736111 | 0.712605 |

Confusion matrices use Poor, Needs Improvement, Good, Excellent in row and column order. Rows are actual classes.

### 1.0.0

```text
  3   3   2   2
  2  33  16  48
  1  20   7  58
  2  22  22 242
```

### 2.0.0

```text
  3   1   4   2
  4  22  27  46
  3  19  14  50
  2  29  48 209
```

### 3.0.0

```text
  3   1   4   2
  4  22  29  44
  3  21  13  49
  2  27  47 212
```

| Split | Model | Good TP | Good FP | Good FN | Good to Excellent | Excellent to Good |
|---|---|---|---|---|---|---|
| Validation | 1.0.0 | 6 | 16 | 27 | 19 | 11 |
| Validation | 2.0.0 | 10 | 38 | 23 | 14 | 27 |
| Validation | 3.0.0 | 10 | 40 | 23 | 14 | 29 |
| Reused test | 1.0.0 | 7 | 40 | 79 | 58 | 22 |
| Reused test | 2.0.0 | 14 | 79 | 72 | 50 | 48 |
| Reused test | 3.0.0 | 13 | 80 | 73 | 49 | 47 |

Both candidates assigned Good more often. On validation the additional four true positives came with 22 and 24 additional false positives, respectively, and many were actually Excellent. On the reused benchmark, C1 doubled the Good true-positive count while adding 39 false positives, leaving precision slightly higher than B0 (0.150538 versus 0.148936). C2 added six true positives and 40 false positives, reducing precision to 0.139785. Lower precision is therefore a validation finding for both candidates and a reused-test finding for C2 only. The gain in Good recall came alongside extra mistakes on adjacent classes. Semantic features improved some metrics and worsened others.

## Packaged releases and eligibility

| Version | Complete payload bytes | Complete payload MiB | Warm p95 ms | Manifest SHA-256 | Production approval |
|---|---|---|---|---|---|
| 1.0.0 | 6346491 | 6.052 | 75.118 | 036f6ac95e47d096d55839f4afe76751af7b7164e8b02b39f1acb8a8a2f85c99 | Approved |
| 2.0.0 | 91712635 | 87.464 | 93.044 | 9e55dcb49e495765046882f6d621fd31befa65ca36978e2bcc3ad5b8c3622577 | Experimental only |
| 3.0.0 | 91712753 | 87.464 | 105.141 | e0904923b0d705b4cd02619185b819be2e0d0588eae712b36b009724a6c35d7b | Experimental only |

Warm p95 is the previously measured identical validation-cohort protocol. Each complete candidate package contains the frozen estimator and fitted features, encoder assets and hash receipt, class mapping, dependency pins, reviewed compatibility source, aggregate evaluation evidence, and a model card. Offline reload and raw single-versus-batch predictions agreed across 12 training probes per package. MiniLM revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` was selected for both candidates.

Both candidates passed the validation macro-F1, Good count, latency and size gates. Both failed Good precision and Good F1 gates. C1 also missed the Needs Improvement F1 guardrail. The full gate table and ablation evidence remain in [candidate comparison](CANDIDATE_COMPARISON.md).

## Reproduction record

The single authorized run used `python -B src/models/phase3/evaluate_frozen.py phase3-20261201T120859Z --approved-reused-benchmark` with local assets and the offline environment. The attempt receipt prevents accidental rescoring. Aggregate evidence is stored in ignored local Phase 3 artifacts. Bundle construction was performed separately by `src/models/phase3/package_candidates.py`. Keep both artifacts private pending publication approval.
