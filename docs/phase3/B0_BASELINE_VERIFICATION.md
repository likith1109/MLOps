# Person 1 baseline verification

Verified on 2026-12-01 from `phase-3-model-governance`, starting at `a21ddcc4603572c1cbb0f125706f8c02ca12bb3d`. The [Person 2 handoff](PERSON2_TECHNICAL_HANDOFF.md) remains the shared inference contract. This stage did not change serving code, train a model, or publish data.

## Asset and environment recovery

- Used the existing immutable B0 `1.0.0` bundle and historical confirmation evidence from the Phase 2 worktree. Verified the configured manifest SHA-256, exact 16-file set, individual checksums, bundle version and configuration, compatible source, feature order, and class mapping. Staged only the required verified bundle and regression inputs inside the ignored Phase 3 artifact directory. No registry download was needed. Phase 2 files were reused read-only.
- Used the dataset locations already configured in `params.yaml`. The three processed Parquet SHA-256 fingerprints match the pinned Phase 2 configuration. The raw Parquet matches DVC byte-for-byte. The existing Windows CSV has CRLF line endings and matches the DVC fingerprint after normalizing to LF in memory. No dataset file was rewritten.
- The raw dataset contains all eight required columns, with 2,273 rows and 81 questions. The labels match the existing score thresholds for the raw export and all processed splits. Train, validation and test have pairwise disjoint question groups. The test partition was read for integrity, label and group checks and was never passed to the predictor.
- Ran the API regression in the Phase 2 isolated API environment. All frozen inference package pins matched, including the exact scikit-learn version. The original experiment and GX environments were reused separately for Parquet analysis and data checks. The frontend integration test used the experiment environment for `requests` and the API environment for the FastAPI stack. Existing environments were left intact.

## Reproduced validation evidence

Class order is Poor, Needs Improvement, Good, Excellent. Confusion rows are human-derived labels and columns are predictions.

| Split | Rows | Question groups | Class supports |
|---|---:|---:|---|
| Train | 1,561 | 56 | 62 / 233 / 277 / 989 |
| Validation | 229 | 8 | 8 / 38 / 33 / 150 |
| Test, integrity checks only | 483 | 17 | 10 / 99 / 86 / 288 |

Frozen B0 validation accuracy was 0.576419, macro-F1 was 0.377762, weighted F1 was 0.575408, and balanced accuracy was 0.388196.

| Class | Precision | Recall | F1 | Candidate words, Q1 / median / Q3 | Fitted lexical cosine, Q1 / median / Q3 |
|---|---:|---:|---:|---|---|
| Poor | 0.200000 | 0.125000 | 0.153846 | 11.75 / 20 / 29 | 0.0044 / 0.0059 / 0.0065 |
| Needs Improvement | 0.344262 | 0.552632 | 0.424242 | 5.25 / 11 / 18 | 0.0059 / 0.0121 / 0.0803 |
| Good | 0.272727 | 0.181818 | 0.218182 | 6 / 14 / 21 | 0.0368 / 0.0803 / 0.2214 |
| Excellent | 0.737589 | 0.693333 | 0.714777 | 10 / 16 / 22.75 | 0.0746 / 0.2122 / 0.4652 |

```text
  1   0   3   4
  1  21   2  14
  1   7   6  19
  2  33  11 104
```

B0 recovered 6 of 33 Good answers. Of the other 27, it assigned 19 to Excellent, seven to Needs Improvement, and one to Poor. Of 22 answers predicted Good, 16 belonged to another class. Answer length and lexical cosine overlap between adjacent classes. A representative Good-to-Needs Improvement error had four words, cosine 0.0111, score 3.50 and a one-point grader gap. A representative Good-to-Excellent error had 24 words, cosine 0.2175, score 4.00 and no grader gap. The first is on a class boundary, and the second shows that score boundaries and grader disagreement cannot explain every error. Neither case establishes a causal mechanism. Semantic overlap has not yet been measured. The [Phase 2 quality analysis](../phase2/model_quality_risk.md) records targeted evidence of lexical feature collisions.

The [Phase 2 final report](../phase2/final_evaluation_and_bundle.md) historically recorded reused-test macro-F1 of 0.392525 and Good recall of 0.081395. Those results were not rerun. The existing benchmark will remain untouched for candidate scoring until the final-evaluation approval checkpoint.

## Reproduction and regression

Run from the Phase 3 root using PowerShell. The regression commands assume the verified legacy assets have been recovered to the configured ignored paths.

```powershell
$phase2 = Resolve-Path ../MLOps-phase-2
$apiPython = Join-Path $phase2 '.venv-api/Scripts/python.exe'
$experimentPython = Join-Path $phase2 '.venv-experiments/Scripts/python.exe'
$gxPython = Join-Path $phase2 '.venv-gx/Scripts/python.exe'
$env:PYTHONDONTWRITEBYTECODE = '1'
& $experimentPython -B src/models/phase3/verify_baseline.py
& $apiPython -m pytest -o addopts= -p no:cacheprovider -q tests/test_api.py tests/test_phase3_prediction_handoff.py tests/test_model_retrieval.py tests/test_split.py
& $gxPython -m pytest -o addopts= -p no:cacheprovider -q tests/test_gx_validation.py tests/test_gx_group_leakage.py
& $experimentPython -m pytest -o addopts= -p no:cacheprovider -q tests/test_phase2_inference.py tests/test_inference_bundle.py
& $experimentPython -m pytest -o addopts= -p no:cacheprovider -q tests/test_features.py tests/test_phase2_experiments.py tests/test_phase2_confirmation.py tests/test_confirmation_artifacts.py tests/test_wandb_tracking.py
$apiPackages = Join-Path $phase2 '.venv-api/Lib/site-packages'
& $experimentPython -c 'import site, sys; site.addsitedir(sys.argv[1]); import pytest; raise SystemExit(pytest.main(["-o","addopts=","-p","no:cacheprovider","-q","frontend/tests/test_api_integration.py"]))' $apiPackages
```

Final results were 57 passed for isolated API and shared-runtime regression, 30 for GX and leakage, 13 for legacy inference and bundle checks, and 36 for feature, experiment, confirmation and tracking checks. The frontend API integration suite separately passed both tests, including real B0 prediction. It emitted a Starlette TestClient deprecation warning. Initial frontend collection failed in the intentionally minimal API environment because it does not include `requests`. Initial Phase 2 confirmation checks lacked local historical artifacts. Both sets passed after choosing the appropriate environment and recovering the required historical files. No tests were changed.
