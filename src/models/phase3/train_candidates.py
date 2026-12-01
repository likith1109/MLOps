"""Train and freeze Phase 3 candidates without opening the reused test partition."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import logging
from pathlib import Path
import platform
import sys
from time import perf_counter, process_time
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.api.model_runtime import load_predictor
from src.models.phase3.encoder_assets import prepare_encoder, verify_encoder
from src.models.phase3.semantic_features import CandidateFeatures, Recipe, clean_inputs, numeric_blocks, semantic_blocks
from src.models.retrieve_model import verify_bundle
from src.utils.phase2_common import ROOT, git_identity, load_params, output_path, sha256, write_json
from src.utils.wandb_tracking import OfflineTracker

LOGGER = logging.getLogger(__name__)
CLASSIFIERS = {'logistic': LogisticRegression, 'forest': RandomForestClassifier, 'xgboost': XGBClassifier}


def fingerprint(value: Any) -> str:
    """Hash a deterministic JSON representation for identity keys."""
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def load_partition(params: dict[str, Any], name: str) -> tuple[pd.DataFrame, str]:
    """Open only a hash-pinned train or validation partition."""
    if name not in ('train', 'validation'):
        raise ValueError('Candidate development can open train and validation only')
    entry = params['phase2_gx']['inputs'][name]
    path = ROOT / entry['path']
    if sha256(path) != entry['sha256']:
        raise ValueError(f'Partition checksum mismatch: {name}')
    return pd.read_parquet(path), entry['sha256']


def scores(truth: np.ndarray, pred: np.ndarray, mapping: dict[int, str]) -> dict[str, Any]:
    """Report fixed-order class and aggregate scores only."""
    labels = sorted(mapping)
    precision, recall, f1, support = precision_recall_fscore_support(truth, pred, labels=labels, zero_division=0)
    confusion = confusion_matrix(truth, pred, labels=labels)
    good, excellent = (list(mapping[label] for label in labels).index(name) for name in ('Good', 'Excellent'))
    return {
        'accuracy': accuracy_score(truth, pred), 'balanced_accuracy': balanced_accuracy_score(truth, pred),
        'macro_f1': f1_score(truth, pred, labels=labels, average='macro', zero_division=0),
        'weighted_f1': f1_score(truth, pred, labels=labels, average='weighted', zero_division=0),
        'per_class': {mapping[label]: {'precision': float(p), 'recall': float(r), 'f1': float(f), 'support': int(n)}
                      for label, p, r, f, n in zip(labels, precision, recall, f1, support)},
        'confusion_matrix': confusion.tolist(), 'predicted_counts': confusion.sum(axis=0).tolist(),
        'good_correct': int(confusion[good, good]), 'good_to_excellent': int(confusion[good, excellent]),
    }


def ranked(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rank by the approved CV metrics then deterministic feature complexity."""
    return sorted(results, key=lambda row: (
        -row['cv_macro_f1'], -row['pooled']['per_class']['Good']['f1'],
        -row['pooled']['per_class']['Good']['recall'], row['max_features'],
        sum(bool(row['recipe'][key]) for key in ('question', 'weighted', 'lexical', 'interactions')),
        row['recipe']['name'],
    ))


def fit_model(
    recipe: Recipe, settings: dict[str, Any], records: list[dict[str, str]],
    blocks: dict[str, np.ndarray], y: np.ndarray,
) -> tuple[CandidateFeatures, Any]:
    """Fit learned processing and class weights solely on the supplied rows."""
    features = CandidateFeatures(recipe, settings).fit(records, blocks)
    options = dict(settings['classifier'][recipe.algorithm], random_state=settings['model_seed'])
    if recipe.algorithm != 'logistic':
        options['n_jobs'] = settings['threads']
    estimator = CLASSIFIERS[recipe.algorithm](**options)
    weights = compute_sample_weight('balanced', y) if recipe.weighted else None
    estimator.fit(features.transform(records, blocks), y, sample_weight=weights)
    return features, estimator


def select_rows(
    records: list[dict[str, str]], blocks: dict[str, np.ndarray], indices: np.ndarray,
) -> tuple[list[dict[str, str]], dict[str, np.ndarray]]:
    """Slice aligned text and deterministic features for one fold."""
    return [records[i] for i in indices], {name: block[indices] for name, block in blocks.items()}


def measure_latency(predict: Callable[[dict[str, str]], Any], records: list[dict[str, str]], cfg: dict[str, Any]) -> float:
    """Measure warm single-request inference without reusing embedding cache."""
    warm, count = cfg['warmup_requests'], cfg['timed_requests']
    if len(records) < warm + count:
        raise ValueError('Validation cohort is too small for the approved timing protocol')
    for record in records[:warm]:
        predict(record)
    elapsed = []
    for record in records[warm:warm + count]:
        started = perf_counter()
        predict(record)
        elapsed.append((perf_counter() - started) * 1000)
    return float(np.percentile(elapsed, 95))


class TrainingRun:
    """Budgeted experiment execution with verified local assets and offline evidence."""

    def __init__(self, params: dict[str, Any], directory: Path) -> None:
        self.params = params
        self.settings = params['phase3_training']
        self.root = output_path(ROOT, self.settings['output_root'])
        self.directory = directory
        self.encoders: dict[str, Any] = {}
        self.receipts: dict[str, dict[str, Any]] = {}
        self.blocks: dict[tuple[str, str], dict[str, np.ndarray]] = {}
        self.cpu_start, self.wall_start = process_time(), perf_counter()
        self.rows: list[dict[str, Any]] = []
        self.preprocess = params['phase2_final']['preprocessing']
        self.mapping = params['data']['target_classes']
        self.columns = self.preprocess['required_columns']
        self.tracking = params['phase2_experiments']['wandb']
        self.dependencies = {dist.metadata['Name']: dist.version for dist in metadata.distributions()}
        self.historical_fold_scores: list[float] | None = None

    def budget(self) -> dict[str, float]:
        """Return elapsed CPU and wall time, excluding artifact downloads."""
        return {'cpu_seconds': process_time() - self.cpu_start, 'wall_seconds': perf_counter() - self.wall_start}

    def enforce_budget(self) -> None:
        """Refuse to start another step when the approved budget is exhausted."""
        times = self.budget()
        if any(times[key] >= self.settings[f'max_{key}'] for key in times):
            raise TimeoutError('Approved initial CPU or wall-time budget exhausted')

    def encoder(self, name: str) -> Any:
        """Lazy-load a verified CPU encoder without contacting the network."""
        from sentence_transformers import SentenceTransformer

        if name not in self.encoders:
            spec = self.settings['encoders'][name]
            directory = output_path(self.root, self.settings['encoders_directory']) / name
            self.receipts[name] = verify_encoder(directory, spec)
            self.encoders[name] = SentenceTransformer(
                str(directory), device='cpu', trust_remote_code=False, local_files_only=True,
                model_kwargs={'use_safetensors': True},
            )
        return self.encoders[name]

    def embeddings(self, encoder: str | None, records: list[dict[str, str]], partition: str) -> dict[str, np.ndarray]:
        """Reuse deterministic features by split fingerprint, revision and feature settings."""
        if encoder is None:
            return {}
        key = (encoder, partition)
        if key not in self.blocks:
            local = self.encoder(encoder)
            identity = fingerprint({
                'split': partition, 'encoder': self.receipts[encoder], 'cleaning': self.preprocess,
                'batch_size': self.settings['batch_size'], 'concept_separator': self.settings['concept_separator'],
                'concept_match_threshold': self.settings['concept_match_threshold'],
                'feature_version': self.settings['feature_version'], 'dependencies': self.dependencies,
                'source': sha256(Path(sys.modules[CandidateFeatures.__module__].__file__)),
            })
            cache = output_path(self.root, self.settings['cache_directory'])
            cache.mkdir(parents=True, exist_ok=True)
            target = cache / f'{identity}.npz'
            if target.exists():
                with np.load(target, allow_pickle=False) as stored:
                    self.blocks[key] = {name: stored[name] for name in stored.files}
            else:
                started = perf_counter()
                self.blocks[key] = semantic_blocks(records, local, self.settings, use_question=True)
                np.savez_compressed(target, **self.blocks[key])
                LOGGER.info('Computed %s local embedding features in %.2f s', encoder, perf_counter() - started)
        return self.blocks[key]

    def evaluate_recipe(
        self, recipe: Recipe, records: list[dict[str, str]], y: np.ndarray,
        folds: list[tuple[np.ndarray, np.ndarray]], partition: str,
    ) -> dict[str, Any]:
        """Evaluate one recipe and retain sanitized fold and pooled evidence."""
        self.enforce_budget()
        started = perf_counter()
        blocks = self.embeddings(recipe.encoder, records, partition)
        predictions = np.empty_like(y)
        metrics = []
        width = 0
        for index, (fit, holdout) in enumerate(folds, 1):
            self.enforce_budget()
            tick = perf_counter()
            train, held = (select_rows(records, blocks, indices) for indices in (fit, holdout))
            pipeline, model = fit_model(recipe, self.settings, *train, y[fit])
            matrix = pipeline.transform(*held)
            width = max(width, matrix.shape[1])
            predictions[holdout] = model.predict(matrix)
            score = scores(y[holdout], predictions[holdout], self.mapping)
            metrics.append({'fold': index, 'fit_and_score_seconds': perf_counter() - tick, **score})
            write_json(self.directory / 'cv-progress.json', {'completed': self.rows, 'active_recipe': asdict(recipe), 'completed_folds': metrics, **self.budget()})
        values = [fold['macro_f1'] for fold in metrics]
        result = {
            'recipe': asdict(recipe), 'folds': metrics, 'cv_macro_f1': float(np.mean(values)),
            'cv_macro_f1_std': float(np.std(values, ddof=1)), 'pooled': scores(y, predictions, self.mapping),
            'max_features': width, 'wall_seconds': perf_counter() - started,
        }
        if self.historical_fold_scores is not None:
            result['paired_macro_f1_delta_vs_b0'] = [
                left - right for left, right in zip(values, self.historical_fold_scores, strict=True)
            ]
        self.rows.append(result)
        write_json(self.directory / 'cv-results.json', self.rows)
        LOGGER.info('%s CV macro-F1 %.6f', recipe.name, result['cv_macro_f1'])
        return result

    def track(self, name: str, config: dict[str, Any], result: dict[str, Any]) -> None:
        """Record a real offline W&B run from sanitized completed evidence."""
        folder = self.directory / name
        folder.mkdir(exist_ok=True)
        with OfflineTracker(self.tracking, folder, self.directory.name, name, config, ['metrics.json']) as tracker:
            for fold in result.get('folds', []):
                tracker.log(fold)
            tracker.log({key: value for key, value in result.items() if key != 'folds'})
            evidence = folder / 'metrics.json'
            write_json(evidence, result)
            tracker.log_reviewed([evidence])
            write_json(folder / 'offline-receipt.json', {'run_id': tracker.run.id, 'mode': 'offline'})

    def refit(
        self, recipe: Recipe, version: str, train: list[dict[str, str]], y: np.ndarray, train_id: str,
        raw_validation: list[dict[str, str]], truth: np.ndarray, validation_id: str,
    ) -> dict[str, Any]:
        """Fit the CV winner once, assess validation and freeze serialized candidate bytes."""
        self.enforce_budget()
        tick = perf_counter()
        validation = clean_inputs(raw_validation, self.preprocess)
        train_blocks = self.embeddings(recipe.encoder, train, train_id)
        validation_blocks = self.embeddings(recipe.encoder, validation, validation_id)
        fit_started = perf_counter()
        features, model = fit_model(recipe, self.settings, train, train_blocks, y)
        fit_time = perf_counter() - fit_started
        prediction = model.predict(features.transform(validation, validation_blocks))
        metrics = scores(truth, prediction, self.mapping)
        sensitivity = {
            name: scores(truth, model.predict(features.transform(validation, validation_blocks, mask=name)), self.mapping)
            for name in numeric_blocks(validation, recipe, validation_blocks, self.settings)
        }
        assert recipe.encoder is not None
        local = self.encoder(recipe.encoder)

        def predict(record: dict[str, str]) -> Any:
            """Run the same raw preprocessing and feature computation as serving."""
            records = clean_inputs([record], self.preprocess)
            blocks = semantic_blocks(records, local, self.settings, use_question=recipe.question)
            return model.predict(features.transform(records, blocks))

        latency = measure_latency(predict, raw_validation, self.settings['acceptance'])
        folder = self.directory / version
        folder.mkdir(exist_ok=True)
        model_path = folder / 'candidate.joblib'
        joblib.dump({'features': features, 'estimator': model, 'preprocessing': self.preprocess}, model_path, compress=self.params['phase2_confirmation']['serialization_compress'])
        encoder_root = output_path(self.root, self.settings['encoders_directory']) / recipe.encoder
        encoder_bytes = sum((encoder_root / file).stat().st_size for file in self.receipts[recipe.encoder]['files'])
        similarity = validation_blocks['similarity'][:, 0]
        return {
            'version': version, 'recipe': asdict(recipe), 'validation': metrics, 'numeric_block_sensitivity': sensitivity,
            'semantic_cosine_quartiles': {self.mapping[label]: np.quantile(similarity[truth == label], [.25, .5, .75]).tolist() for label in self.mapping},
            'fit_seconds': fit_time, 'wall_seconds': perf_counter() - tick, 'warm_p95_ms': latency,
            'candidate_bytes': model_path.stat().st_size, 'encoder_bytes': encoder_bytes,
            'candidate_sha256': sha256(model_path), 'required_assets_mib_before_packaging': (model_path.stat().st_size + encoder_bytes) / 2**20,
        }


def eligibility(candidate: dict[str, Any], baseline: dict[str, Any], gates: dict[str, Any]) -> dict[str, bool]:
    """Apply the frozen validation thresholds without rounding."""
    current = candidate['validation']
    good, baseline_good = current['per_class']['Good'], baseline['per_class']['Good']
    return {
        'macro_f1_gain': current['macro_f1'] - baseline['macro_f1'] >= gates['macro_f1_gain'],
        'good_correct': current['good_correct'] >= gates['good_correct_minimum'],
        'good_precision': good['precision'] >= baseline_good['precision'],
        'good_f1': good['f1'] >= gates['good_f1_minimum'],
        'other_class_f1': all(current['per_class'][name]['f1'] >= original['f1'] - gates['other_class_f1_drop']
                              for name, original in baseline['per_class'].items() if name != 'Good'),
        'weighted_f1': current['weighted_f1'] >= baseline['weighted_f1'] - gates['weighted_f1_drop'],
        'balanced_accuracy': current['balanced_accuracy'] >= baseline['balanced_accuracy'] - gates['balanced_accuracy_drop'],
        'warm_p95': candidate['warm_p95_ms'] <= gates['warm_p95_ms_max'],
        'required_assets_size_preliminary': candidate['required_assets_mib_before_packaging'] <= gates['bundle_mib_max'],
    }


def run_experiments(run: TrainingRun) -> None:
    """Execute the predeclared grid, freeze winners, then score validation only."""
    params, settings = run.params, run.settings
    data = params['data']
    train_frame, train_id = load_partition(params, 'train')
    train = clean_inputs(train_frame[run.columns].to_dict('records'), run.preprocess)
    y = train_frame[data['target_column']].to_numpy()
    groups = train_frame[data['group_column']]
    splitter = StratifiedGroupKFold(**params['phase2_experiments']['cv'])
    folds = list(splitter.split(train, y, groups))
    for fit, held in folds:
        if set(groups.iloc[fit]) & set(groups.iloc[held]) or set(y[fit]) != set(run.mapping) or set(y[held]) != set(run.mapping):
            raise ValueError('Grouped fold leakage or missing label')
    fold_ids = fingerprint([(fit.tolist(), held.tolist()) for fit, held in folds])
    history = ROOT / params['phase2_confirmation']['cv_directory'] / params['phase2_confirmation']['baseline']
    if all((history / name).is_file() for name in ('fold_assignments.json', 'metrics.json', 'provenance.json')):
        assignments = np.full(len(y), -1)
        for index, (_, held) in enumerate(folds):
            assignments[held] = index
        stored = json.loads((history / 'fold_assignments.json').read_text(encoding='utf-8'))
        expected = [{'row_position': i, 'question_id': str(group), 'validation_fold': int(assignments[i])}
                    for i, group in enumerate(groups)]
        provenance = json.loads((history / 'provenance.json').read_text(encoding='utf-8'))
        if stored == expected and provenance['train_sha256'] == train_id:
            metrics = json.loads((history / 'metrics.json').read_text(encoding='utf-8'))
            run.historical_fold_scores = [fold['metrics']['macro_f1'] for fold in sorted(metrics['folds'], key=lambda item: item['fold'])]
    common = {'train_sha256': train_id, 'fold_fingerprint': fold_ids, 'encoders': settings['encoders'],
              'feature_version': settings['feature_version'], 'seed': settings['model_seed'],
              'classifier_parameters': settings['classifier'], 'dependencies': run.dependencies}
    validation_frame, val_id = load_partition(params, 'validation')
    if set(validation_frame[data['group_column']]) & set(groups):
        raise ValueError('Held-out validation overlaps the training question groups')
    original = validation_frame[run.columns].to_dict('records')
    truth = validation_frame[data['target_column']].to_numpy()
    b0_config = params['phase2_api']
    bundle = ROOT / b0_config['bundle_path']
    verified = verify_bundle(bundle, params['phase2_retrieval'])
    cold = perf_counter()
    b0 = load_predictor(bundle, b0_config['manifest_filename'], b0_config['expected_manifest_sha256'], b0_config['expected_model_version'], b0_config['expected_configuration'])
    cold = perf_counter() - cold
    baseline = scores(truth, np.asarray([row['class_id'] for row in b0.predict_batch(original)]), run.mapping)
    baseline['warm_p95_ms'] = measure_latency(b0.predict_one, original, settings['acceptance'])
    baseline['cold_load_seconds'] = cold
    baseline['bundle_mib'] = sum((bundle / file).stat().st_size for file in [*verified['files_sha256'], b0_config['manifest_filename']]) / 2**20
    write_json(run.directory / 'pre-training-baseline.json', {
        'validation_sha256': val_id, 'B0': baseline, 'acceptance': settings['acceptance'],
        'historical_matching_fold_macro_f1': run.historical_fold_scores,
    })
    run.embeddings('minilm', train, train_id)
    for name in CLASSIFIERS:
        for encoder in (None, 'minilm'):
            recipe = Recipe(f'{name}-{encoder or "lexical"}', name, encoder=encoder)
            row = run.evaluate_recipe(recipe, train, y, folds, train_id)
            run.track(recipe.name, {**common, **asdict(recipe)}, row)

    c1 = Recipe(**ranked([row for row in run.rows if row['recipe']['encoder']])[0]['recipe'])
    enhancements = {
        'question': {'question': True}, 'mpnet': {'encoder': 'mpnet'}, 'weighted': {'weighted': True},
        'scalar': {'interactions': False}, 'no-lexical': {'lexical': False},
    }
    c2_rows = []
    for name, changes in enhancements.items():
        recipe = replace(c1, name=f'c2-{name}', **changes)
        row = run.evaluate_recipe(recipe, train, y, folds, train_id)
        c2_rows.append(row)
        run.track(recipe.name, {**common, **asdict(recipe)}, row)
    best_two = ranked(c2_rows[:3])[:2]
    combined = {key: value for row in best_two for key, value in enhancements[row['recipe']['name'][3:]].items()}
    recipe = replace(c1, name='c2-paired', **combined)
    row = run.evaluate_recipe(recipe, train, y, folds, train_id)
    c2_rows.append(row)
    run.track(recipe.name, {**common, **asdict(recipe)}, row)
    c2 = Recipe(**ranked(c2_rows)[0]['recipe'])

    selected_path = run.directory / 'selection.json'
    write_json(selected_path, {'versions': {'2.0.0': asdict(c1), '3.0.0': asdict(c2)}, 'cv_results_sha256': sha256(run.directory / 'cv-results.json'), **common})
    results = []
    for recipe, version in ((c1, '2.0.0'), (c2, '3.0.0')):
        result = run.refit(recipe, version, train, y, train_id, original, truth, val_id)
        result['eligibility'] = eligibility(result, baseline, settings['acceptance'])
        results.append(result)
        run.track(f'validation-{version}', {**common, 'validation_sha256': val_id, **asdict(recipe)}, result)
    write_json(run.directory / 'frozen-evidence.json', {
        'baseline': baseline, 'candidates': results, 'selection_sha256': sha256(selected_path),
        'validation_sha256': val_id, 'source': git_identity(), 'settings_fingerprint': fingerprint(settings),
        'python': platform.python_version(), 'resources': run.budget(), 'threads': settings['threads'],
        'test_evaluated': False, 'registry_uploaded': False,
    })


def main() -> None:
    """Prepare approved public encoders or run the offline candidate experiments."""
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--prepare-encoder', metavar='NAME', help='Download and verify one configured public encoder')
    options = args.parse_args()
    params = load_params()
    logging.basicConfig(level=params['base']['log_level'])
    settings = params['phase3_training']
    root = output_path(ROOT, settings['output_root'])
    if options.prepare_encoder:
        name = options.prepare_encoder
        spec = settings['encoders'][name]
        directory = output_path(root, settings['encoders_directory']) / name
        prepare_encoder(directory, spec, settings['encoder_files'])
        return
    import torch

    torch.set_num_threads(settings['threads'])
    torch.set_num_interop_threads(settings['threads'])
    stamp = datetime.now(timezone.utc).strftime('phase3-%Y%m%dT%H%M%SZ')
    directory = output_path(root, settings['runs_directory']) / stamp
    directory.mkdir(parents=True, exist_ok=False)
    run = TrainingRun(params, directory)
    write_json(directory / 'protocol.json', {'settings': settings, 'source': git_identity(), 'dependencies': run.dependencies})
    try:
        with threadpool_limits(limits=settings['threads']):
            run_experiments(run)
    except Exception:
        write_json(directory / 'incomplete.json', {'completed_configurations': len(run.rows), **run.budget()})
        raise
    LOGGER.info('Frozen experiment evidence saved under %s', directory.relative_to(ROOT))


if __name__ == '__main__':
    main()
