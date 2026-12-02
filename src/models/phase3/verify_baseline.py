"""Verify frozen Phase 2 assets and report aggregate B0 validation diagnostics."""
from __future__ import annotations

import hashlib
from itertools import combinations
import json
import logging
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.api.model_runtime import load_predictor
from src.data.prepare_dataset import compute_quality_label
from src.inference.predict import clean_record
from src.models.retrieve_model import verify_bundle
from src.utils.phase2_common import ROOT, load_params, sha256

LOGGER = logging.getLogger(__name__)


def main() -> None:
    """Verify data and report validation-only metrics without fitting or publishing."""
    params = load_params()
    logging.basicConfig(level=params['base']['log_level'], format='%(message)s')
    data, inputs, api = params['data'], params['phase2_gx']['inputs'], params['phase2_api']
    bundle = ROOT / os.environ.get(api['bundle_environment_variable'], api['bundle_path'])
    manifest = verify_bundle(bundle, params['phase2_retrieval'])
    predictor = load_predictor(
        bundle, api['manifest_filename'], api['expected_manifest_sha256'],
        api['expected_model_version'], api['expected_configuration'],
    )
    LOGGER.info(
        'Verified bundle %s/%s, %d manifest-listed files',
        manifest['bundle_version'], manifest['selected_configuration'], len(manifest['files_sha256']),
    )

    label, group = data['target_column'], data['group_column']
    classes = sorted(data['target_classes'])
    frames: dict[str, pd.DataFrame] = {}
    groups: dict[str, set[str]] = {}
    for name, settings in inputs.items():
        path = ROOT / settings['path']
        if sha256(path) != settings['sha256']:
            raise ValueError(f'Frozen split checksum mismatch: {name}')
        frame = pd.read_parquet(path)
        required = params['phase2_gx']['non_null_columns']
        mapped = frame['score_avg'].map(lambda score: compute_quality_label(score, data['label_thresholds']))
        if frame[required].isna().any().any() or (frame[label] != mapped).any():
            raise ValueError(f'Split schema or labels changed: {name}')
        groups[name] = set(frame[group])
        frames[name] = frame
        LOGGER.info(
            '%s rows=%d groups=%d support=%s', name, len(frame), len(groups[name]),
            frame[label].value_counts().reindex(classes, fill_value=0).tolist(),
        )
    if any(left & right for left, right in combinations(groups.values(), 2)):
        raise ValueError('Question groups overlap between splits')

    source = ROOT / params['phase2_validation']['source_root']
    lock = yaml.safe_load((ROOT / 'dvc.lock').read_text(encoding='utf-8'))
    for artifact in lock['stages']['prepare_dataset']['outs']:
        path = source / artifact['path']
        with path.open('rb') as handle:
            digest = hashlib.file_digest(handle, artifact['hash']).hexdigest()
        if digest != artifact[artifact['hash']] and artifact['path'] == data['raw_data_csv_path']:
            normalized = path.read_bytes().replace(b'\r\n', b'\n')
            digest = hashlib.new(artifact['hash'], normalized).hexdigest()
            if digest == artifact[artifact['hash']]:
                LOGGER.info('Raw CSV matches the DVC fingerprint after CRLF-to-LF normalization')
        if digest != artifact[artifact['hash']]:
            raise ValueError('Raw dataset export differs from the DVC lock')
    raw = pd.read_parquet(source / data['raw_data_path'])
    expected_columns = {group, *data['text_columns'].values(), label, 'score_grader1', 'score_grader2', 'score_avg'}
    if set(raw.columns) != expected_columns or raw.isna().any().any():
        raise ValueError('Raw dataset schema changed')
    mapped = raw['score_avg'].map(lambda score: compute_quality_label(score, data['label_thresholds']))
    if (raw[label] != mapped).any():
        raise ValueError('Raw human-score mapping changed')
    if set(raw[group]) != set.union(*groups.values()) or len(raw) != sum(map(len, frames.values())):
        raise ValueError('Frozen splits do not cover the raw dataset counts and question groups')
    LOGGER.info('Raw exports verified; rows=%d groups=%d', len(raw), raw[group].nunique())

    validation = frames['validation']
    records = validation[predictor.preprocessing['required_columns']].to_dict(orient='records')
    truth = validation[label].to_numpy()
    predictions = np.array([item['class_id'] for item in predictor.predict_batch(records)])
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, predictions, labels=classes, zero_division=0,
    )
    LOGGER.info('Validation metrics %s', json.dumps({
        'accuracy': accuracy_score(truth, predictions),
        'macro_f1': f1_score(truth, predictions, labels=classes, average='macro'),
        'weighted_f1': f1_score(truth, predictions, average='weighted'),
        'balanced_accuracy': balanced_accuracy_score(truth, predictions),
        'precision': precision.tolist(), 'recall': recall.tolist(), 'f1': f1.tolist(),
        'confusion': confusion_matrix(truth, predictions, labels=classes).tolist(),
    }))

    clean = pd.DataFrame([clean_record(record, predictor.preprocessing) for record in records])
    features = predictor.pipeline.transform(clean[predictor.preprocessing['predictive_columns']])
    names = predictor.pipeline.get_feature_names_out()
    (cosine_index,) = (index for index, name in enumerate(names) if name.endswith('candidate_reference_cosine_sim'))
    similarity = features[:, cosine_index].toarray().ravel()
    words = clean[data['text_columns']['candidate_answer']].str.split().str.len().to_numpy()
    quartiles = [.25, .5, .75]
    for class_id in classes:
        mask = truth == class_id
        LOGGER.info(
            'Class %s words quartiles=%s lexical cosine quartiles=%s',
            data['target_classes'][class_id], np.quantile(words[mask], quartiles).tolist(),
            np.quantile(similarity[mask], quartiles).round(4).tolist(),
        )
    good = next(class_id for class_id in classes if data['target_classes'][class_id] == 'Good')
    for neighbor in classes:
        if abs(neighbor - good) != 1:
            continue
        indices = np.flatnonzero((truth == good) & (predictions == neighbor))
        if indices.size:
            index = indices[np.argsort(similarity[indices], kind='stable')[indices.size // 2]]
            row = validation.iloc[index]
            LOGGER.info(
                'Representative Good -> %s: words=%d lexical cosine=%.4f score_avg=%.2f grader gap=%.2f',
                predictor.labels[neighbor], words[index], similarity[index], row['score_avg'],
                abs(row['score_grader1'] - row['score_grader2']),
            )


if __name__ == '__main__':
    main()
