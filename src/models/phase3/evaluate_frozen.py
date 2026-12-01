"""Score the three frozen models once on the approved reused benchmark."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.api.model_runtime import load_predictor
from src.models.phase3.semantic_features import clean_inputs, semantic_blocks
from src.models.phase3.train_candidates import TrainingRun, fingerprint, scores
from src.models.retrieve_model import verify_bundle
from src.utils.phase2_common import ROOT, load_params, output_path, sha256, write_json

LOGGER = logging.getLogger(__name__)


def read(path: Path) -> Any:
    """Read local experiment evidence."""
    return json.loads(path.read_text(encoding='utf-8'))


def evaluate(directory: Path, params: dict[str, Any]) -> None:
    """Verify identities before opening the approved data and persist aggregate evidence."""
    frozen = read(directory / 'frozen-evidence.json')
    checks = read(directory / 'frozen-checks.json')
    selection_path = directory / 'selection.json'
    selection = read(selection_path)
    if (sha256(selection_path) != frozen['selection_sha256']
            or sha256(directory / 'cv-results.json') != selection['cv_results_sha256']
            or fingerprint(params['phase3_training']) != frozen['settings_fingerprint']):
        raise ValueError('Frozen selection provenance changed')
    for file, expected in checks['source_sha256'].items():
        if sha256(output_path(ROOT, file)) != expected:
            raise ValueError(f'Frozen source changed: {file}')

    api = params['phase2_api']
    bundle = ROOT / api['bundle_path']
    verify_bundle(bundle, params['phase2_retrieval'])
    b0 = load_predictor(bundle, api['manifest_filename'], api['expected_manifest_sha256'],
                        api['expected_model_version'], api['expected_configuration'])
    run = TrainingRun(params, directory)
    loaded = {}
    for item in frozen['candidates']:
        version, recipe = item['version'], item['recipe']
        path = directory / version / 'candidate.joblib'
        if (recipe != selection['versions'][version]
                or sha256(path) != item['candidate_sha256']
                or checks['checks'][version]['candidate_sha256'] != item['candidate_sha256']):
            raise ValueError('Frozen candidate identity changed')
        encoder = run.encoder(recipe['encoder'])
        receipt = output_path(run.root, run.settings['encoders_directory']) / recipe['encoder'] / 'asset-receipt.json'
        if sha256(receipt) != checks['checks'][version]['encoder_receipt_sha256']:
            raise ValueError('Frozen encoder identity changed')
        payload = joblib.load(path)
        from dataclasses import asdict
        if (asdict(payload['features'].recipe) != recipe or payload['preprocessing'] != run.preprocess
                or payload['features'].settings != run.settings
                or payload['estimator'].classes_.tolist() != sorted(run.mapping)):
            raise ValueError('Frozen feature pipeline or class order changed')
        loaded[version] = (payload, encoder)
    if set(loaded) != {'2.0.0', '3.0.0'}:
        raise ValueError('Frozen candidate set differs from the approved set')

    # Reserve the attempt before accessing the partition. Never restart it silently.
    with (directory / 'reused-test-attempt.json').open('x', encoding='utf-8') as handle:
        json.dump({'selection_sha256': frozen['selection_sha256'], 'status': 'started'}, handle)
    entry = params['phase2_gx']['inputs']['test']
    path = ROOT / entry['path']
    if sha256(path) != entry['sha256']:
        raise ValueError('Historical test partition checksum changed')
    frame = pd.read_parquet(path)
    raw = frame[run.columns].to_dict('records')
    actual = frame[params['data']['target_column']].to_numpy()
    results = {'1.0.0': scores(actual, np.asarray([row['class_id'] for row in b0.predict_batch(raw)]), run.mapping)}
    write_json(directory / 'reused-test-progress.json', results)
    for version, (payload, encoder) in loaded.items():
        features = payload['features']
        records = clean_inputs(raw, payload['preprocessing'])
        blocks = semantic_blocks(records, encoder, features.settings, use_question=features.recipe.question)
        results[version] = scores(actual, payload['estimator'].predict(features.transform(records, blocks)), run.mapping)
        write_json(directory / 'reused-test-progress.json', results)
    write_json(directory / 'reused-test-results.json', {
        'benchmark': 'reused historical benchmark', 'test_sha256': entry['sha256'],
        'selection_sha256': frozen['selection_sha256'], 'models': results,
    })
    LOGGER.info('Completed single descriptive benchmark scoring for %s', ', '.join(results))


def main() -> None:
    """Run the explicitly authorized final evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    parser.add_argument('--approved-reused-benchmark', action='store_true', required=True)
    args = parser.parse_args()
    params = load_params()
    logging.basicConfig(level=params['base']['log_level'])
    settings = params['phase3_training']
    directory = output_path(output_path(ROOT, settings['output_root']) / settings['runs_directory'], args.run)
    torch.set_num_threads(settings['threads'])
    with threadpool_limits(limits=settings['threads']):
        evaluate(directory, params)


if __name__ == '__main__':
    main()
