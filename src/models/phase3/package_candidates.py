"""Build and verify local experimental bundles from frozen evidence."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.models.phase3.candidate_bundle import CandidatePredictor
from src.models.phase3.encoder_assets import RECEIPT, verify_encoder
from src.models.phase3.evaluate_frozen import read
from src.models.phase3.train_candidates import load_partition
from src.utils.phase2_common import ROOT, load_params, output_path, sha256, write_json

LOGGER = logging.getLogger(__name__)
SOURCES = ['src/models/phase3/candidate_bundle.py', 'src/models/phase3/semantic_features.py', 'src/inference/predict.py']


def main() -> None:
    """Retain each candidate with its own approved provenance and experimental status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    args = parser.parse_args()
    params = load_params()
    logging.basicConfig(level=params['base']['log_level'])
    settings = params['phase3_training']
    root = output_path(ROOT, settings['output_root'])
    directory = output_path(root / settings['runs_directory'], args.run)
    frozen = read(directory / 'frozen-evidence.json')
    checks = read(directory / 'frozen-checks.json')
    test = read(directory / 'reused-test-results.json')
    selection = read(directory / 'selection.json')
    if sha256(directory / 'selection.json') != frozen['selection_sha256'] or test['selection_sha256'] != frozen['selection_sha256']:
        raise ValueError('Candidate selection identity changed')
    for file in SOURCES:
        if file in checks['source_sha256'] and sha256(ROOT / file) != checks['source_sha256'][file]:
            raise ValueError('Frozen feature source changed')
    train, identity = load_partition(params, 'train')
    if identity != selection['train_sha256']:
        raise ValueError('Frozen train partition changed')
    sample = train.groupby(params['data']['target_column']).head(params['phase2_confirmation']['compatibility_sample_per_class'])
    preprocess = params['phase2_final']['preprocessing']
    records = sample[preprocess['required_columns']].to_dict('records')
    base_requirements = (ROOT / 'requirements-inference.txt').read_text().splitlines()
    dependencies = dict(line.split('==') for line in base_requirements if '==' in line)
    for package in ('torch', 'sentence-transformers', 'transformers', 'huggingface-hub', 'safetensors'):
        dependencies[package] = next(value for name, value in selection['dependencies'].items() if name.lower().replace('_', '-') == package)
    for item, configuration in zip(frozen['candidates'], ('P3-C1', 'P3-C2'), strict=True):
        version = item['version']
        folder = directory / version
        bundle = folder / params['phase2_final']['bundle_directory']
        estimator = folder / 'candidate.joblib'
        encoder = item['recipe']['encoder']
        spec = settings['encoders'][encoder]
        origin = root / settings['encoders_directory'] / encoder
        receipt = verify_encoder(origin, spec)
        if (sha256(estimator) != item['candidate_sha256']
                or sha256(origin / RECEIPT) != checks['checks'][version]['encoder_receipt_sha256']):
            raise ValueError('Frozen candidate payload changed')
        filename = params['phase2_final']['bundle_manifest_filename']
        previous_receipt = folder / 'bundle-verification.json'
        prior_digest = read(previous_receipt)['manifest_sha256'] if bundle.exists() else None
        if not bundle.exists():
            bundle.mkdir()
            shutil.copyfile(estimator, bundle / estimator.name)
            for name in [*receipt['files'], RECEIPT]:
                target = bundle / 'encoder' / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(origin / name, target)
            for name in SOURCES:
                target = bundle / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, target)
            write_json(bundle / 'evaluation.json', {
                'validation': item['validation'], 'reused_test': test['models'][version],
                'validation_sha256': frozen['validation_sha256'], 'test_sha256': test['test_sha256'],
                'acceptance': item['eligibility'], 'warm_p95_ms': item['warm_p95_ms'],
                'selection_sha256': frozen['selection_sha256'],
            })
            (bundle / 'requirements-inference.txt').write_text(''.join(f'{name}=={release}\n' for name, release in dependencies.items()), encoding='utf-8')
            (bundle / params['phase2_final']['model_card_filename']).write_text(
                f'# {configuration} {version}\n\nExperimental candidate. Not approved for production. '
                'For educational feedback only. Not validated for automated hiring. '
                'Validation Good precision and F1 did not meet the approved floors. '
                'The test partition is a reused historical benchmark.\n',
                encoding='utf-8',
            )
            manifest = {
                'bundle_version': version, 'selected_configuration': configuration, 'approval_status': 'candidate',
                'algorithm': 'LogisticRegression', 'recipe': selection['versions'][version],
                'feature_version': settings['feature_version'], 'feature_configuration': settings,
                'labels': params['data']['target_classes'], 'preprocessing': preprocess,
                'estimator': estimator.name, 'encoder_directory': 'encoder', 'encoder': spec,
                'registry_artifact': None, 'runtime_dependencies': dependencies, 'compatibility_sources': SOURCES,
                'files_sha256': {file.relative_to(bundle).as_posix(): sha256(file) for file in sorted(bundle.rglob('*')) if file.is_file()},
            }
            write_json(bundle / filename, manifest)
        manifest_path = bundle / filename
        digest = sha256(manifest_path)
        if prior_digest is not None and digest != prior_digest:
            raise ValueError('Existing verified package manifest changed')
        predictor = CandidatePredictor(bundle, filename, digest, version, configuration)
        if predictor.manifest['files_sha256'][estimator.name] != item['candidate_sha256']:
            raise ValueError('Packaged estimator differs from the frozen artifact')
        predictions = predictor.predict_batch(records)
        if predictions != predictor.predict_batch(records) or predictions != [predictor.predict_one(record) for record in records]:
            raise ValueError('Packaged offline single and batch predictions diverged')
        result = {'version': version, 'manifest_sha256': digest,
                  'size_bytes': sum(file.stat().st_size for file in bundle.rglob('*') if file.is_file()),
                  'offline_probe_rows': len(records), 'approval_status': 'candidate'}
        write_json(folder / 'bundle-verification.json', result)
        LOGGER.info('Verified package %s', json.dumps(result))


if __name__ == '__main__':
    main()
