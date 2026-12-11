"""Verify the matched ESM-2 and ProtT5 neural scores using Python and NumPy.

Run `python replay.py` beside oof_predictions.npz, lock.json and scores.json.
Pass `--export-seeds FILE` to write the nine split-by-training-seed pairs as CSV.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


METHODS = {'legacy_esm2_650m_mlp': 'esm650_legacy', 'prott5_mlp': 'prott5'}
SEEDS = (42, 43, 44)


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def summarize(target, forecast, training_mean):
    mse = np.mean((forecast - target) ** 2)
    return {'n': len(target), 'r2': 1 - mse / np.mean((training_mean - target) ** 2),
            'pearson': np.corrcoef(forecast, target)[0, 1], 'mse': mse}


def check_scores(actual, reported):
    for field, numeric in actual.items():
        np.testing.assert_allclose(numeric, reported[field], atol=1e-12, rtol=0, err_msg=field)


def paired_interval(target, legacy, prott5, reference, components):
    # Training-reference SST for the drawn genes is common to both forecasts.
    groups, ix = np.unique(components, return_inverse=True)
    loss_diff = (target - legacy) ** 2 - (target - prott5) ** 2
    sums = np.bincount(ix, weights=loss_diff)
    sst = np.bincount(ix, weights=(target - reference) ** 2)
    draws = np.empty(5000)
    rng = np.random.default_rng(260206)
    for start in range(0, len(draws), 20):
        stop = min(start + 20, len(draws))
        sample = rng.integers(len(groups), size=(stop - start, len(groups)))
        draws[start:stop] = sums[sample].sum(axis=1) / sst[sample].sum(axis=1)
    return np.quantile(draws, [0.025, 0.975])


def replay(directory, csv_path=None):
    record = json.loads((directory / 'scores.json').read_text(encoding='utf8'))
    archive = directory / 'oof_predictions.npz'
    if digest(archive) != record['prediction_file_sha256'] or digest(directory/'lock.json') != record['lock_sha256']:
        raise ValueError('Prediction or lock digest differs from the score record')
    with np.load(archive, allow_pickle=False) as data:
        target, component = data['target'], data['component']
        reference, fold = data['reference'], data['fold']
        np.testing.assert_array_equal(data['split_seed'], SEEDS)
        np.testing.assert_array_equal(data['training_seed'], SEEDS)
        np.testing.assert_equal(len(target), record['n_genes'])
        np.testing.assert_equal(np.unique(data['gene']).size, len(target))
        np.testing.assert_equal(np.unique(component).size, record['n_components'])
        np.testing.assert_equal((record['draws'], record['bootstrap_seed']), (5000, 260206))
        np.testing.assert_equal((record['n_fits'], record['n_genes'], record['n_cells']), (45, 17765, 1103))
        for i, split_fold in enumerate(fold):
            np.testing.assert_array_equal(np.unique(split_fold), np.arange(5))
            for outer in range(5):
                held = split_fold == outer
                if np.intersect1d(component[held], component[~held]).size:
                    raise ValueError('A sequence component occurs on both sides of the outer split')
                np.testing.assert_allclose(reference[i, held], target[~held].mean(), atol=1e-13, rtol=0)
        pairs = {(item['split'], item['training_seed']):item for item in record['by_seed']}
        np.testing.assert_equal(len(pairs), 9)
        rows, predictions, consensus = [], {}, {}
        for method, key in METHODS.items():
            pred = data[key]
            np.testing.assert_equal(pred.shape, (3, 3, len(target)))
            if not np.isfinite(pred).all():
                raise ValueError(f'Nonfinite forecast in {method}')
            predictions[method] = pred.mean(axis=(0, 1))
            consensus[method] = summarize(target, predictions[method], reference.mean(axis=0))
            check_scores(consensus[method], record['consensus'][method])
            for i, split in enumerate(SEEDS):
                for j, training in enumerate(SEEDS):
                    metrics = summarize(target, pred[i, j], reference[i])
                    check_scores(metrics, pairs[split, training][method])
                    rows.append(dict(split_seed=split, training_seed=training, method=method, **metrics))
        esm, prot = METHODS
        difference = consensus[prot]['r2'] - consensus[esm]['r2']
        interval = paired_interval(target, predictions[esm], predictions[prot], reference.mean(axis=0), component)
        np.testing.assert_allclose(difference, record['delta_prott5_minus_esm650'], atol=1e-12, rtol=0)
        np.testing.assert_allclose(interval, record['paired_component_ci'], atol=1e-12, rtol=0)
    if csv_path is not None:
        with csv_path.open('w', newline='', encoding='utf8') as out:
            writer = csv.DictWriter(out, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(sorted(rows, key=lambda row: (row['split_seed'], row['training_seed'], row['method'])))
    print(json.dumps(dict(consensus=consensus, delta_r2=difference, ci95=interval.tolist()), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', nargs='?', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--export-seeds', type=Path)
    args = parser.parse_args()
    replay(args.directory, args.export_seeds)
