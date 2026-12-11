"""Replay the two ESM-2 650M cosine-neighbour designs and paired difference."""
import hashlib
import json
from pathlib import Path

import numpy as np


def main(directory):
    scores = json.loads((directory/'scores.json').read_text(encoding='utf8'))
    path = directory/'oof_predictions.npz'
    with path.open('rb') as file:
        if hashlib.file_digest(file, 'sha256').hexdigest() != scores['prediction_sha256']:
            raise ValueError('Prediction digest differs from the score record')
    with np.load(path, allow_pickle=False) as a:
        target, groups = a['target'], a['component']
        np.testing.assert_array_equal(a['scheme'], ['component', 'random'])
        np.testing.assert_array_equal(a['split'], [42, 43, 44])
        np.testing.assert_array_equal(a['method'], ['esm2_650m_weighted_knn'])
        np.testing.assert_equal(len(target), 17765)
        np.testing.assert_equal(np.unique(a['gene']).size, len(target))
        np.testing.assert_equal(a['prediction'].shape, (2, 3, len(target), 1))
        for design, folds in enumerate(a['fold']):
            for i, fold in enumerate(folds):
                np.testing.assert_array_equal(np.unique(fold), np.arange(5))
                for j in range(5):
                    held = fold == j
                    if design == 0 and np.intersect1d(groups[held], groups[~held]).size:
                        raise ValueError('A component crosses a grouped outer fold')
                    np.testing.assert_allclose(a['reference'][design, i, held], target[~held].mean(), atol=1e-13, rtol=0)
        forecast = a['prediction'].mean(axis=1)[:, :, 0]
        loss = (forecast - target) ** 2
        denom = (a['reference'].mean(axis=1) - target) ** 2
        r2 = 1 - loss.mean(axis=1) / denom.mean(axis=1)
        for d, name in enumerate(a['scheme']):
            expected = scores[name]
            np.testing.assert_allclose([r2[d], loss[d].mean(), np.corrcoef(target, forecast[d])[0,1]],
                                       [expected['r2'], expected['mse'], expected['pearson']], atol=1e-12, rtol=0)
        np.testing.assert_allclose(r2[1]-r2[0], scores['delta_r2'], atol=1e-12, rtol=0)
        components, ix = np.unique(groups, return_inverse=True)
        totals = np.stack([np.bincount(ix, weights=row) for row in (*loss, *denom)], axis=1)
        rng = np.random.default_rng(260206)
        draws = np.empty(5000)
        for start in range(0, len(draws), 20):
            sample = rng.integers(len(components), size=(20, len(components)))
            rss_a, rss_b, sst_a, sst_b = totals[sample].sum(axis=1).T
            draws[start:start+20] = rss_a/sst_a - rss_b/sst_b
        np.testing.assert_allclose(np.quantile(draws, [.025,.975]), scores['paired_ci'], atol=1e-12, rtol=0)
    print(json.dumps(scores, indent=2))


if __name__ == '__main__':
    main(Path(__file__).resolve().parent)
