"""Run the archived weighted-neighbour grid on the recovered ESM-2 vectors."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent))
from simple_bounded import fit
from score_baselines import metrics, pair_intervals


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def main(embedding, design, out):
    names_file = embedding.with_suffix('.names.txt')
    for path, expected in [(embedding, 'adc4df757c00b97cf09f65dee39918a6d7b30d8a84adff50782958090637f717'),
                           (names_file, '0ec8b13f99cafd082da85f6fe0e086076d26bbc99878395caad9cf5a43128398'),
                           (design, 'd272ea69899e937689814f69632adad8efb3c5127a6aaab48385875460a4701b')]:
        if digest(path) != expected:
            raise ValueError(f'Input digest mismatch for {path.name}')
    with np.load(design, allow_pickle=False) as source:
        base = {k:source[k] for k in ('gene', 'component', 'target', 'fold', 'reference', 'split', 'scheme')}
    names = np.asarray(names_file.read_text().splitlines())
    keep = np.isin(names, base['gene'])
    np.testing.assert_array_equal(names[keep], base['gene'])
    np.testing.assert_array_equal(base['scheme'], ['component', 'random'])
    np.testing.assert_array_equal(base['split'], [42, 43, 44])
    raw = np.load(embedding, mmap_mode='r', allow_pickle=False)
    np.testing.assert_equal(raw.shape, (17768, 1280))
    x = raw[keep].astype(np.float64)
    np.testing.assert_equal(x.shape, (17765, 1280))
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.min(norms) <= 0:
        raise ValueError('Nonfinite or zero embedding norm')
    for split in base['fold'][0]:
        for outer in range(5):
            held = split == outer
            if np.intersect1d(base['component'][held], base['component'][~held]).size:
                raise ValueError('A sequence component crosses an outer split')
    pred, jobs = fit('knn', x / norms, base['target'], base['fold'])
    np.testing.assert_equal(len(jobs), 30)
    forecast, reference = pred.mean(axis=1), base['reference'].mean(axis=1)
    target = base['target']
    boot = pair_intervals(((forecast - target) ** 2)[:, :, None], (reference - target) ** 2, base['component'])
    scores = {name:metrics(target, forecast[i], reference[i]) for i, name in enumerate(base['scheme'])}
    scores['delta_r2'] = scores['random']['r2'] - scores['component']['r2']
    scores['paired_ci'] = np.quantile(boot[:,1,0] - boot[:,0,0], [0.025, 0.975]).tolist()
    archive = out / 'oof_predictions.npz'
    np.savez_compressed(archive, **base, prediction=pred[:,:,:,None], method=['esm2_650m_weighted_knn'])
    scores['prediction_sha256'] = digest(archive)
    scores['protocol_sha256'] = digest(HERE / 'PROTOCOL.md')
    (out/'selection.json').write_text(json.dumps(jobs, indent=2), encoding='utf8')
    (out/'scores.json').write_text(json.dumps(scores, indent=2), encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('embedding', type=Path)
    parser.add_argument('design', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    main(args.embedding, args.design, args.output)
