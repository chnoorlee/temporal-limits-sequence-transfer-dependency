"""Score the completed 45-fold matched residue-chunked ESM-2 and ProtT5 heads."""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
HEADS = HERE.parent
sys.path.insert(0, str(HEADS))
from fit_heads import EMB650_SHA, S21, SEEDS, digest, neural
from score_heads import read_job_grid, metrics, pair_intervals


def main():
    input_lock = HEADS/'inputs.json'
    source = HEADS/'cache/recovered/esm2_t33_650M_residue_chunked.npy'
    names_file = source.with_suffix('.names.txt')
    meta = json.loads(source.with_suffix('.manifest.json').read_text(encoding='utf8'))
    if digest(source) != EMB650_SHA or meta['outputs']['embeddings']['sha256'] != EMB650_SHA:
        raise ValueError('Recovered ESM-2 matrix differs from the registered matrix')
    if digest(names_file) != meta['outputs']['names']['sha256']:
        raise ValueError('Embedding row names differ from the extraction manifest')
    study = json.loads(input_lock.read_text(encoding='utf8'))
    if digest(S21) != study[S21.relative_to(HEADS.parents[1]).as_posix()]:
        raise ValueError('Comparison forecast differs from locked S21 archive')
    with np.load(S21, allow_pickle=False) as ref:
        data = {k:ref[k] for k in ('gene', 'component', 'target', 'fold', 'reference', 'split_seed', 'training_seed')}
        prott5 = ref['prott5_decomp_mean_only']
    full_roster = np.asarray(names_file.read_text(encoding='utf8').splitlines())
    np.testing.assert_array_equal(full_roster[np.isin(full_roster, data['gene'])], data['gene'])
    np.testing.assert_array_equal(data['split_seed'], SEEDS)
    np.testing.assert_array_equal(data['training_seed'], SEEDS)
    for split in SEEDS:
        for training in SEEDS:
            for outer in range(5):
                path = HERE/f'ss{split}-ts{training}-of{outer}'/'receipt.json'
                receipt = json.loads(path.read_text(encoding='utf8'))
                if receipt['model'] != 'esm650' or receipt['scheme'] != 'component':
                    raise ValueError(f'Unexpected representation or partition in {path.parent.name}')
    esm650 = read_job_grid(HERE, data['fold'], data['gene'], digest(input_lock))
    np.testing.assert_equal(esm650.shape, prott5.shape)
    np.testing.assert_equal(esm650.shape, (3, 3, 17765))
    target, reference = data['target'], data['reference']
    cube = {'esm2_650m_mlp':esm650, 'prott5_mlp':prott5}
    averaged = np.column_stack([a.mean(axis=(0,1)) for a in cube.values()])
    basis = reference.mean(axis=0)
    consensus = {m:metrics(target, averaged[:,j], basis) for j,m in enumerate(cube)}
    scores_by_seed = [{'split':s, 'training_seed':t, **{
        name:metrics(target, values[i,j], reference[i]) for name, values in cube.items()}}
        for i,s in enumerate(SEEDS) for j,t in enumerate(SEEDS)]
    bootstrap = pair_intervals(((averaged-target[:,None])**2)[None,:,:], ((basis-target)**2)[None,:], data['component'])
    interval = np.quantile(bootstrap[:,0,1] - bootstrap[:,0,0], [0.025, 0.975]).tolist()
    archive = HERE/'oof_predictions.npz'
    np.savez_compressed(archive, **data, esm650=esm650, prott5=prott5)
    scores = dict(representation='archived residue-chunked', n_genes=len(target), n_fits=45,
        n_components=int(np.unique(data['component']).size), n_cells=len((neural.DATA/'cell_lines.txt').read_text().splitlines()),
        draws=5000, bootstrap_seed=260206, by_seed=scores_by_seed, consensus=consensus,
        delta_prott5_minus_esm650=consensus['prott5_mlp']['r2']-consensus['esm2_650m_mlp']['r2'],
        paired_component_ci=interval, prediction_file_sha256=digest(archive), lock_sha256=digest(input_lock),
        original_embedding_sha256=EMB650_SHA, recovered_embedding_sha256=digest(source))
    neural.atomic_write_json(HERE/'scores.json', scores)


if __name__ == '__main__':
    main()
