"""Fit the archived mean-only head on the historical mean-pooled 650M representation."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
HEADS = HERE.parent
ROOT = HEADS.parents[1]
sys.path[:0] = [str(HEADS), str(ROOT / 'BiB_revision_20261209/Neural')]
import run_neural as neural
from fit_heads import setup, lock as original_lock
from score_heads import read_job_grid, metrics, pair_intervals

DATA = neural.DATA
SEEDS = (42, 43, 44)
HIST = ROOT / 'DepPLM-paper/docs/revision_v5/diagnostic_lock_t33.json'
S21 = ROOT / 'BiB_revision_20261209/Neural/run/oof_predictions.npz'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def inputs():
    source = json.loads(HIST.read_text())['locked_assets']['protein_representation']
    assert source['repository'] == 'facebook/esm2_t33_650M_UR50D'
    assert source['pooling'] == 'legacy_mean_pooling_not_residue_chunked'
    assert source['model_revision'] == 'not_recorded_legacy_artifact'
    study = ROOT / 'DepPLM-paper'
    for key in ('embedding','names','manifest'):
        assert sha(study / source[key+'_path']) == source[key+'_sha256']
    manifest = json.loads((study/source['manifest_path']).read_text())
    assert manifest['input']['fasta']['sha256'] == sha(DATA/'gene_seqs.fa')
    assert manifest['pooling'] == source['pooling'] and manifest['repository'] == source['repository']
    assert original_lock() == json.loads((HEADS/'inputs.json').read_text())
    return source


def fit():
    import torch
    source = inputs()
    record = {
        'protocol':sha(HERE/'PROTOCOL.md'), 'script':sha(Path(__file__)),
        'prior_study_inputs':sha(HEADS/'inputs.json'), 'historical_record':sha(HIST),
        'comparison_predictions':sha(S21), 'protein_representation':source,
    }
    f = HERE/'lock.json'
    if not f.exists():
        with f.open('x', encoding='utf8') as out:
            json.dump(record,out,indent=2)
    assert json.loads(f.read_text()) == record
    c, folds, target = setup()
    names = (DATA/'esm2_t33_650M.names.txt').read_text().splitlines()
    assert names == (DATA/'genes.txt').read_text().splitlines() and len(set(names)) == 17768
    np.testing.assert_array_equal(np.asarray(names)[c.retained],c.genes)
    x = np.load(DATA/'esm2_t33_650M.npy',mmap_mode='r')
    assert x.shape==(17768,1280) and np.isfinite(x).all()
    c.embeddings = neural._unit_embeddings(x[c.retained],'legacy ESM-2 650M').astype(np.float32)
    for t in SEEDS:
        for s in SEEDS:
            for outer in range(5):
                neural.fold_job(c,s,t,outer,HERE,sha(f),torch)
    cube = read_job_grid(HERE/'jobs',folds[0],c.genes,sha(f))
    with np.load(S21) as ref:
        for key,value in [('gene', c.genes),('fold',folds[0]),('component',c.components),
                          ('target',target),('split_seed',SEEDS),('training_seed',SEEDS)]:
            np.testing.assert_array_equal(value,ref[key])
        comparator=ref['prott5_decomp_mean_only']
        train_ref=ref['reference']
    assert comparator.shape==cube.shape==(3,3,len(target)) and np.isfinite(comparator).all()
    preds=np.column_stack([cube.mean(axis=(0,1)), comparator.mean(axis=(0,1))])
    basis=train_ref.mean(axis=0)
    pnames=('legacy_esm2_650m_mlp','prott5_mlp')
    boot=pair_intervals((preds-target[:,None])[None,:,:]**2, ((basis-target)**2)[None,:], c.components)
    rows={name:metrics(target,preds[:,i],basis) for i,name in enumerate(pnames)}
    split_rows=[]
    for i,s in enumerate(SEEDS):
        for j,t in enumerate(SEEDS):
            split_rows.append({'split':s,'training_seed':t, **{
                method:metrics(target,arr[i,j],train_ref[i]) for method,arr in zip(pnames,(cube,comparator))}})
    delta=rows[pnames[1]]['r2']-rows[pnames[0]]['r2']
    interval=np.quantile(boot[:,0,1]-boot[:,0,0],[0.025,0.975]).tolist()
    np.savez_compressed(HERE/'oof_predictions.npz',gene=c.genes,component=c.components,target=target,
                        reference=train_ref,fold=folds[0],split_seed=SEEDS,training_seed=SEEDS,
                        esm650_legacy=cube,prott5=comparator)
    out={'n_genes':len(target),'n_components':int(np.unique(c.components).size),'n_fits':45,
         'n_cells':len(c.cell_ids),'consensus':rows,'delta_prott5_minus_esm650':delta,
         'paired_component_ci':interval,'draws':5000,'bootstrap_seed':260206,'by_seed':split_rows,
         'prediction_file_sha256':sha(HERE/'oof_predictions.npz'),'lock_sha256':sha(f)}
    neural.atomic_write_json(HERE/'scores.json',out)
    print(json.dumps(out,indent=2),flush=True)


if __name__=='__main__':
    fit()
