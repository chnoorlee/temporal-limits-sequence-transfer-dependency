"""Fit matched retrospective benchmark extensions using archived fold assignments and fitters."""
import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / "BiB_revision_20261206/Evidence/supplemental_baselines"
HOLDOUT = ROOT / "BiB_revision_20261209/Neural"
sys.path[:0] = [str(HOLDOUT), str(BASE)]
import run_neural as neural
import run_baselines as baseline
import run_family_inductive_experiment as experiment
from family_inductive import gene_mean_metrics

SCHEMES = ("component", "random")
SEEDS = (42, 43, 44)
TABLE1 = BASE / "run_02/predictions.npz"
S21 = HOLDOUT / "run/oof_predictions.npz"
S18 = neural.RIDGE
EMB650 = neural.DATA / "esm2_t33_650M_residue_chunked.npy"
EMB650_SHA = "adc4df757c00b97cf09f65dee39918a6d7b30d8a84adff50782958090637f717"

def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()

def lock():
    paths = [HERE/"PROTOCOL.md", HERE/"fit_heads.py", TABLE1, S21, S18, neural.MATCH,
             HOLDOUT/"run_neural.py", BASE/"run_baselines.py", BASE/"score_baselines.py",
             neural.DATA/"gene_effect.npy", neural.DATA/"genes.txt", neural.FOLDS,
             neural.DATA/"cell_lines.txt", neural.DATA/"lineages.txt"]
    paths.extend(neural.PAPER/"code"/name for name in ["family_inductive.py","family_holdout.py",
                   "models.py","corrected_protocol.py","run_family_inductive_experiment.py",
                   "run_family_holdout_experiment.py","run_corrected_experiments.py","embedding_provenance.py"])
    return {p.relative_to(ROOT).as_posix():digest(p) for p in paths}

def setup():
    c = neural.load_cohort()
    with np.load(TABLE1) as data, np.load(S21) as prior:
        np.testing.assert_array_equal(data["gene"][c.retained], c.genes)
        np.testing.assert_array_equal(data["scheme"], SCHEMES)
        np.testing.assert_array_equal(data["seed"], SEEDS)
        folds=data["fold"][:,:,c.retained]
        np.testing.assert_array_equal(folds[0], c.folds)
        y=neural.gene_mean_targets(c.outcome, c.retained)
        np.testing.assert_array_equal(y, prior["target"])
        np.testing.assert_array_equal(y, data["target"][c.retained])
    return c, folds, y

def simple(c, folds, y):
    with np.load(neural.MATCH) as data:
        raw=data["matrix"]
    features=experiment._unit_embeddings(raw,"ProtT5")
    pred=np.full((*folds.shape,2),np.nan)
    ref=np.full(folds.shape,np.nan)
    traces=[]
    for s,scheme in enumerate(SCHEMES):
        for i,split in enumerate(SEEDS):
            for f in range(5):
                ti,vi,tr,te=baseline.partitions(folds[s,i],f)
                inner=experiment._sequence_prediction_grid(raw[ti],y[ti],raw[vi],
                    uniform_neighbors=baseline.UNIFORM,weighted_neighbors=baseline.NEIGHBORS,
                    temperatures=baseline.TEMPERATURES,ridge_alphas=(1.,))
                args=(y[vi],y[ti].mean(),gene_mean_metrics,experiment._selection_key)
                knn,ktrace=baseline.select(inner["weighted_knn"],baseline.knn_config,*args)
                ridge,rtrace=baseline.select(baseline.ridge_predictions(features,y,ti,vi,baseline.ALPHAS),
                                             baseline.ridge_config,*args)
                traces.append(dict(scheme=scheme,split=split,fold=f,ridge=rtrace,knn=ktrace))
                test=experiment._sequence_prediction_grid(raw[tr],y[tr],raw[te],
                     uniform_neighbors=(knn[0],),weighted_neighbors=(knn[0],),
                     temperatures=(knn[1],),ridge_alphas=(1.,))
                pred[s,i,te,0]=baseline.ridge_predictions(features,y,tr,te,(ridge,))[ridge]
                pred[s,i,te,1]=test["weighted_knn"][knn]
                ref[s,i,te]=y[tr].mean()
                print(scheme,split,f,flush=True)
    assert np.isfinite(pred).all() and np.isfinite(ref).all()
    with np.load(S18) as a:
        np.testing.assert_allclose(pred[0,:,:,0],a["prediction"][:,:,list(a['method']).index('prott5_ridge')],rtol=0,atol=1e-8)
        np.testing.assert_allclose(ref[0],a['reference'],rtol=0,atol=1e-13)
    np.savez_compressed(HERE/"simple_oof.npz",gene=c.genes,component=c.components,split=SEEDS,
                        scheme=SCHEMES,fold=folds,reference=ref,prediction=pred,target=y,
                        method=["prott5_ridge","prott5_weighted_knn"])
    neural.atomic_write_json(HERE/"simple_selection.json",traces)

def mlp(c, folds, model, lock_hash):
    import torch
    if model=="esm650":
        if digest(EMB650)!=EMB650_SHA: raise ValueError("Incorrect ESM extraction")
        raw=baseline.read_embedding(EMB650.with_suffix(""), baseline.read_names(neural.DATA/"genes.txt"),1280)
        c.embeddings=experiment._unit_embeddings(raw[c.retained],"esm650").astype(np.float32)
    scheme=1 if model=="prott5" else 0
    for t in SEEDS:
        for i,s in enumerate(SEEDS):
            for f in range(5):
                part=baseline.partitions(folds[scheme,i],f)
                outline=SimpleNamespace(**{k:np.flatnonzero(v) for k,v in zip(
                    ("inner_train","inner_validation","outer_train","outer_test"),part)})
                if scheme==0:
                    assert not set(c.components[outline.outer_train]) & set(c.components[outline.outer_test])
                path=HERE/model/f"ss{s}-ts{t}-of{f}"
                path.mkdir(parents=True,exist_ok=True)
                if (path/"receipt.json").exists():
                    neural.read_fold(path,lock_hash,outline.outer_test,c.genes[outline.outer_test],(s,t,f))
                    continue
                print("Starting",model,s,t,f,flush=True)
                p,rec=neural.fit_fold(c,outline,t,"cuda:0")
                assert p.shape==outline.outer_test.shape and np.isfinite(p).all()
                tmp=path/"tmp.npz"
                np.savez_compressed(tmp,index=outline.outer_test,gene=c.genes[outline.outer_test],prediction=p)
                final=path/"predictions.npz"
                tmp.replace(final)
                neural.atomic_write_json(path/"receipt.json", dict(job=[s,t,f],lock_sha256=lock_hash,
                    predictions_sha256=digest(final), model=model,scheme=SCHEMES[scheme],
                    environment=[platform.python_version(),torch.__version__,torch.cuda.get_device_name(0)],**rec))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=["lock","simple","prott5","esm650"])
    phase=parser.parse_args().phase
    manifest=HERE/"inputs.json"
    computed=lock()
    if phase=="lock":
        with manifest.open("x",encoding="utf8") as stream:
            json.dump(computed,stream,indent=2)
    else:
        assert computed==json.loads(manifest.read_text())
        c,folds,y=setup()
        if phase=="simple": simple(c,folds,y)
        else: mlp(c,folds,phase,digest(manifest))
