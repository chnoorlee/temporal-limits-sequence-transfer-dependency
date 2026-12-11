"""Reproduce component-bootstrap contrasts from held-out observations and predictions."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from alignment import inputs
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/"BiB_revision_20261206/Evidence/supplemental_baselines"))
from score_baselines import pair_intervals,metrics

def read_job_grid(path, fold, gene, lock_hash):
    cube=np.full((3,3,len(gene)),np.nan)
    for i,s in enumerate((42,43,44)):
        for j,t in enumerate((42,43,44)):
            for f in range(5):
                job=path/f"ss{s}-ts{t}-of{f}"
                rec=json.loads((job/"receipt.json").read_text())
                file=job/"predictions.npz"
                assert [s,t,f]==rec["job"] and rec["lock_sha256"]==lock_hash
                with file.open("rb") as fh:
                    assert hashlib.file_digest(fh,"sha256").hexdigest()==rec["predictions_sha256"]
                with np.load(file) as a:
                    idx=np.flatnonzero(fold[i]==f)
                    np.testing.assert_array_equal(idx,a["index"])
                    np.testing.assert_array_equal(gene[idx],a["gene"])
                    cube[i,j,idx]=a["prediction"]
    assert np.isfinite(cube).all()
    return cube

def build_neural():
    gene,comp,y,fold,ref=inputs()
    with (HERE/"inputs.json").open("rb") as fh: lock_hash=hashlib.file_digest(fh,"sha256").hexdigest()
    random=read_job_grid(HERE/"prott5",fold[1],gene,lock_hash)
    with np.load(ROOT/"BiB_revision_20261209/Neural/run/oof_predictions.npz") as prior:
        grouped=prior["prott5_decomp_mean_only"]
        np.testing.assert_array_equal(gene,prior["gene"])
        np.testing.assert_allclose(ref[0],prior["reference"],atol=1e-13,rtol=0)
    cube=np.stack((grouped,random))
    np.savez_compressed(HERE/"neural_oof.npz",gene=gene,component=comp,split=[42,43,44],
                        training_seed=[42,43,44],scheme=["component","random"],target=y,
                        method=["prott5_mlp"],fold=fold,reference=ref,cube=cube,prediction=cube.mean(axis=2)[:,:,:,None])

def summarize(archives):
    gene,comp,y,fold,ref=inputs()
    fields=[]; blocks=[]; coverage=[]
    for label in archives:
        with np.load(HERE/f"{label}_oof.npz") as a:
            for k,v in [("gene",gene),("component",comp),("fold",fold),("target",y)]:
                np.testing.assert_array_equal(a[k],v)
            np.testing.assert_allclose(ref,a["reference"],atol=1e-13,rtol=0)
            fields.extend(a["method"].tolist())
            blocks.append(a["prediction"].mean(axis=1))
            if "donor" in a.files:
                coverage.extend((a["donor"]>=0).mean(axis=(1,2)).T.tolist())
            else:
                coverage.extend([[None,None] for _ in a["method"]])
    pred=np.concatenate(blocks,axis=-1)
    baseline=ref.mean(axis=1)
    boot=pair_intervals((pred-y[None,:,None])**2,(baseline-y[None,:])**2,comp)
    rows=[]
    for m,method in enumerate(fields):
        row=dict(method=method)
        for s,scheme in enumerate(("component","random")):
            row.update({f"{scheme}_{k}":v for k,v in metrics(y,pred[s,:,m],baseline[s]).items()})
            if coverage[m][s] is not None: row[f"{scheme}_covered"]=coverage[m][s]
        row["delta_r2"]=row["random_r2"]-row["component_r2"]
        row["delta_low"],row["delta_high"]=np.quantile(boot[:,1,m]-boot[:,0,m],[.025,.975])
        rows.append(row)
    columns=list(dict.fromkeys(k for row in rows for k in row))
    name="_".join(archives)+"_scores.csv"
    with (HERE/name).open("w",newline="",encoding="utf8") as fh:
        writer=csv.DictWriter(fh,fieldnames=columns)
        writer.writeheader(); writer.writerows(rows)
    print((HERE/name).read_text())

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("archives",nargs="+",choices=["simple","neural","identity"])
    p.add_argument("--build-neural",action="store_true")
    args=p.parse_args()
    if args.build_neural: build_neural()
    summarize(args.archives)
