"""Execute the locked linear and cosine grids with bounded CPU memory and separate checkpoints."""
import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path
import numpy as np
from alignment import inputs
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
EVIDENCE=ROOT/"BiB_revision_20261206/Evidence"
sys.path.insert(0,str(EVIDENCE/"supplemental_baselines"))
import run_baselines as base
MATCH=EVIDENCE/"prott5/matched/matched_prott5.npz"
S18=EVIDENCE/"prott5/run_01/predictions.npz"
SEEDS=(42,43,44)
SCHEMES=("component","random")
def bounded_knn(x,y,train,query,settings):
    train_x=x[train]
    train_y=y[train]
    query_idx=np.flatnonzero(query)
    predictions={param:np.empty(len(query_idx)) for param in settings}
    max_k=max(k for k,t in settings)
    for pos in range(0,len(query_idx),64):
        idx=query_idx[pos:pos+64]
        scores=x[idx] @ train_x.T
        selected=np.argpartition(-scores,max_k-1,axis=1)[:,:max_k]
        relevant=np.take_along_axis(scores,selected,axis=1)
        order=np.argsort(-relevant,axis=1,kind="mergesort")
        sims=np.take_along_axis(relevant,order,axis=1)
        labels=train_y[np.take_along_axis(selected,order,axis=1)]
        for k,tau in settings:
            weights=np.exp((sims[:,:k]-sims[:,[0]])/tau)
            predictions[(k,tau)][pos:pos+len(idx)]=(weights*labels[:,:k]).sum(axis=1)/weights.sum(axis=1)
    return predictions
def metric(p,y,ref):
    errors=p-y
    square=np.dot(errors,errors)
    denom=y-ref
    return {"mse":float(square/len(y)),"r2":float(1-square/np.dot(denom,denom))}
def select_key(candidate):
    m=candidate["validation_metrics"]
    assert np.isfinite([m["r2"],m["mse"]]).all()
    return -m["r2"],m["mse"],json.dumps(candidate["config"],sort_keys=True,separators=(",",":"))
def fit(method,x,y,fold):
    pred=np.full(fold.shape,np.nan)
    jobs=[]
    for d,scheme in enumerate(SCHEMES):
        for i,seed in enumerate(SEEDS):
            for f in range(5):
                ti,vi,tr,te=base.partitions(fold[d,i],f)
                if method=="ridge":
                    grid=base.ridge_predictions(x,y,ti,vi,base.ALPHAS)
                    config=base.ridge_config
                else:
                    grid=bounded_knn(x,y,ti,vi,list(itertools.product(base.NEIGHBORS,base.TEMPERATURES)))
                    config=base.knn_config
                choice,trace=base.select(grid,config,y[vi],y[ti].mean(),metric,select_key)
                pred[d,i,te]=(base.ridge_predictions(x,y,tr,te,(choice,)) if method=="ridge" else bounded_knn(x,y,tr,te,[choice]))[choice]
                jobs.append(dict(scheme=scheme,split=seed,fold=f,**trace))
                print(method,scheme,seed,f,flush=True)
    assert np.isfinite(pred).all()
    return pred,jobs
def main(method):
    gene,component,y,fold,reference=inputs()
    lock=HERE/"inputs.json"
    with lock.open("rb") as stream:
        lock_hash=hashlib.file_digest(stream,"sha256").hexdigest()
    with MATCH.open("rb") as stream:
        embedding_hash=hashlib.file_digest(stream,"sha256").hexdigest()
    assert embedding_hash==json.loads(lock.read_text())[MATCH.relative_to(ROOT).as_posix()]
    if method!="join":
        with np.load(MATCH) as a:
            np.testing.assert_array_equal(a["gene"],gene)
            x=a["matrix"].astype(np.float64)
        assert x.shape==(len(gene),1024) and np.isfinite(x).all()
        norms=np.linalg.norm(x,axis=1,keepdims=True)
        assert (norms>0).all()
        x/=norms
    preds=[]
    for head in [method] if method!="join" else ["ridge","knn"]:
        path=HERE/f"simple_{head}_audit.npz"
        if method!="join":
            pred,jobs=fit(head,x,y,fold)
            if head=="ridge":
                with np.load(S18) as prior:
                    ix=list(prior["method"]).index("prott5_ridge")
                    np.testing.assert_allclose(prior["prediction"][:,:,ix],pred[0],atol=1e-8,rtol=0)
            np.savez_compressed(path,prediction=pred,gene=gene,component=component,target=y,
                                fold=fold,split=SEEDS,scheme=SCHEMES,reference=reference,
                                method=head,lock_sha256=lock_hash,embedding_sha256=embedding_hash)
            (HERE/f"simple_{head}_selection.json").write_text(json.dumps(jobs,indent=2))
        with np.load(path) as block:
            for key,expected in [("gene",gene),("component",component),("target",y),("fold",fold),
                    ("reference",reference),("split",SEEDS),("scheme",SCHEMES),("method",head),
                    ("lock_sha256",lock_hash),("embedding_sha256",embedding_hash)]:
                np.testing.assert_array_equal(block[key],expected)
            assert block["prediction"].shape==fold.shape and np.isfinite(block["prediction"]).all()
            preds.append(block["prediction"])
    pred=np.stack(preds,axis=-1)
    names={"ridge":["prott5_ridge"],"knn":["prott5_weighted_knn"],"join":["prott5_ridge","prott5_weighted_knn"]}[method]
    name="simple" if method=="join" else "prott5_"+method
    np.savez_compressed(HERE/f"{name}_oof.npz",gene=gene,component=component,target=y,fold=fold,
                        split=SEEDS,scheme=SCHEMES,reference=reference,method=names,prediction=pred)
    from score_heads import summarize
    summarize([name])
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("method",choices=["ridge","knn","join"])
    main(p.parse_args().method)
