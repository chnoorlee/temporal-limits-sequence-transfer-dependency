"""Matched nested component holdouts. Assign one embedding/objective per GPU."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from prepare import old, sha, root

DIR=Path("inputs")
GRID=list(itertools.product([32,64],[0.001,0.0003]))
SEEDS=range(42,45)

def as_tensor(x):
    return torch.as_tensor(x,device="cuda")

def fit(x, features, means, res, train, valid, ix, seed, joint, duration=30):
    """Use joint trajectories for both selectors with separate patience counters."""
    rank,lr=GRID[ix]
    old.set_global_seed(seed)
    model=old.FamilyInductiveModel(x,*[a.shape[1] for a in features],hidden=128,rank=rank).cuda()
    optim=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-5)
    rng=np.random.default_rng(old.derive_seed(seed,"decomp-batches"))
    history=[]
    observe=["res"]+(["mean"] if joint else [])
    records={key:[] for key in observe}
    if valid is not None:
        val=as_tensor(valid)
        rv=res[:,val].double()
        mv=means[val].double()
    for ep in range(1,duration+1):
        model.train()
        order=rng.permutation(res.shape[0])
        for start in range(0,len(order),64):
            cells=as_tensor(order[start:start+64])
            sel=as_tensor(np.sort(rng.choice(train,6000,replace=False)))
            optim.zero_grad(set_to_none=True)
            mean,raw=model(*(f[cells] for f in features),gene_subset=sel)
            target=res[cells[:,None],sel[None,:]]
            ok=torch.isfinite(target)
            loss=torch.where(ok,raw-target,0.).square().sum()/ok.sum().clamp_min(1)
            if joint:
                loss=loss+(mean-means[sel]).square().mean()
            loss.backward()
            optim.step()
        if not torch.isfinite(loss).item():
            raise ValueError("non-finite training loss")
        if valid is None:
            continue
        model.eval()
        with torch.inference_mode():
            mean,raw=model(*features,gene_subset=val)
            p=raw.double()
            p=p-p.mean(dim=0)
            if not torch.isfinite(p).all().item():
                raise ValueError("non-finite predictions")
            scores={"res":(p-rv).square().nanmean().item(),
                    "mean":(mean.double()-mv).square().mean().item()}
        history.append(scores)
        for key in tuple(observe):
            if not np.isfinite(scores[key]):
                raise ValueError("non-finite selection score")
            records[key].append((scores[key],ix,ep))
            if ep-min(records[key])[2]>=5:
                observe.remove(key)
        if not observe:
            break
    return model,{k:min(v) for k,v in records.items() if v},history

def run(emb,objective):
    joint=objective=="joint"
    source=json.loads(Path("provenance.json").read_text())
    assert source["plan"]==sha("PLAN.md")
    for name,digest in source["processed"].items():
        assert sha(DIR/name)==digest
    for name,digest in source["source"].items():
        if name.startswith("code/"):
            assert sha(root/name)==digest
    meta={"plan":source["plan"],"inputs":sha("provenance.json"),"script":sha(__file__),
          "torch":str(torch.__version__),"gpu":torch.cuda.get_device_name(),"grid":GRID}
    out=Path("jobs")/(emb+"_"+objective)
    out.mkdir(exist_ok=True,parents=True)
    x=as_tensor(np.load(DIR/(emb+".npy")))
    y=np.load(DIR/"y.npy")
    means=np.nanmean(y,axis=1)
    res=as_tensor((y-means[:,None]).T.copy().astype("f4"))
    means=as_tensor(means.astype("f4"))
    with np.load(DIR/"roster.npz") as z:
        folds,comp=z["fold"],z["component"]
    for ts in SEEDS:
        with np.load(DIR/f"features{ts}.npz") as z:
            feat=[as_tensor(z[k]) for k in ("mut","expr","lin")]
        for ss,fold in zip(SEEDS,folds):
            for outer in range(5):
                name=f"s{ss}t{ts}f{outer}"
                pred_path=out/(name+".npz")
                report=out/(name+".json")
                test=np.flatnonzero(fold==outer)
                valid=np.flatnonzero(fold==(outer+1)%5)
                inner=np.flatnonzero((fold!=outer)&(fold!=(outer+1)%5))
                train=np.flatnonzero(fold!=outer)
                assert not set(comp[test]) & set(comp[train])
                assert not set(comp[valid]) & set(comp[inner])
                if report.exists():
                    check=json.loads(report.read_text())
                    assert check["meta"]==json.loads(json.dumps(meta)) and check["digest"]==sha(pred_path)
                    continue
                scores={}
                traces=[]
                for ix in range(len(GRID)):
                    seed=old.derive_seed(ts,"context-inner",ss,outer,ix)
                    model,rec,hist=fit(x,feat,means,res,inner,valid,ix,seed,joint)
                    del model
                    for key,candidate in rec.items():
                        scores.setdefault(key,[]).append(candidate)
                    traces.append(dict(seed=seed,history=hist))
                best={k:min(v) for k,v in scores.items()}
                saved={}
                for key,(_,ix,ep) in best.items():
                    seed=old.derive_seed(ts,"context-refit",ss,outer,ix)
                    model,_,_=fit(x,feat,means,res,train,None,ix,seed,joint,ep)
                    model.eval()
                    with torch.inference_mode():
                        _,raw=model(*feat,gene_subset=as_tensor(test))
                        p=raw.double()
                        saved[key]=(p-p.mean(dim=0)).T.contiguous().float().cpu().numpy()
                    assert np.isfinite(saved[key]).all()
                    del model
                np.savez(pred_path,test=test,**saved)
                data=dict(meta=meta,name=name,objective=objective,embedding=emb,best=best,
                          traces=traces,digest=sha(pred_path))
                tmp=report.with_suffix(".tmp")
                tmp.write_text(json.dumps(data,allow_nan=False))
                tmp.replace(report)
                print(out,name,best,flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("embedding",choices=["prot","esm"])
    parser.add_argument("objective",choices=["joint","pure"])
    opt=parser.parse_args()
    run(opt.embedding,opt.objective)
