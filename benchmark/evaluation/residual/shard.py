"""Parallel scheduler. Only run the selected seed pair, reuse verified original folds."""
import json
import os
from pathlib import Path
import numpy as np
import torch
from train import GRID, SEEDS, DIR, as_tensor, fit, old, root, sha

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
            if os.environ["PAIR"] != f"{ss}-{ts}":
                continue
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
                    script=check["meta"]["script"]
                    assert script in (sha("train.py"),meta["script"])
                    expected={**meta,"script":script}
                    assert check["meta"]==json.loads(json.dumps(expected)) and check["digest"]==sha(pred_path)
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
    import sys
    run(*sys.argv[1:])
