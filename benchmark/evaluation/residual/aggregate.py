"""Aggregate only after all test predictions are immutable. No selection here."""
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from replay import interval_report, write_csv, OUT, NAMES

def digest(file):
    with open(file,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def correlations(a,b,mask):
    n=mask.sum(axis=1,keepdims=True)
    def center(x):
        x=np.where(mask,x,0.)
        return np.where(mask,x-x.sum(axis=1,keepdims=True)/n,0.)
    x,y=center(a),center(b)
    divisor=np.sqrt((x*x).sum(axis=1)*(y*y).sum(axis=1))
    return np.divide((x*y).sum(axis=1),divisor,out=np.full(len(x),np.nan),where=divisor>0)

def score(pred,truth,rank=False):
    count=len(pred)
    sse=np.zeros(count)
    pearson=np.zeros(count)
    rho=np.full(count,np.nan)
    for i in range(0,count,256):
        s=slice(i,i+256)
        a,b=pred[s],truth[s]
        mask=np.isfinite(b)
        assert np.isfinite(a).all() and np.max(np.abs(a.mean(axis=1)))<1.e-6
        sse[s]=np.where(mask,(a-b)**2,0.).sum(axis=1)
        pearson[s]=correlations(a,b,mask)
        if rank:
            def ranks(v):
                return rankdata(np.where(mask,v,np.nan),axis=1,nan_policy="omit")
            rho[s]=correlations(ranks(a),ranks(b),mask)
    return sse,pearson,rho

def audit_selection(traces,best):
    for key,found in best.items():
        choices=[]
        for ix,row in enumerate(traces):
            trace=[]
            for ep,scores in enumerate(row["history"],1):
                trace.append((scores[key],ix,ep))
                if ep-min(trace)[2]>=5:
                    break
            assert len(trace)==30 or len(trace)-min(trace)[2]>=5
            choices.append(min(trace))
        assert list(min(choices))==found

def main():
    OUT.mkdir(exist_ok=True)
    provenance=json.loads(Path("provenance.json").read_text())
    assert provenance["plan"]==digest("PLAN.md")
    for name,sha in provenance["processed"].items():
        assert digest(Path("inputs")/name)==sha
    y=np.load("inputs/y.npy")
    truth=y-np.nanmean(y,axis=1,keepdims=True)
    sst=np.nansum(truth**2,axis=1)
    n=np.isfinite(truth).sum(axis=1)
    with np.load("inputs/roster.npz") as roster:
        folds,comp,genes,cells=[roster[k] for k in ["fold","component","gene","cell"]]
    assert len(genes)==17765 and n.sum()==19455759 and len(set(cells))==1103
    rows,grid_rows=[],[]
    stats={"gene":genes,"component":comp,"n":n,"sst":sst,"model":np.array(NAMES)}
    accum={k:[] for k in ["sse","pearson","spearman"]}
    for emb in ("prot","esm"):
        for objective in ("joint","pure"):
            out=Path("jobs")/(emb+"_"+objective)
            keys=["mean","res"] if objective=="joint" else ["res"]
            total={k:np.zeros_like(y) for k in keys}
            for ss,fold in enumerate(folds,42):
                for ts in range(42,45):
                    parts={k:np.full_like(y,np.nan) for k in keys}
                    seen=np.zeros(len(y),int)
                    for outer in range(5):
                        tag=f"s{ss}t{ts}f{outer}"
                        path=out/(tag+".npz")
                        rec=json.loads(path.with_suffix(".json").read_text())
                        assert rec["meta"]["plan"]==digest("PLAN.md")
                        assert rec["meta"]["inputs"]==digest("provenance.json")
                        assert rec["meta"]["script"] in (digest("train.py"),digest("shard.py"))
                        assert rec["name"]==tag and rec["objective"]==objective and rec["embedding"]==emb
                        assert digest(path)==rec["digest"] and set(rec["best"])==set(keys)
                        audit_selection(rec["traces"],rec["best"])
                        with np.load(path) as z:
                            idx=z["test"]
                            np.testing.assert_array_equal(idx,np.flatnonzero(fold==outer))
                            assert not set(comp[idx])&set(comp[fold!=outer])
                            seen[idx]+=1
                            for key in keys:
                                parts[key][idx]=z[key]
                                val,ix,ep=rec["best"][key]
                                rank,lr=rec["meta"]["grid"][ix]
                                rows.append(dict(embedding=emb,loss=objective,selector=key,split=ss,
                                    training=ts,fold=outer,rank=rank,lr=lr,epoch=ep,val_mse=val,
                                    n_genes=len(idx),prediction_sha256=rec["digest"]))
                    assert np.all(seen==1)
                    for key,pred in parts.items():
                        total[key]+=pred
                        se,r,_=score(pred,truth)
                        grid_rows.append(dict(model=f"{emb}_{objective}_{key}",split=ss,training=ts,
                          r2=1-se.sum()/sst.sum(),mean_pearson=np.nanmean(r)))
            for key in keys:
                name=f"{emb}_{objective}_{key}"
                assert name==NAMES[len(accum["sse"])]
                pred=total[key]/9
                np.save(out/f"consensus_{key}.npy",pred)
                print("consensus",name,flush=True)
                for k,v in zip(accum,score(pred,truth,rank=True)):
                    accum[k].append(v)
    baseline=np.zeros_like(y)
    for fold in folds:
        for f in range(5):
            m=np.nanmean(truth[fold!=f],axis=0)
            baseline[fold==f]+=(m-m.mean())/len(folds)
    for k,v in zip(accum,score(baseline,truth,rank=True)):
        accum[k].append(v)
    write_csv("selection.csv",rows)
    write_csv("grid.csv",grid_rows)
    np.savez_compressed(OUT/"sufficient.npz",**stats,**accum)
    interval_report()
if __name__=="__main__":
    main()
