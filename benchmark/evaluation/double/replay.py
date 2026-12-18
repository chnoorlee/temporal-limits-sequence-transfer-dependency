"""Reproduce whole-component uncertainty and point scores from sufficient statistics."""
from pathlib import Path
import csv
import numpy as np

OUT=Path("results")
def write(name,rows):
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def replay():
    with np.load(OUT/"summary.npz") as z:
        ids,group=np.unique(z["component"],return_inverse=True)
        names=list(z["names"].astype(str))
        denom=z["sst"]
        # Axis 0 indexes genes. Models share both the mask and reference.
        err=z["sse"]
        corr=z["r"]
        n=z["n"]
    m=len(names)
    assert len(ids)==11574 and len(n)==17765 and n.sum()==19455759
    assert err.shape==corr.shape==(len(n),m)
    all_terms=np.column_stack([denom,err,np.nan_to_num(corr),np.isfinite(corr)])
    sums=np.zeros((len(ids),1+3*m))
    np.add.at(sums,group,all_terms)
    def metrics(a):
        score=1-a[:,1:1+m]/a[:,:1]
        pearson=a[:,1+m:1+2*m]/a[:,1+2*m:]
        return np.stack([score,pearson],axis=2)
    point=metrics(sums.sum(0,keepdims=True))[0]
    rng=np.random.default_rng(20261216)
    def chunk():
        draws=rng.integers(0,len(ids),size=(100,len(ids)))
        counts=np.stack([np.bincount(row,minlength=len(ids)) for row in draws])
        return metrics(counts@sums)
    boot=np.concatenate([chunk() for _ in range(50)])
    assert np.isfinite(boot).all()
    def intervals(a,b):
        lo,hi=np.quantile(b,[.025,.975],axis=0)
        return dict(r2=a[0],lo=lo[0],hi=hi[0],r=a[1],r_lo=lo[1],r_hi=hi[1])
    rows=[]
    for i,name in enumerate(names):
        entry=intervals(point[i],boot[:,i])
        rows.append(dict(model=name,n_r=np.isfinite(corr[:,i]).sum(),**entry,
                         criterion=bool(entry["lo"]>0 and entry["r"]>=.05)))
    write("consensus.csv",rows)
    pairs=[("prot_res","prot_mean"),("esm_res","esm_mean"),("prot_res","esm_res")]
    for emb in ("prot","esm"):
        pairs.append((emb+"_res",emb+"_shuffled"))
        for key in ("res","mean"):
            pairs.append((emb+"_"+key,emb+"_seen_"+key))
    contrasts=[]
    for a,b in pairs:
        i,j=names.index(a),names.index(b)
        contrasts.append(dict(first=a,second=b,**intervals(point[i]-point[j],boot[:,i]-boot[:,j])))
    write("contrasts.csv",contrasts)
if __name__=="__main__":
    replay()
